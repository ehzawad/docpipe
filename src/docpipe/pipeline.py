"""Per-page processing: verified text layer (PDF only) or Chandra OCR through the failure ladder, and document assembly."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field

from . import __version__
from .chandra import VLLMBackend, encode_page, run_ladder
from .config import Settings
from .render import PDF, InputError, WorkerPool, image_info, load_image_page, pdf_probe, pdf_render, pdf_text_info
from .schema import Block, Document, EngineInfo, Page, PageError, PipelineInfo, SourceInfo, TextLayerInfo, page_quality
from . import textlayer

_log = logging.getLogger("docpipe.pipeline")


@dataclass
class Options:
    text_layer: str = "auto"          # auto | ignore
    pages: list[int] | None = None    # 1-based page numbers; None = all
    include_raw: bool = False

    def canonical(self) -> dict:
        return {"text_layer": self.text_layer, "pages": self.pages, "include_raw": self.include_raw}


def parse_pages(spec: str | None, n: int) -> list[int] | None:
    """'1-3,5' -> [1, 2, 3, 5] (1-based, deduplicated, sorted); None/'' -> None (all pages)"""
    if not spec or not spec.strip():
        return None
    out = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = (int(x) for x in tok.split("-", 1))
            if a < 1 or b < a:
                raise InputError("bad_pages", f"invalid page range {tok!r}", 422)
            out.update(range(a, b + 1))
        else:
            v = int(tok)
            if v < 1:
                raise InputError("bad_pages", f"invalid page {tok!r}", 422)
            out.add(v)
    bad = [p for p in out if p > n]
    if bad:
        raise InputError("bad_pages", f"page {bad[0]} > {n} pages in the file", 422)
    return sorted(out)


@dataclass
class FileInfo:
    path: str
    mime: str
    pages: int
    sizes: list[tuple[float, float]]
    units: str


@dataclass
class Pipeline:
    settings: Settings
    backend: object = None
    pool: WorkerPool | None = None
    _pdftotext: bool = field(default=False, init=False)

    def __post_init__(self):
        s = self.settings
        if self.backend is None:
            self.backend = VLLMBackend(s.vllm_url, s.model_name, s.inflight, s.repdet, s.request_timeout_s)
        if self.pool is None:
            self.pool = WorkerPool(s.cpu_workers)
        # GPU slots: a page's deadline starts when it gets one, so queueing behind other jobs never eats its budget
        self._slots = asyncio.Semaphore(max(1, s.inflight))
        self._pdftotext = textlayer.pdftotext_available(s.pdftotext)
        if not self._pdftotext:
            _log.warning("pdftotext not found: the text-layer fast path is off, every page goes to OCR")

    def model_label(self) -> str:
        return f"{self.settings.model_id}:{self.settings.precision}"

    async def inspect(self, path: str, mime: str) -> FileInfo:
        s = self.settings
        if mime == PDF:
            r = await asyncio.to_thread(self.pool.call, s.pdf_timeout_s, pdf_probe, path, s.max_pages, s.max_page_inches)
            if "error" in r:
                code, msg = r["error"]
                raise InputError(code, msg, 413 if code == "too_many_pages" else 422)
            return FileInfo(path, mime, r["pages"], [tuple(x) for x in r["sizes"]], "pt")
        r = await asyncio.to_thread(image_info, path, s.max_image_pixels, s.max_pages)
        return FileInfo(path, mime, r["pages"], [tuple(x) for x in r["sizes"]], "px")

    async def process_page(self, f: FileInfo, page_no: int, opts: Options) -> Page:
        s = self.settings
        w, h = f.sizes[page_no - 1]
        page = Page(page=page_no, width=w, height=h, units=f.units, status="running",
                    kind="image" if f.mime != PDF else "unknown")
        t0 = time.monotonic()
        try:
            if f.mime == PDF:
                if opts.text_layer != "ignore" and self._pdftotext:
                    done = await self._try_text_layer(f, page, page_no)
                    if done:
                        page.timings_ms["total"] = int((time.monotonic() - t0) * 1000)
                        return page
                t = time.monotonic()
                r = await asyncio.to_thread(self.pool.call, s.pdf_timeout_s, pdf_render, f.path, page_no - 1, s.pdf_dpi,
                                            s.min_pdf_image_dim, s.max_render_pixels)
                page.timings_ms["render"] = int((time.monotonic() - t) * 1000)
                if r["clamped"]:
                    page.engine.flags.append(f"render_dpi_clamped:{r['dpi']}")
                b64 = r["b64"]
                if page.kind == "unknown" and page.text_layer.reasons:
                    scan = set(page.text_layer.reasons) & {"no_text", "image_area"}
                    page.kind = "scanned" if scan else "born_digital"
            else:
                t = time.monotonic()
                img = await asyncio.to_thread(load_image_page, f.path, page_no - 1, s.max_image_pixels)
                b64, _ = await asyncio.to_thread(encode_page, img)
                page.timings_ms["render"] = int((time.monotonic() - t) * 1000)
            t = time.monotonic()
            async with self._slots:
                page.timings_ms["queue"] = int((time.monotonic() - t) * 1000)
                t = time.monotonic()
                res = await run_ladder(self.backend, b64, page_no=page_no, width=w, height=h,
                                       deadline=time.monotonic() + s.page_deadline_s, max_retries=s.max_retries,
                                       max_tokens=s.max_tokens)
                page.timings_ms["model"] = int((time.monotonic() - t) * 1000)
            page.engine = EngineInfo(path="chandra", attempts=len(res.attempts), finish=res.finish, ladder=res.rung,
                                     flags=page.engine.flags + res.flags)
            page.blocks = res.blocks
            if res.blank:
                page.kind = "blank"
            if opts.include_raw:
                page.raw = res.raw
            if res.rung == "failed":
                page.status, page.quality = "failed", "failed"
                errs = [a.error for a in res.attempts if a.error]
                page.errors.append(PageError(code="ocr_failed", message=(errs[-1] if errs else "no usable output")[:300]))
            else:
                page.status = "succeeded"
                page.quality = page_quality(page.blocks) or ("exact" if res.blank else None)
        except InputError as e:
            page.status, page.quality = "failed", "failed"
            page.errors.append(PageError(code=e.code, message=e.message))
        except asyncio.CancelledError:
            raise
        except Exception as e:                           # never lose the job to one page
            _log.exception("page %s failed", page_no)
            page.status, page.quality = "failed", "failed"
            page.errors.append(PageError(code="internal", message=f"{type(e).__name__}: {str(e)[:200]}"))
        page.timings_ms["total"] = int((time.monotonic() - t0) * 1000)
        return page

    async def _try_text_layer(self, f: FileInfo, page: Page, page_no: int) -> bool:
        s = self.settings
        t = time.monotonic()
        try:
            info = await asyncio.to_thread(self.pool.call, s.pdf_timeout_s, pdf_text_info, f.path, page_no - 1)
            blocks, W, H = await asyncio.to_thread(textlayer.pdftotext_blocks, f.path, page_no, s.pdftotext, s.pdf_timeout_s)
            raw = await asyncio.to_thread(textlayer.pdftotext_raw, f.path, page_no, s.pdftotext, s.pdf_timeout_s)
        except InputError:
            raise
        except Exception as e:
            page.text_layer = TextLayerInfo(present=False, usable=False, reasons=[f"extract_error:{type(e).__name__}"])
            return False
        reasons = textlayer.check(info, blocks, raw)
        page.text_layer = TextLayerInfo(present=reasons != ["no_text"], usable=not reasons, reasons=reasons)
        page.timings_ms["text_layer"] = int((time.monotonic() - t) * 1000)
        if reasons:
            return False
        page.blocks = textlayer.to_blocks(blocks, page_no, W or page.width, H or page.height)
        page.kind, page.status, page.quality = "born_digital", "succeeded", "exact"
        page.engine = EngineInfo(path="text_layer", attempts=0, finish=None, ladder=None)
        return True


def normalize_headings(pages: list[Page]) -> None:
    """docling's rule (vlm_utils.normalize_section_header_levels) applied once per document: if no section header has
    depth 1, all go up one step. Markdown: title '#', section level N -> N+1 '#'s (below the title), as docling exports."""
    heads = [b for p in pages for b in p.blocks if b.type == "section_header" and b.level is not None]
    if heads and all(b.level > 1 for b in heads):
        for b in heads:
            b.level -= 1
    for b in heads:
        b.markdown = "#" * min(6, b.level + 1) + " " + b.text.replace("\n", " ")
    for p in pages:
        for b in p.blocks:
            if b.type == "title" and b.text:
                b.markdown = "# " + b.text.replace("\n", " ")


def assemble(*, job_id: str | None, sha256: str, filename: str, mime: str, size: int, n_pages: int, pages: list[Page],
             status: str, config_hash: str, model: str, options: dict) -> Document:
    pages = sorted(pages, key=lambda p: p.page)
    normalize_headings(pages)
    return Document(job_id=job_id, doc_id=f"sha256:{sha256}", status=status,
                    source=SourceInfo(filename=filename, mime=mime, pages=n_pages, bytes=size, sha256=sha256),
                    pipeline=PipelineInfo(version=__version__, config_hash=config_hash, model=model, options=options),
                    pages=pages)


def doc_status(pages: list[Page], cancelled: bool = False) -> str:
    if cancelled:
        return "cancelled"
    if any(p.status in ("pending", "running") for p in pages):
        return "running"
    ok = sum(p.status == "succeeded" for p in pages)
    if ok == len(pages):
        return "succeeded"
    return "partial" if ok else "failed"
