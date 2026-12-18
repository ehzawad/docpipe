"""Chandra OCR 2 layout HTML -> docpipe/1 blocks.

Each top-level layout block (<div data-bbox="x0 y0 x1 y1" data-label="...">, boxes 0-1000 relative to the page image) is
parsed on its own with docling's parse_chandra_html (docling-slim 2.159.1, MIT), so one Chandra block = one docpipe block,
and its Markdown / text / table HTML come from docling-core's exporters (never raw model HTML).
Salvage for unfinished outputs: only closed blocks are kept, and consecutive duplicate blocks (a block-level loop) are
dropped. tag_strip() is the last rung: plain text with the repeating tail cut.
"""

from __future__ import annotations

import html as htmlmod
import logging
import re
import unicodedata
from dataclasses import dataclass

from docling.utils.chandra_utils import parse_chandra_html
from docling_core.types.doc import Size, TableItem
from docling_core.types.doc.document import ContentLayer

from .lang import tag
from .schema import Block

_log = logging.getLogger("docpipe.parse")
logging.getLogger("docling.utils.chandra_utils").setLevel(logging.ERROR)

ECHO = "<think>\n\n</think>\n\n"
LABEL_TYPE = {
    "Title": "title", "Section-Header": "section_header", "Text": "text", "List-Group": "list", "Caption": "caption",
    "Footnote": "footnote", "Page-Header": "page_header", "Page-Footer": "page_footer", "Table": "table", "Image": "picture",
    "Figure": "picture", "Diagram": "picture", "Equation-Block": "formula", "Code-Block": "code", "Form": "form",
    "Table-Of-Contents": "toc", "Bibliography": "reference", "Complex-Block": "other", "Chemical-Block": "other",
}
_LAYERS = {ContentLayer.BODY, ContentLayer.FURNITURE}
_TAG = re.compile(r"<(/?)div\b[^>]*>", re.I)
_ATTR = re.compile(r'([\w-]+)\s*=\s*"([^"]*)"')


@dataclass
class RawBlock:
    label: str | None
    bbox: list[float] | None        # 0-1000
    html: str
    complete: bool


def strip_think(text: str) -> str:
    text = text or ""
    if text.startswith(ECHO):
        text = text[len(ECHO):]
    return re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.S)


def _bbox(raw: str | None) -> list[float] | None:
    try:
        x0, y0, x1, y1 = (float(v) for v in (raw or "").split())
    except ValueError:
        return None
    if not (0 <= x0 <= x1 <= 1000 and 0 <= y0 <= y1 <= 1000):
        return None
    return [x0, y0, x1, y1]


def split_blocks(text: str) -> list[RawBlock]:
    """Top-level layout divs, in output order. A block still open at the end of the text is returned with complete=False."""
    out, depth, start, attrs = [], 0, None, {}
    for m in _TAG.finditer(text):
        closing = m.group(1) == "/"
        if not closing:
            if m.group(0).rstrip().endswith("/>"):
                continue
            if depth == 0:
                a = dict(_ATTR.findall(m.group(0)))
                if "data-label" in a or "data-bbox" in a:
                    start, attrs = m.start(), a
                else:
                    start = None
            depth += 1
        else:
            if depth == 0:
                continue
            depth -= 1
            if depth == 0 and start is not None:
                out.append(RawBlock(attrs.get("data-label"), _bbox(attrs.get("data-bbox")), text[start:m.end()], True))
                start = None
    if depth > 0 and start is not None:
        out.append(RawBlock(attrs.get("data-label"), _bbox(attrs.get("data-bbox")), text[start:], False))
    return out


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s or "").strip()


def _table_text(item: TableItem) -> str:
    rows = []
    for row in item.data.grid:
        seen, cells = set(), []
        for c in row:
            key = (c.start_row_offset_idx, c.start_col_offset_idx)
            if key in seen:
                continue
            seen.add(key); cells.append((c.text or "").strip())
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def strip_tags(fragment: str) -> str:
    t = re.sub(r"<br\s*/?>", "\n", fragment, flags=re.I)
    t = re.sub(r"</(p|div|tr|li|h[1-6]|table|thead|tbody)>", "\n", t, flags=re.I)
    t = re.sub(r"</t[dh]>", " | ", t, flags=re.I)
    t = re.sub(r"<[^>]*>", "", t)
    t = re.sub(r"<[^>]*$", "", t)                        # a tag cut by the token cap
    t = htmlmod.unescape(t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    return _norm(re.sub(r"\n{3,}", "\n\n", t))


def raw_to_block(rb: RawBlock, order: int, page_no: int, width: float, height: float, quality: str) -> Block | None:
    """None for Blank-Page blocks and blocks without content."""
    if rb.label == "Blank-Page":
        return None
    btype = LABEL_TYPE.get(rb.label or "", "text" if rb.label is None else "other")
    flags: list[str] = []
    if rb.label and rb.label not in LABEL_TYPE:
        flags.append(f"label:{rb.label}")
    text = md = ""; html_out = None; level = None
    try:
        doc = parse_chandra_html(rb.html, Size(width=width, height=height), page_no, normalize_heading_levels=False)
        md = _norm(doc.export_to_markdown(included_content_layers=_LAYERS))
        if btype == "table" and doc.tables:
            text = _norm(_table_text(doc.tables[0])); html_out = doc.tables[0].export_to_html(doc)
        else:
            text = _norm(doc.export_to_text(included_content_layers=_LAYERS))
        heads = [t for t in doc.texts if getattr(t, "level", None) is not None]
        if btype == "section_header":
            level = heads[0].level if heads else 2
            text = _norm(" ".join(t.text for t in doc.texts)) or text
    except Exception as e:                               # docling rejected the block: keep its plain text
        text = strip_tags(rb.html); md = text; flags.append("parse_fallback")
        _log.debug("block parse fallback: %s", e)
    if not text and not md and btype != "picture":
        return None
    if btype == "picture" and not text:
        flags.append("no_description")
    bbox = bbox_norm = None
    if rb.bbox is not None:
        bbox_norm = [round(v / 1000, 5) for v in rb.bbox]
        bbox = [round(rb.bbox[0] * width / 1000, 2), round(rb.bbox[1] * height / 1000, 2),
                round(rb.bbox[2] * width / 1000, 2), round(rb.bbox[3] * height / 1000, 2)]
    else:
        flags.append("no_bbox")
    return Block(id=f"p{page_no}-b{order}", order=order, type=btype, bbox=bbox, bbox_norm=bbox_norm, text=text, markdown=md,
                 html=html_out, level=level, language=tag(text), quality=quality, source="chandra", flags=flags)


def parse_page(text: str, page_no: int, width: float, height: float, *, complete: bool) -> tuple[list[Block], dict]:
    """Blocks of one page. complete=False (no EOS, or a loop) -> salvage: closed blocks only, consecutive duplicates
    dropped, every block marked quality=repaired. Returns (blocks, info) with info: blank, dropped_open, dropped_dupes,
    no_layout."""
    text = strip_think(text)
    raws = split_blocks(text)
    info = dict(blank=False, dropped_open=0, dropped_dupes=0, no_layout=False)
    quality = "exact" if complete else "repaired"
    if not raws:
        if not text.strip():
            return [], info
        info["no_layout"] = True                         # bare HTML without layout divs
        raws = [RawBlock(None, None, text, complete)]
    if any(r.label == "Blank-Page" for r in raws) and all(r.label in ("Blank-Page", None) for r in raws):
        info["blank"] = True
    kept: list[RawBlock] = []
    for r in raws:
        if not r.complete and not complete:
            info["dropped_open"] += 1
            continue
        if not complete and kept and strip_tags(kept[-1].html) == strip_tags(r.html) and kept[-1].label == r.label:
            info["dropped_dupes"] += 1
            continue
        kept.append(r)
    blocks = []
    for r in kept:
        b = raw_to_block(r, len(blocks), page_no, width, height, quality)
        if b is not None:
            if info["no_layout"]:
                b.flags.append("no_layout")
            blocks.append(b)
    return blocks, info


def detect_repeat_token(predicted_tokens: str, base_max_repeats: int = 4, window_size: int = 500, cut_from_end: int = 0,
                        scaling_factor: float = 3.0) -> bool:
    """verbatim logic of chandra/model/util.py detect_repeat_token (datalab-to/chandra, the official retry trigger)"""
    if not predicted_tokens:
        return False
    if cut_from_end > 0:
        predicted_tokens = predicted_tokens[:-cut_from_end]
    if not predicted_tokens:
        return False
    for seq_len in range(1, window_size // 2 + 1):
        candidate_seq = predicted_tokens[-seq_len:]
        max_repeats = int(base_max_repeats * (1 + scaling_factor / seq_len))
        repeat_count = 0
        pos = len(predicted_tokens) - seq_len
        if pos < 0:
            continue
        while pos >= 0:
            if predicted_tokens[pos:pos + seq_len] == candidate_seq:
                repeat_count += 1
                pos -= seq_len
            else:
                break
        if repeat_count > max_repeats:
            return True
    return False


def has_repeat(text: str) -> bool:
    """the official chandra retry check (chandra/model/vllm.py _should_retry)"""
    return detect_repeat_token(text) or (len(text) > 50 and detect_repeat_token(text, cut_from_end=50))


def trim_repeat_tail(text: str, max_unit: int = 500) -> str:
    """cut a periodic tail: keep one copy of the shortest unit that repeats >= 3 times at the end"""
    n = len(text)
    for L in range(1, min(max_unit, n // 3) + 1):
        unit = text[n - L:]
        k, pos = 1, n - 2 * L
        while pos >= 0 and text[pos:pos + L] == unit:
            k += 1; pos -= L
        if k >= 3 and k * L >= 30:
            return text[:pos + 2 * L]
    return text


def tag_strip(text: str, page_no: int) -> Block | None:
    t = strip_tags(strip_think(text))
    t = trim_repeat_tail(t).strip()
    if not t:
        return None
    return Block(id=f"p{page_no}-b0", order=0, type="text", text=t, markdown=t, language=tag(t), quality="degraded",
                 source="chandra", flags=["tag_strip", "no_bbox"])
