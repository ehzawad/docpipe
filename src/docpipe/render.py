"""Input handling: type sniffing, limits, PDF rendering (pypdfium2, Chandra's official recipe) and image loading.

pypdfium2 is not thread-safe and malformed PDFs can hang or crash it, so every PDF operation runs in a worker process
with a timeout (WorkerPool). The worker functions are module-level (picklable) and return plain data.
"""

from __future__ import annotations

import concurrent.futures as cf
import io
import multiprocessing as mp
import threading

from PIL import Image, ImageOps

PDF, PNG, JPEG, TIFF, WEBP = "application/pdf", "image/png", "image/jpeg", "image/tiff", "image/webp"


class InputError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def sniff(head: bytes) -> str:
    if head[:5] == b"%PDF-" or (b"%PDF-" in head[:1024]):
        return PDF
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return PNG
    if head[:3] == b"\xff\xd8\xff":
        return JPEG
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return TIFF
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return WEBP
    raise InputError("unsupported_type", "only PDF, PNG, JPEG, TIFF and WebP files are accepted", 415)


# ---------------------------------------------------------------- images

def image_info(path: str, max_pixels: int, max_pages: int) -> dict:
    """frame count and sizes without decoding pixels; enforces the decoded-pixel limit per frame"""
    try:
        with Image.open(path) as im:
            n = getattr(im, "n_frames", 1)
            if n > max_pages:
                raise InputError("too_many_pages", f"{n} frames > limit {max_pages}", 413)
            sizes = []
            for i in range(n):
                im.seek(i)
                w, h = im.size
                if w * h > max_pixels:
                    raise InputError("too_many_pixels", f"frame {i + 1} is {w}x{h} = {w * h} pixels > limit {max_pixels}", 413)
                sizes.append(_oriented(im, w, h))
            return {"pages": n, "sizes": sizes}
    except InputError:
        raise
    except Exception as e:                               # PIL DecompressionBombError, truncated or bad files
        raise InputError("bad_image", f"cannot read image: {type(e).__name__}: {str(e)[:200]}", 422)


def _oriented(im, w, h):
    try:
        o = im.getexif().get(0x0112)
    except Exception:
        o = None
    return (h, w) if o in (5, 6, 7, 8) else (w, h)


def load_image_page(path: str, index: int, max_pixels: int) -> Image.Image:
    Image.MAX_IMAGE_PIXELS = max_pixels
    with Image.open(path) as im:
        im.seek(index)
        im = ImageOps.exif_transpose(im)               # a no-op without an EXIF orientation tag
        return im.convert("RGB")


# ---------------------------------------------------------------- PDF (worker side)

def pdf_probe(path: str, max_pages: int, max_inches: float) -> dict:
    import pypdfium2 as pdfium
    try:
        doc = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as e:
        msg = str(e)
        if "password" in msg.lower():
            return {"error": ("encrypted_pdf", "password-protected PDFs are not supported")}
        return {"error": ("bad_pdf", f"cannot open PDF: {msg[:200]}")}
    try:
        n = len(doc)
        if n == 0:
            return {"error": ("bad_pdf", "PDF has no pages")}
        if n > max_pages:
            return {"error": ("too_many_pages", f"{n} pages > limit {max_pages}")}
        sizes = []
        for i in range(n):
            w, h = doc.get_page_size(i)
            if w <= 0 or h <= 0 or max(w, h) > max_inches * 72:
                return {"error": ("bad_page_size", f"page {i + 1} is {w:.0f}x{h:.0f} pt")}
            sizes.append((round(w, 2), round(h, 2)))
        return {"pages": n, "sizes": sizes}
    finally:
        doc.close()


def pdf_render(path: str, index: int, dpi: int, min_dim: int, max_pixels: int) -> dict:
    """Chandra's official PDF raster (chandra/input.py load_pdf_images): forms initialised and flattened, scale DPI so the
    shorter page side is >= min_dim px, never below dpi. Clamped to max_pixels (flag). Then scale_to_fit + PNG + base64,
    so only the final request payload leaves the worker."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c
    from .chandra import encode_page
    doc = pdfium.PdfDocument(path)
    try:
        doc.init_forms()
        page = doc[index]
        w, h = page.get_width(), page.get_height()
        scale_dpi = max((min_dim / max(1.0, min(w, h))) * 72, dpi)
        clamped = False
        if (w * scale_dpi / 72) * (h * scale_dpi / 72) > max_pixels:
            scale_dpi = (max_pixels / (w * h)) ** 0.5 * 72 * 0.995    # pdfium rounds the raster size up
            clamped = True
        pdfium_c.FPDFPage_Flatten(page, pdfium_c.FLAT_NORMALDISPLAY)
        page = doc[index]
        img = page.render(scale=scale_dpi / 72).to_pil().convert("RGB")
        b64, size = encode_page(img)
        return {"b64": b64, "sent_size": size, "raster_size": img.size, "dpi": round(scale_dpi, 2), "clamped": clamped}
    finally:
        doc.close()


def _cbuf_text(fn, *args) -> str:
    import ctypes
    n = fn(*args, None, 0)
    if n <= 0:
        return ""
    buf = ctypes.create_string_buffer(n)
    fn(*args, buf, n)
    return buf.raw[:n].decode("utf-8", "replace").rstrip("\x00")


def pdf_text_info(path: str, index: int) -> dict:
    """What the text-layer gate needs from pdfium: the layer text (pdfium's own extraction), font base names, hidden or
    white text, image coverage and the number of vector path objects."""
    import ctypes
    import pypdfium2 as pdfium
    import pypdfium2.raw as c
    doc = pdfium.PdfDocument(path)
    try:
        page = doc[index]
        w, h = page.get_width(), page.get_height()
        tp = page.get_textpage()
        text = tp.get_text_bounded()
        fonts: dict[str, int] = {}
        hidden = white = n_text = n_img = n_path = 0
        img_area = 0.0
        for obj in page.get_objects(max_depth=4):
            t = obj.type
            if t == c.FPDF_PAGEOBJ_TEXT:
                n_text += 1
                s = _textobj_text(obj, tp)
                k = len(s.strip())
                f = c.FPDFTextObj_GetFont(obj.raw)
                name = ""
                if f:
                    name = _cbuf_text(c.FPDFFont_GetBaseFontName, f) or _cbuf_text(c.FPDFFont_GetFamilyName, f)
                name = name.split("+", 1)[-1] if "+" in name[:8] else name
                fonts[name] = fonts.get(name, 0) + k
                mode = c.FPDFTextObj_GetTextRenderMode(obj.raw)
                if mode == c.FPDF_TEXTRENDERMODE_INVISIBLE:
                    hidden += k
                elif mode in (c.FPDF_TEXTRENDERMODE_FILL, c.FPDF_TEXTRENDERMODE_FILL_CLIP):
                    r, g, b, a = (ctypes.c_uint() for _ in range(4))
                    if c.FPDFPageObj_GetFillColor(obj.raw, r, g, b, a) and (a.value == 0 or min(r.value, g.value, b.value) >= 250):
                        white += k
            elif t == c.FPDF_PAGEOBJ_IMAGE:
                n_img += 1
                x0, y0, x1, y1 = obj.get_bounds()
                ix = max(0.0, min(x1, w) - max(x0, 0.0)); iy = max(0.0, min(y1, h) - max(y0, 0.0))
                img_area += ix * iy
            elif t == c.FPDF_PAGEOBJ_PATH:
                n_path += 1
        return {"width": w, "height": h, "pdfium_text": text, "fonts": fonts, "hidden_chars": hidden, "white_chars": white,
                "n_text_objs": n_text, "n_images": n_img, "image_frac": round(min(1.0, img_area / max(1.0, w * h)), 4),
                "n_paths": n_path}
    finally:
        doc.close()


def _textobj_text(obj, tp) -> str:
    import ctypes
    import pypdfium2.raw as c
    n = c.FPDFTextObj_GetText(obj.raw, tp.raw, None, 0)
    if n <= 2:
        return ""
    buf = ctypes.create_string_buffer(n)
    c.FPDFTextObj_GetText(obj.raw, tp.raw, ctypes.cast(buf, ctypes.POINTER(c.FPDF_WCHAR)), n)
    return buf.raw[:n].decode("utf-16-le", "replace").rstrip("\x00")


# ---------------------------------------------------------------- worker pool with timeouts

class WorkerPool:
    """A process pool for PDF work. A call that exceeds its timeout kills the whole pool (the hung worker with it) and
    the pool is rebuilt; the call raises InputError(pdf_timeout)."""

    def __init__(self, workers: int = 4):
        self.workers = workers
        self._lock = threading.Lock()
        self._ex = self._new()

    def _new(self):
        return cf.ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context("spawn"))

    def _reset(self, ex):
        with self._lock:
            if self._ex is not ex:
                return
            for p in list(getattr(ex, "_processes", {}).values()):
                try:
                    p.kill()
                except Exception:
                    pass
            ex.shutdown(wait=False, cancel_futures=True)
            self._ex = self._new()

    def call(self, timeout: float, fn, *args):
        ex = self._ex
        try:
            fut = ex.submit(fn, *args)
        except Exception:                               # broken pool: rebuild once
            self._reset(ex)
            ex = self._ex
            fut = ex.submit(fn, *args)
        try:
            return fut.result(timeout=timeout)
        except cf.TimeoutError:
            self._reset(ex)
            raise InputError("pdf_timeout", f"PDF operation exceeded {timeout:.0f} s", 422)
        except cf.process.BrokenProcessPool:
            self._reset(ex)
            raise InputError("pdf_crash", "the PDF crashed the renderer", 422)

    def close(self):
        self._ex.shutdown(wait=False, cancel_futures=True)


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
