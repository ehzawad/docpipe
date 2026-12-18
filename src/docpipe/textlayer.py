"""CPU fast path: use a PDF page's own text layer, only when it is verified (else the page goes to OCR).

Text and boxes come from pdftotext (poppler; the extractor that returned the true text on 23 of 24 known-truth Chrome PDFs,
STUDY_mixed_bench §3.1), -bbox-layout blocks in its reading order. A page is usable only if every check passes:
  no_text         fewer than 20 visible characters (scan, blank or vector-only page)
  image_area      images cover > 25 % of the page (scans, scans with a hidden OCR layer, figure pages)        [G1]
  legacy_font     a Bijoy-family font (SutonnyMJ ...): the layer holds ASCII codes, not Bengali -> OCR       [G2]
  bijoy_content   Bijoy-coded text under any font name: Latin text with the Bijoy signature (v = া is >= 5 %
                  of letters, and the pre-base-vowel codes † ‡ or © ¨ ¯ Ö are frequent)                          [G2]
  broken_layer    docling text_quality.is_broken_text_layer (junk / U+FFFD / wrong-Latin)                    [G3]
  junk_chars      U+FFFD, private use, C0 controls, (cid:N), ASCII symbols inside Bengali words               [G3]
  bengali_order   dependent vowel sign / hasanta / nukta without a valid base (visual-order extraction)      [G4]
  no_consensus    pdfium's text disagrees with pdftotext -raw (both in content-stream order; 1-NED < 0.995 after
                  whitespace removal, NFKC, and pdfium's line-break hyphen U+0002 read as '-')                [G5]
  hidden_text     invisible (render mode 3) or white text                                                     [G6]
  vector_paths    more than 200 vector path objects (text drawn as outlines, charts, ruled forms)              [G7 proxy]
  table_like      >= 5 rows holding >= 3 separate text runs (tables, labelled figures): the layer would flatten them,
                  so the page goes to OCR for structure. On 83 arXiv pages it caught all 37 pages with a table
                  caption, plus 9 figure-heavy pages.
Tolerances for G3/G4 are the STUDY's: max(2, 0.2 %). Every rejection is a safe fallback (the page is OCR'd).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import unicodedata
import xml.etree.ElementTree as ET

from rapidfuzz.distance import Levenshtein

from .lang import tag
from .schema import Block

MIN_CHARS = 20
MAX_IMAGE_FRAC = 0.25
MAX_PATHS = 200
MIN_TABLE_ROWS = 5
MIN_AGREEMENT = 0.995
_NS = "{http://www.w3.org/1999/xhtml}"

_CONS = set(range(0x0995, 0x09BA)) | {0x09DC, 0x09DD, 0x09DF, 0x09F0, 0x09F1, 0x09CE}
_IND_VOWEL = set(range(0x0985, 0x0995))
_VSIGN = set(range(0x09BE, 0x09CD)) | {0x09D7, 0x09E2, 0x09E3}
_HASANTA, _NUKTA = 0x09CD, 0x09BC
_MODS = {0x0981, 0x0982, 0x0983}
_ZW = {0x200C, 0x200D}


def is_legacy_font(name: str) -> bool:
    """Bijoy-family (ASCII-coded Bengali) font: SutonnyMJ, SulekhaMJ, ...; SutonnyOMJ is Unicode and passes."""
    n = (name or "").split("+", 1)[-1]
    n = re.split(r"[,\-]", n)[0].strip()
    if re.search(r"bijoy", n, re.I):
        return True
    return bool(re.search(r"MJ$", n)) and not re.search(r"OMJ$", n)


_LIGATURES = re.compile("[\ufb00-\ufb06]")          # Latin ligature code points (ﬁ ﬂ ...) -> letters
_BIJOY_MARKS = set("\u2020\u2021\u00a9\u00a8\u00af\u00d6\u0160\u02c6")   # † ‡ © ¨ ¯ Ö Š ˆ


def looks_bijoy(text: str) -> bool:
    """ASCII/Latin-1 text that is really Bijoy-coded Bengali. English has 'v' at ~1 % of letters; Bijoy uses 'v' for the
    vowel sign া (~10 %) and † ‡ for the pre-base vowel sign ে."""
    letters = [c for c in text if c.isascii() and c.isalpha()]
    if len(letters) < 50:
        return False
    v_share = sum(c == "v" for c in letters) / len(letters)
    marks = sum(c in _BIJOY_MARKS for c in text)
    return v_share >= 0.05 and marks >= max(3, 0.005 * len(text))


def _junk(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return ch == "�" or cat in ("Co", "Cs") or (cat == "Cc" and not ch.isspace())


def junk_count(text: str) -> int:
    n = sum(map(_junk, text)) + len(re.findall(r"\(cid:\d+\)", text))
    for tok in text.split():
        if any(0x0980 <= ord(c) <= 0x09FF for c in tok):
            inner = tok.strip(".,;:!?\"'()[]{}<>-–—।॥*/")
            n += sum(1 for c in inner if c.isascii() and not c.isalnum() and c not in "-/.,'’")
            n += sum(1 for c in inner if c.isascii() and c.isdigit())
    return n


def bengali_order_errors(text: str) -> tuple[int, int]:
    """(violations, Bengali letters): a vowel sign, hasanta or nukta whose previous character cannot carry it"""
    t = unicodedata.normalize("NFC", text)
    bad = letters = 0
    prev = None
    for ch in t:
        o = ord(ch)
        if 0x0980 <= o <= 0x09FF and unicodedata.category(ch)[0] in "LM":
            letters += 1
        if o in _VSIGN or o == _HASANTA:
            if prev is None or (prev not in _CONS and prev != _NUKTA and prev not in _ZW):
                bad += 1
        elif o == _NUKTA:
            if prev is None or prev not in _CONS:
                bad += 1
        elif o in _MODS:
            if prev is None or not (prev in _CONS or prev in _IND_VOWEL or prev in _VSIGN or prev == _NUKTA or prev in _MODS):
                bad += 1
        prev = o
    return bad, letters


def _squash(s: str) -> str:
    s = (s or "").replace("\x02", "-").replace("\u00ad", "-")
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))


def agreement(a: str, b: str) -> float:
    a, b = _squash(a), _squash(b)
    if not a and not b:
        return 1.0
    return Levenshtein.normalized_similarity(a, b)


def pdftotext_available(binary: str = "pdftotext") -> bool:
    return shutil.which(binary) is not None


def pdftotext_raw(path: str, page_no: int, binary: str = "pdftotext", timeout: float = 60.0) -> str:
    """the page text in content-stream order (what pdfium's extraction is compared with)"""
    out = subprocess.run([binary, "-q", "-raw", "-f", str(page_no), "-l", str(page_no), "-enc", "UTF-8", path, "-"],
                         capture_output=True, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"pdftotext rc={out.returncode}: {out.stderr[:200]!r}")
    return out.stdout.decode("utf-8", "replace")


def pdftotext_blocks(path: str, page_no: int, binary: str = "pdftotext", timeout: float = 60.0) -> tuple[list[dict], float, float]:
    """[{bbox: [x0,y0,x1,y1] pt top-left, lines: [str]}] in pdftotext reading order, plus the page size"""
    out = subprocess.run([binary, "-q", "-f", str(page_no), "-l", str(page_no), "-enc", "UTF-8", "-bbox-layout", path, "-"],
                         capture_output=True, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"pdftotext rc={out.returncode}: {out.stderr[:200]!r}")
    xml = out.stdout.decode("utf-8", "replace")
    xml = re.sub(r"<!DOCTYPE[^>]*>", "", xml)
    xml = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "\ufffd", xml)   # control codes are invalid XML; kept as junk marks
    root = ET.fromstring(xml)
    blocks, W, H = [], 0.0, 0.0
    for page in root.iter(f"{_NS}page"):
        W, H = float(page.get("width")), float(page.get("height"))
        for blk in page.iter(f"{_NS}block"):
            lines, boxes = [], []
            for ln in blk.iter(f"{_NS}line"):
                words = [w.text or "" for w in ln.iter(f"{_NS}word")]
                if words:
                    lines.append(" ".join(words))
                    boxes.append(tuple(float(ln.get(k)) for k in ("xMin", "yMin", "xMax", "yMax")))
            if lines:
                blocks.append({"bbox": [float(blk.get(k)) for k in ("xMin", "yMin", "xMax", "yMax")], "lines": lines,
                               "line_boxes": boxes})
    return blocks, W, H


def table_rows(blocks: list[dict], min_runs: int = 3) -> int:
    """rows (lines sharing a vertical centre) that hold >= min_runs text runs separated by gaps > 0.8 line height"""
    L = sorted((b for blk in blocks for b in blk.get("line_boxes", [])), key=lambda l: (l[1] + l[3]) / 2)
    used, n = [False] * len(L), 0
    for i, a in enumerate(L):
        if used[i]:
            continue
        ca, h = (a[1] + a[3]) / 2, max(1.0, a[3] - a[1])
        row, used[i] = [a], True
        for j in range(i + 1, len(L)):
            cb = (L[j][1] + L[j][3]) / 2
            if cb - ca > 0.5 * h:
                break
            if not used[j] and abs(cb - ca) <= 0.35 * h:
                row.append(L[j]); used[j] = True
        row.sort()
        runs = 1 + sum(1 for x, y in zip(row, row[1:]) if y[0] - x[2] > 0.8 * max(1.0, x[3] - x[1]))
        n += runs >= min_runs
    return n


def check(info: dict, blocks: list[dict], raw_text: str | None = None) -> list[str]:
    """reasons the layer is NOT usable (empty = usable). info = render.pdf_text_info(...), raw_text = pdftotext_raw(...)"""
    text = "\n".join(l for b in blocks for l in b["lines"])
    vis = _squash(text)
    reasons = []
    if len(vis) < MIN_CHARS:
        return ["no_text"]
    if info.get("image_frac", 0) > MAX_IMAGE_FRAC:
        reasons.append("image_area")
    if any(is_legacy_font(f) and n > 0 for f, n in info.get("fonts", {}).items()):
        reasons.append("legacy_font")
    if looks_bijoy(text):
        reasons.append("bijoy_content")
    try:
        from docling.utils.text_quality import is_broken_text_layer
        if is_broken_text_layer(text):
            reasons.append("broken_layer")
    except Exception:
        pass
    if junk_count(text) > max(2, 0.002 * len(vis)):
        reasons.append("junk_chars")
    bad, letters = bengali_order_errors(text)
    if bad > max(2, 0.002 * letters):
        reasons.append("bengali_order")
    if agreement(text if raw_text is None else raw_text, info.get("pdfium_text", "")) < MIN_AGREEMENT:
        reasons.append("no_consensus")
    if info.get("hidden_chars", 0) + info.get("white_chars", 0) > max(2, 0.01 * len(vis)):
        reasons.append("hidden_text")
    if info.get("n_paths", 0) > MAX_PATHS:
        reasons.append("vector_paths")
    if table_rows(blocks) >= MIN_TABLE_ROWS:
        reasons.append("table_like")
    return reasons


def to_blocks(blocks: list[dict], page_no: int, width: float, height: float) -> list[Block]:
    out = []
    for b in blocks:
        t = _LIGATURES.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), "\n".join(b["lines"]))
        t = unicodedata.normalize("NFC", t).strip()
        if not t:
            continue
        x0, y0, x1, y1 = b["bbox"]
        i = len(out)
        out.append(Block(id=f"p{page_no}-b{i}", order=i, type="text", bbox=[round(v, 2) for v in (x0, y0, x1, y1)],
                         bbox_norm=[round(x0 / width, 5), round(y0 / height, 5), round(x1 / width, 5), round(y1 / height, 5)],
                         text=t, markdown=t, language=tag(t), quality="exact", source="text_layer"))
    return out
