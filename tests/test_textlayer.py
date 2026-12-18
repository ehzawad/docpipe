"""Text-layer gate. Fixtures: generated PDFs (tests/pdfgen.py) and three of our own Bengali notices printed to PDF
(Chrome/Skia + Mitra: correct layer; XeLaTeX and LibreOffice + Lohit: broken layers, STUDY_mixed_bench §3.1)."""

import os
import unicodedata

import pytest
from rapidfuzz.distance import Levenshtein

from docpipe import render, textlayer
from pdfgen import BIJOY, ENGLISH, lines, make_pdf
from conftest import FIX

pytestmark = pytest.mark.skipif(not textlayer.pdftotext_available(), reason="pdftotext (poppler-utils) not installed")


def gate(path, page=1):
    info = render.pdf_text_info(path, page - 1)
    blocks, W, H = textlayer.pdftotext_blocks(path, page)
    return textlayer.check(info, blocks, textlayer.pdftotext_raw(path, page)), blocks, (W, H)


def build(tmp_path, name, pages):
    p = tmp_path / f"{name}.pdf"
    p.write_bytes(make_pdf(pages))
    return str(p)


def test_english_unicode_layer_is_used(tmp_path):
    reasons, blocks, (W, H) = gate(build(tmp_path, "en", [dict(runs=lines(ENGLISH))]))
    assert reasons == []
    out = textlayer.to_blocks(blocks, 1, W, H)
    joined = " ".join(b.text for b in out)
    assert "12,345.67" in joined and "18 December 2026" in joined
    assert all(b.source == "text_layer" and b.quality == "exact" and b.language == "en" for b in out)
    assert all(0 <= v <= 1 for b in out for v in b.bbox_norm)


def test_bijoy_font_goes_to_ocr(tmp_path):
    reasons, blocks, _ = gate(build(tmp_path, "bijoy", [dict(runs=lines(BIJOY, font="SutonnyMJ"))]))
    assert "legacy_font" in reasons and "bijoy_content" in reasons
    assert "Avgvi" in blocks[0]["lines"][0]                    # the layer really is ASCII codes, not Bengali


def test_bijoy_text_under_a_unicode_font_name_goes_to_ocr(tmp_path):
    reasons, _, _ = gate(build(tmp_path, "bijoy_arial", [dict(runs=lines(BIJOY, font="ABCDEF+Arial"))]))
    assert reasons == ["bijoy_content"]


def test_legacy_font_names():
    assert textlayer.is_legacy_font("SutonnyMJ")
    assert textlayer.is_legacy_font("ABCDEF+SutonnyMJ-Bold")
    assert textlayer.is_legacy_font("SulekhaMJ")
    assert textlayer.is_legacy_font("BijoyBaijayanta")
    assert not textlayer.is_legacy_font("SutonnyOMJ")         # the Unicode version of the font
    assert not textlayer.is_legacy_font("Kalpurush")
    assert not textlayer.is_legacy_font("Helvetica")


def test_bijoy_detector_ignores_english():
    assert not textlayer.looks_bijoy(" ".join(ENGLISH * 4))
    assert textlayer.looks_bijoy(" ".join(BIJOY))


@pytest.mark.parametrize("kw,reason", [(dict(mode=3), "hidden_text"), (dict(rgb=(1, 1, 1)), "hidden_text")])
def test_hidden_or_white_text(tmp_path, kw, reason):
    reasons, _, _ = gate(build(tmp_path, "hid", [dict(runs=lines(ENGLISH, **kw))]))
    assert reason in reasons


def test_scan_with_text_layer_goes_to_ocr(tmp_path):
    reasons, _, _ = gate(build(tmp_path, "scan", [dict(runs=lines(ENGLISH), image=True)]))
    assert "image_area" in reasons


def test_image_only_page(tmp_path):
    reasons, _, _ = gate(build(tmp_path, "img", [dict(image=True)]))
    assert reasons == ["no_text"]


def test_table_like_page_goes_to_ocr(tmp_path):
    runs = []
    for r in range(6):                                         # a 6-row, 4-column table of numbers
        for col in range(4):
            runs.append(dict(text=f"{r * 4 + col + 1:,}.5", x=72 + col * 110, y=700 - r * 16))
    reasons, blocks, _ = gate(build(tmp_path, "tab", [dict(runs=lines(ENGLISH[:2], y0=760) + runs)]))
    assert "table_like" in reasons and textlayer.table_rows(blocks) >= 5
    reasons, blocks, _ = gate(build(tmp_path, "prose", [dict(runs=lines(ENGLISH))]))
    assert textlayer.table_rows(blocks) == 0


def test_vector_heavy_page(tmp_path):
    reasons, _, _ = gate(build(tmp_path, "vec", [dict(runs=lines(ENGLISH), paths=300)]))
    assert "vector_paths" in reasons


def _norm(s):
    return "".join(c for c in unicodedata.normalize("NFC", s) if not c.isspace() and c not in "‌‍­")


def test_bengali_unicode_layer_is_exact():
    """Chrome + Mitra: the gate accepts it and the text equals the source text (CER 0)."""
    reasons, blocks, _ = gate(os.path.join(FIX, "bn_unicode_chrome.pdf"))
    assert reasons == []
    got = _norm("".join(l for b in blocks for l in b["lines"]))
    truth = _norm(open(os.path.join(FIX, "bn_notice_truth.txt"), encoding="utf-8").read())
    assert Levenshtein.distance(truth, got) == 0


@pytest.mark.parametrize("name,page", [("bn_broken_xelatex.pdf", 1), ("bn_broken_libreoffice.pdf", 2)])
def test_broken_bengali_layers_go_to_ocr(name, page):
    reasons, _, _ = gate(os.path.join(FIX, name), page)
    assert reasons and "bengali_order" in reasons


def test_bengali_order_check():
    bad, letters = textlayer.bengali_order_errors("কিছু ভালো")
    assert bad == 0 and letters > 0
    bad, _ = textlayer.bengali_order_errors("ি" + "কছু " + "ে" + "ক")    # visual-order extraction: signs first
    assert bad == 2


def test_junk_codepoints():
    assert textlayer.junk_count("plain text") == 0
    assert textlayer.junk_count("a�b (cid:12) ") == 3
