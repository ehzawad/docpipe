import io

import pytest
from PIL import Image

from docpipe import render
from docpipe.pipeline import parse_pages
from docpipe.render import InputError
from pdfgen import ENGLISH, lines, make_pdf


def png(w, h, **save):
    b = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(b, format="PNG", **save)
    return b.getvalue()


def test_sniff_types():
    assert render.sniff(b"%PDF-1.7\n") == render.PDF
    assert render.sniff(png(4, 4)[:16]) == render.PNG
    assert render.sniff(b"\xff\xd8\xff\xe0") == render.JPEG
    assert render.sniff(b"II*\x00....") == render.TIFF
    with pytest.raises(InputError) as e:
        render.sniff(b"PK\x03\x04 a zip file")
    assert e.value.status == 415


def test_decoded_pixel_limit(tmp_path):
    p = tmp_path / "big.png"
    p.write_bytes(png(400, 300))                              # 120,000 pixels, a few hundred bytes compressed
    assert render.image_info(str(p), max_pixels=200_000, max_pages=10)["sizes"] == [(400, 300)]
    with pytest.raises(InputError) as e:
        render.image_info(str(p), max_pixels=100_000, max_pages=10)
    assert e.value.code == "too_many_pixels" and e.value.status == 413


def test_multiframe_tiff_page_limit(tmp_path):
    p = tmp_path / "multi.tif"
    frames = [Image.new("L", (50, 50), c) for c in (0, 128, 255)]
    frames[0].save(p, save_all=True, append_images=frames[1:])
    assert render.image_info(str(p), 10_000, 10)["pages"] == 3
    with pytest.raises(InputError) as e:
        render.image_info(str(p), 10_000, 2)
    assert e.value.code == "too_many_pages"


def test_corrupt_image(tmp_path):
    p = tmp_path / "bad.png"
    p.write_bytes(png(10, 10)[:30])
    with pytest.raises(InputError) as e:
        render.image_info(str(p), 10_000, 10)
    assert e.value.code == "bad_image"


def test_pdf_page_limit_and_garbage(tmp_path):
    p = tmp_path / "three.pdf"
    p.write_bytes(make_pdf([dict(runs=lines(ENGLISH[:1]))] * 3))
    assert render.pdf_probe(str(p), 5, 200)["pages"] == 3
    assert render.pdf_probe(str(p), 2, 200)["error"][0] == "too_many_pages"
    g = tmp_path / "garbage.pdf"
    g.write_bytes(b"%PDF-1.4\n this is not a pdf")
    assert render.pdf_probe(str(g), 5, 200)["error"][0] == "bad_pdf"


def test_pdf_page_size_limit(tmp_path):
    p = tmp_path / "huge.pdf"
    p.write_bytes(make_pdf([dict(runs=lines(ENGLISH[:1]))], width=72 * 300, height=72 * 10))
    assert render.pdf_probe(str(p), 5, 200)["error"][0] == "bad_page_size"


def test_render_follows_chandra_recipe_and_pixel_cap(tmp_path):
    p = tmp_path / "letter.pdf"
    p.write_bytes(make_pdf([dict(runs=lines(ENGLISH))]))
    r = render.pdf_render(str(p), 0, 192, 1024, 40_000_000)
    assert r["dpi"] == 192 and r["raster_size"] == (1632, 2112) and not r["clamped"]   # 8.5x11 in at 192 dpi
    small = tmp_path / "small.pdf"                            # a 3x2 in label: min side 144 pt -> 1024 px rule wins
    small.write_bytes(make_pdf([dict(runs=lines(ENGLISH[:1], y0=100))], width=216, height=144))
    r = render.pdf_render(str(small), 0, 192, 1024, 40_000_000)
    assert r["raster_size"][1] == 1024 and r["dpi"] == 512
    r = render.pdf_render(str(p), 0, 192, 1024, 1_000_000)   # cap: DPI lowered, page flagged
    assert r["clamped"] and r["raster_size"][0] * r["raster_size"][1] <= 1_000_000


def test_worker_pool_timeout_kills_and_recovers():
    pool = render.WorkerPool(1)
    try:
        with pytest.raises(InputError) as e:
            pool.call(0.5, _sleep, 5)
        assert e.value.code == "pdf_timeout"
        assert pool.call(30, _add, 2, 3) == 5                 # rebuilt pool works
    finally:
        pool.close()


def _sleep(s):
    import time
    time.sleep(s)


def _add(a, b):
    return a + b


def test_page_selection():
    assert parse_pages("1-3,5", 6) == [1, 2, 3, 5]
    assert parse_pages("", 4) is None
    for bad in ("0", "3-2", "7"):
        with pytest.raises(InputError):
            parse_pages(bad, 6)
