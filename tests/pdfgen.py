"""Tiny hand-written PDF builder for tests (no third-party PDF writer): text runs in a named Type1 font with WinAnsi
encoding, optional render mode / fill colour, an optional full-page image, optional vector paths."""

from __future__ import annotations


def _esc(b: bytes) -> bytes:
    return b.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def make_pdf(pages: list[dict], width: float = 612, height: float = 792) -> bytes:
    """pages: [{"runs": [{"font": "Helvetica", "text": str, "x": 72, "y": 720, "size": 11, "mode": 0, "rgb": (0,0,0)}],
                "image": bool, "paths": int}]"""
    objs: list[bytes] = []

    def add(b: bytes) -> int:
        objs.append(b)
        return len(objs)

    fonts: dict[str, int] = {}
    page_ids = []
    pages_id_placeholder = None
    # reserve 1 = catalog, 2 = pages
    add(b"")
    add(b"")
    for pg in pages:
        res_fonts = []
        content = []
        for r in pg.get("runs", []):
            f = r.get("font", "Helvetica")
            if f not in fonts:
                fonts[f] = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /" + f.encode() + b" /Encoding /WinAnsiEncoding >>")
            fname = b"F%d" % fonts[f]
            res_fonts.append(b"/" + fname + b" %d 0 R" % fonts[f])
            rgb = r.get("rgb", (0, 0, 0))
            txt = r["text"].encode("cp1252")
            content.append(b"BT %g %g %g rg %d Tr /%s %g Tf %g %g Td (%s) Tj ET" % (
                rgb[0], rgb[1], rgb[2], r.get("mode", 0), fname, r.get("size", 11), r.get("x", 72), r.get("y", 720), _esc(txt)))
        xobj = b""
        if pg.get("image"):
            data = bytes((i * 37) % 256 for i in range(64 * 64))
            im = add(b"<< /Type /XObject /Subtype /Image /Width 64 /Height 64 /ColorSpace /DeviceGray /BitsPerComponent 8 "
                     b"/Length %d >>\nstream\n" % len(data) + data + b"\nendstream")
            xobj = b" /XObject << /Im1 %d 0 R >>" % im
            content.insert(0, b"q %g 0 0 %g 0 0 cm /Im1 Do Q" % (width, height))
        for i in range(pg.get("paths", 0)):
            y = 50 + (i % 600)
            content.append(b"%g %g m %g %g l S" % (40 + (i // 600) * 5, y, 300, y))
        stream = b"\n".join(content)
        cid = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        fdict = b" /Font << " + b" ".join(sorted(set(res_fonts))) + b" >>" if res_fonts else b""
        pid = add(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %g %g] /Resources <<%s%s >> /Contents %d 0 R >>" % (
            width, height, fdict, xobj, cid))
        page_ids.append(pid)
    objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[1] = b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % p for p in page_ids) + b"] /Count %d >>" % len(page_ids)
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for o in offs:
        out += b"%010d 00000 n \n" % o
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


ENGLISH = [
    "Docpipe parses scanned and born-digital documents into structured JSON.",
    "This page is plain English text with a correct Unicode text layer.",
    "The quick brown fox jumps over the lazy dog, again and again and again.",
    "Numbers like 12,345.67 and dates like 18 December 2026 must survive intact.",
    "A verified layer is copied exactly; anything doubtful is sent to the OCR model.",
]
# Bijoy (SutonnyMJ) codes for Bengali: "আমার সোনার বাংলা, আমি তোমায় ভালোবাসি। চিরদিন তোমার আকাশ, তোমার বাতাস ..."
BIJOY = [
    "Avgvi †mvbvi evsjv, Avwg †Zvgvq fvjevwm|",
    "wPiw`b †Zvgvi AvKvk, †Zvgvi evZvm, Avgvi cÖv‡Y evRvq evuwk|",
    "I gv, dv¸‡b †Zvi Av‡gi e‡b Nªv‡Y cvMj K‡i, gwi nvq, nvq †i|",
    "evsjv‡`k miKv‡ii Z_¨ I †hvMv‡hvM cÖhyw³ wefvM KZ…©K RvwiK…Z|",
    "mKj Kg©KZ©v‡K h_vmg‡q Awd‡m Dcw¯’Z _vKvi Rb¨ Aby‡iva Kiv n‡jv|",
]


def lines(texts, font="Helvetica", y0=720, step=18, **kw):
    return [dict(font=font, text=t, x=72, y=y0 - i * step, **kw) for i, t in enumerate(texts)]
