"""Cut pages out of a PDF into a new PDF (pypdfium2). usage: make_smoke_pdf.py SRC.pdf OUT.pdf 2,8"""
import sys

import pypdfium2 as pdfium

src, out, pages = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
doc, new = pdfium.PdfDocument(src), pdfium.PdfDocument.new()
new.import_pages(doc, [p - 1 for p in pages])
new.save(out)
print(out, len(new), "pages")
