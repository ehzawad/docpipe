# docpipe

Document parsing for Bengali, Banglish (mixed Bengali-English) and English documents: PDFs and images in, structured JSON and Markdown out.

- HTTP API (async jobs + sync parse) and a `docpipe` CLI
- Output: per-page blocks with type, bounding box, text/markdown, language and a quality flag
- OCR engine: Chandra OCR 2 served with vLLM; a fast CPU path for PDFs with a reliable text layer

Status: under construction. Code and benchmark results will be added after testing.

The code is MIT-licensed. Model weights are not included and keep their own licences.
