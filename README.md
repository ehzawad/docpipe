# docpipe

Document parsing for Bengali, Banglish (mixed Bengali-English) and English: PDFs and images in, structured JSON and Markdown out.

- **OCR engine:** [Chandra OCR 2](https://huggingface.co/datalab-to/chandra-ocr-2) served with [vLLM](https://github.com/vllm-project/vllm) (BF16 + MTP), with a tuned repetition stop that ends looping outputs without cutting tables.
- **CPU text-layer fast path:** used only when a PDF's text layer passes every check (Bijoy/legacy-font detection, Bengali sign order, two-extractor agreement, table check); otherwise the page goes to OCR.
- **Failure ladder per page:** greedy, official retry, partial valid blocks, tag strip, then a clear `failed` status. One deadline per page.
- **Output:** `docpipe/1` JSON (blocks with type, bounding box, text/markdown, language, quality) and Markdown, built on [docling-core](https://github.com/docling-project/docling-core).
- **Interfaces:** HTTP API (async jobs, per-page results, cancel, bounded-wait sync parse, per-API-key isolation) and a `docpipe` CLI.

## Quick start

```bash
pip install -e ".[test]"   # or: uv pip install -e ".[test]"
# start Chandra on vLLM (see src/docpipe/config.py for the expected endpoint and settings)
docpipe parse file.pdf -o out/
pytest tests
```

## Limits (v1)
- Pages taken from a PDF's text layer come back as plain text blocks (no headings/tables); pass `text_layer=ignore` for full structure.
- Banglish is currently tagged `en`.

## Licence
Code: MIT. Model weights are not included and keep their own licences (check Chandra's licence before any commercial use).
