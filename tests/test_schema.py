import json

import pytest
from pydantic import ValidationError

from docpipe import SCHEMA
from docpipe.parse import parse_page
from docpipe.pipeline import assemble, doc_status
from docpipe.schema import Block, Document, Page, page_quality, to_markdown, to_text
from conftest import PAGE_HTML


def _doc(pages, status="succeeded"):
    return assemble(job_id="j1", sha256="ab" * 32, filename="x.pdf", mime="application/pdf", size=10, n_pages=len(pages),
                    pages=pages, status=status, config_hash="cafe", model="m:bf16", options={})


def _page(n=1, blocks=None, status="succeeded"):
    return Page(page=n, width=612, height=792, units="pt", status=status, blocks=blocks or [],
                quality=page_quality(blocks or []))


def test_document_dump_has_schema_and_required_block_fields():
    blocks, _ = parse_page(PAGE_HTML, 1, 612, 792, complete=True)
    d = _doc([_page(1, blocks)]).dump()
    assert d["schema"] == SCHEMA == "docpipe/1"
    assert d["doc_id"].startswith("sha256:")
    for b in d["pages"][0]["blocks"]:
        for k in ("id", "order", "type", "bbox", "text", "markdown", "language", "quality", "confidence", "source"):
            assert k in b
        assert b["confidence"] is None                         # no calibration in v1
        assert b["quality"] in ("exact", "repaired", "degraded", "failed")
    json.dumps(d, ensure_ascii=False)                          # serialisable
    again = Document.model_validate(d)                         # and round-trips
    assert again.dump() == d


def test_block_rejects_unknown_quality_and_type():
    with pytest.raises(ValidationError):
        Block(id="p1-b0", order=0, type="text", quality="great")
    with pytest.raises(ValidationError):
        Block(id="p1-b0", order=0, type="paragraph")


def test_page_quality_is_the_worst_block():
    mk = lambda q: Block(id="b", order=0, type="text", text="x", quality=q)
    assert page_quality([mk("exact"), mk("degraded"), mk("repaired")]) == "degraded"
    assert page_quality([]) is None


def test_markdown_export_order_furniture_and_page_breaks():
    blocks, _ = parse_page(PAGE_HTML, 1, 612, 792, complete=True)
    failed = Page(page=2, width=612, height=792, units="pt", status="failed", quality="failed")
    doc = _doc([_page(1, blocks), failed], status="partial")
    md = to_markdown(doc)
    assert md.index("# Docpipe Test Page") < md.index("## 1. Introduction") < md.index("আমার সোনার বাংলা")
    assert "| Item" in md and "Rice" in md                       # table as Markdown
    assert "Annual Report" not in md and "Page 1" not in md        # furniture dropped by default
    assert "Annual Report" in to_markdown(doc, include_furniture=True)
    assert "<!-- page break -->" in md and "<!-- page 2: failed -->" in md
    assert "Annual Report" not in to_text(doc)


def test_heading_levels_normalised_per_document():
    blocks, _ = parse_page(PAGE_HTML, 1, 612, 792, complete=True)
    sec = [b for b in blocks if b.type == "section_header"][0]
    assert sec.level == 2                                      # raw <h2>
    doc = _doc([_page(1, blocks)])
    sec = [b for b in doc.pages[0].blocks if b.type == "section_header"][0]
    assert sec.level == 1 and sec.markdown == "## 1. Introduction"   # no depth-1 header -> promoted (docling rule)


def test_doc_status():
    ok, bad = _page(1, status="succeeded"), _page(2, status="failed")
    assert doc_status([ok]) == "succeeded"
    assert doc_status([ok, bad]) == "partial"
    assert doc_status([bad]) == "failed"
    assert doc_status([ok, _page(3, status="running")]) == "running"
