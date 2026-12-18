"""The docpipe/1 output schema (pydantic) and the Markdown export."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from . import SCHEMA

BlockType = Literal["title", "section_header", "text", "list", "caption", "footnote", "page_header", "page_footer", "table",
                    "picture", "formula", "code", "form", "toc", "reference", "other"]
Quality = Literal["exact", "repaired", "degraded", "failed"]
# Script-level tag: "en" means Latin script (romanized Bengali is not separated in v1), "bn+en" both scripts >= 20 %.
Language = Literal["bn", "en", "bn+en", "und"]
QUALITY_ORDER = {"exact": 0, "repaired": 1, "degraded": 2, "failed": 3}
FURNITURE = {"page_header", "page_footer"}


class Block(BaseModel):
    id: str                                     # p<page>-b<order>
    order: int                                  # reading order within the page (model or text-layer order)
    type: BlockType
    bbox: list[float] | None = None             # [x0, y0, x1, y1], top-left origin, in page units
    bbox_norm: list[float] | None = None        # the same box, 0-1
    text: str = ""                              # plain text (NFC, ZWJ/ZWNJ kept)
    markdown: str = ""
    html: str | None = None                     # tables only (regenerated from the parsed cells, never raw model HTML)
    level: int | None = None                    # section_header depth, normalised per document
    language: Language = "und"
    quality: Quality = "exact"
    confidence: float | None = None             # null until calibrated (no calibration exists in v1)
    source: Literal["chandra", "text_layer"] = "chandra"
    flags: list[str] = Field(default_factory=list)


class TextLayerInfo(BaseModel):
    present: bool = False
    usable: bool = False
    reasons: list[str] = Field(default_factory=list)   # why it was not used


class EngineInfo(BaseModel):
    path: Literal["chandra", "text_layer", "none"] = "none"
    attempts: int = 0
    finish: str | None = None                   # finish reason of the chosen attempt
    ladder: str | None = None                   # greedy | retry | partial | tag_strip | failed
    flags: list[str] = Field(default_factory=list)


class PageError(BaseModel):
    code: str
    message: str


class Page(BaseModel):
    page: int                                   # 1-based page number in the source file
    width: float
    height: float
    units: Literal["pt", "px"]
    kind: Literal["born_digital", "scanned", "image", "blank", "unknown"] = "unknown"
    status: Literal["pending", "running", "succeeded", "failed", "cancelled"] = "pending"
    quality: Quality | None = None              # worst block quality on the page; "failed" when nothing came back
    text_layer: TextLayerInfo = Field(default_factory=TextLayerInfo)
    engine: EngineInfo = Field(default_factory=EngineInfo)
    timings_ms: dict[str, int] = Field(default_factory=dict)
    blocks: list[Block] = Field(default_factory=list)
    errors: list[PageError] = Field(default_factory=list)
    raw: str | None = None                      # raw model output, only with include_raw=true


class SourceInfo(BaseModel):
    filename: str
    mime: str
    pages: int
    bytes: int
    sha256: str


class PipelineInfo(BaseModel):
    version: str
    config_hash: str
    model: str                                  # repo@rev:precision
    options: dict = Field(default_factory=dict)


class Document(BaseModel):
    schema_: Literal["docpipe/1"] = Field(SCHEMA, alias="schema")
    job_id: str | None = None
    doc_id: str                                 # sha256:<file hash>
    status: Literal["queued", "running", "succeeded", "partial", "failed", "cancelled"]
    source: SourceInfo
    pipeline: PipelineInfo
    pages: list[Page]
    warnings: list[str] = Field(default_factory=list)

    model_config = {"populate_by_name": True}

    def dump(self) -> dict:
        return self.model_dump(by_alias=True, mode="json")


def page_quality(blocks: list[Block]) -> Quality | None:
    if not blocks:
        return None
    return max((b.quality for b in blocks), key=QUALITY_ORDER.__getitem__)


def to_markdown(doc: Document, include_furniture: bool = False) -> str:
    """Reading-order Markdown of the whole document; page headers/footers dropped unless include_furniture."""
    parts = []
    for p in doc.pages:
        chunk = [b.markdown.strip() for b in sorted(p.blocks, key=lambda b: b.order)
                 if b.markdown.strip() and (include_furniture or b.type not in FURNITURE)]
        if p.status == "failed" and not chunk:
            chunk = [f"<!-- page {p.page}: failed -->"]
        parts.append("\n\n".join(chunk))
    return ("\n\n<!-- page break -->\n\n".join(parts)).strip() + "\n"


def to_text(doc: Document, include_furniture: bool = False) -> str:
    parts = []
    for p in doc.pages:
        parts.append("\n\n".join(b.text.strip() for b in sorted(p.blocks, key=lambda b: b.order)
                                 if b.text.strip() and (include_furniture or b.type not in FURNITURE)))
    return "\n\f\n".join(parts).strip() + "\n"
