"""Settings, read once from DOCPIPE_* environment variables. Every value that changes the output is part of config_hash."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field

from . import SCHEMA, __version__


def _env(name: str, default, cast=str):
    v = os.environ.get(f"DOCPIPE_{name}")
    if v is None or v == "":
        return default
    if cast is bool:
        return v.strip().lower() in ("1", "true", "yes", "on")
    if cast in (dict, list):
        return json.loads(v)
    return cast(v)


# vLLM 0.35 repetition_detection (engine loop abort), from the M1c gate (gate/PREREG.md, 2026-12-18): C2 was the first
# preregistered config to pass on 4,540 page-runs: stops 69/71 loops, 0/4,448 clean page-runs (0/457 tables), saves 14.5 %
# of generated tokens. vLLM's default min_pattern_size=1 (60/10) false-stopped 9 clean page-runs (4 tables) and failed.
# DOCPIPE_REPDET=off disables it.
DEFAULT_REPDET = {"min_pattern_size": 10, "max_pattern_size": 60, "min_count": 10}


@dataclass
class Settings:
    # engine
    vllm_url: str = "http://127.0.0.1:8001/v1"
    model_name: str = "chandra"                      # --served-model-name
    model_id: str = "datalab-to/chandra-ocr-2@f656dff"
    precision: str = "bf16+mtp"                      # gate 2026-12-18: FP8+MTP failed A5 (digit flips) -> BF16 + MTP
    repdet: dict | None = field(default_factory=lambda: dict(DEFAULT_REPDET))
    inflight: int = 32                               # GPU requests in flight (= server max-num-seqs)
    max_tokens: int = 12384                          # Chandra's official MAX_OUTPUT_TOKENS
    max_retries: int = 6                             # Chandra's official MAX_VLLM_RETRIES
    page_deadline_s: float = 600.0                   # one deadline per page, all attempts included
    request_timeout_s: float = 900.0
    # rendering (Chandra's official recipe: chandra/settings.py + input.py)
    pdf_dpi: int = 192
    min_pdf_image_dim: int = 1024
    # limits
    max_upload_bytes: int = 100 * 1024 * 1024
    max_pages: int = 500
    max_image_pixels: int = 100_000_000              # decoded pixels of one uploaded image (frame)
    max_render_pixels: int = 40_000_000              # PDF page raster cap; the DPI is lowered to fit, page flagged
    max_page_inches: float = 200.0                   # PDF pages larger than this on a side are rejected
    pdf_timeout_s: float = 120.0                     # per PDF operation, in a worker process (malformed files)
    # text layer
    text_layer: str = "auto"                         # default per job: auto | ignore
    pdftotext: str = "pdftotext"
    # service
    data_dir: str = "./docpipe_data"
    api_keys_file: str = ""                          # JSON {"name": "sha256-hex-of-key", ...}
    api_keys: str = ""                               # or "name:sha256hex,name2:sha256hex"
    max_active_jobs_per_key: int = 4
    sync_wait_s: float = 60.0
    retention_h: float = 24.0
    cpu_workers: int = 4

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        for f in s.__dataclass_fields__.values():
            cur = getattr(s, f.name)
            if f.name == "repdet":
                v = os.environ.get("DOCPIPE_REPDET")
                if v:
                    s.repdet = None if v.strip().lower() == "off" else json.loads(v)
                continue
            cast = type(cur) if cur is not None else str
            setattr(s, f.name, _env(f.name.upper(), cur, cast))
        return s

    def output_config(self) -> dict:
        """everything that can change a parse result"""
        return dict(schema=SCHEMA, version=__version__, model_id=self.model_id, precision=self.precision,
                    repdet=self.repdet, max_tokens=self.max_tokens, max_retries=self.max_retries,
                    page_deadline_s=self.page_deadline_s, pdf_dpi=self.pdf_dpi, min_pdf_image_dim=self.min_pdf_image_dim,
                    max_render_pixels=self.max_render_pixels, prompt="chandra ocr_layout",
                    decoding=dict(temperature=0.0, top_p=0.1, retry="official: +0.2/try max 0.8, top_p 0.95"))

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.output_config(), sort_keys=True).encode()).hexdigest()[:16]

    def public(self) -> dict:
        d = asdict(self)
        d.pop("api_keys", None)
        return d
