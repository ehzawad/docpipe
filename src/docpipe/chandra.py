"""Chandra OCR 2 client (vLLM OpenAI-compatible server) and the per-page failure ladder.

Request = the official chandra/model/vllm.py request: the page image (scale_to_fit, PNG) then the ocr_layout prompt,
greedy (temperature 0, top_p 0.1), at most 12,384 new tokens. vLLM's repetition_detection stops loops early (gate M1c).
Ladder per page, one deadline and one attempt budget:
  1. greedy
  2. official retry while the output repeats or the request failed: temperature 0.2, 0.4 ... 0.8, top_p 0.95, at most
     6 retries (chandra MAX_VLLM_RETRIES); after an error wait 2*(k+1) s (official)
  3. partial: the closed layout blocks of the best unfinished attempt (quality repaired)
  4. tag strip: plain text of the best attempt, repeating tail cut (quality degraded)
  5. failed
"""

from __future__ import annotations

import asyncio
import base64
import io
import time
from dataclasses import dataclass, field

import httpx
from PIL import Image

from .parse import has_repeat, parse_page, strip_think, strip_tags, tag_strip
from .prompts import OCR_LAYOUT_PROMPT
from .schema import Block


def scale_to_fit(img: Image.Image, max_size=(3072, 2048), min_size=(1792, 28), grid_size=28) -> Image.Image:
    """verbatim logic of chandra/model/util.py scale_to_fit (datalab-to/chandra)"""
    width, height = img.size
    if width <= 0 or height <= 0:
        return img
    original_ar = width / height
    current_pixels = width * height
    max_pixels = max_size[0] * max_size[1]
    min_pixels = min_size[0] * min_size[1]
    scale = 1.0
    if current_pixels > max_pixels:
        scale = (max_pixels / current_pixels) ** 0.5
    elif current_pixels < min_pixels:
        scale = (min_pixels / current_pixels) ** 0.5
    w_blocks = max(1, round((width * scale) / grid_size))
    h_blocks = max(1, round(w_blocks * (height / width)))
    while (w_blocks * h_blocks * grid_size * grid_size) > max_pixels:
        if w_blocks == 1 and h_blocks == 1:
            break
        if w_blocks == 1:
            h_blocks -= 1
            continue
        if h_blocks == 1:
            w_blocks -= 1
            continue
        ar_w_loss = abs(((w_blocks - 1) / h_blocks) - original_ar)
        ar_h_loss = abs((w_blocks / (h_blocks - 1)) - original_ar)
        if ar_w_loss < ar_h_loss:
            w_blocks -= 1
        else:
            h_blocks -= 1
    new_width, new_height = w_blocks * grid_size, h_blocks * grid_size
    if (new_width, new_height) == (width, height):
        return img
    return img.resize((new_width, new_height), resample=Image.Resampling.LANCZOS)


def encode_page(img: Image.Image) -> tuple[str, tuple[int, int]]:
    img = scale_to_fit(img.convert("RGB"))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode(), img.size


class BackendError(Exception):
    """transport / server error (retried by the ladder, never shown as model output)"""


@dataclass
class Completion:
    text: str
    finish: str | None
    n_out: int = 0


class VLLMBackend:
    def __init__(self, base_url: str, model: str, inflight: int, repdet: dict | None, timeout: float = 900.0):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.models_url = base_url.rstrip("/") + "/models"
        self.model, self.repdet = model, repdet
        self.sem = asyncio.Semaphore(inflight)
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0),
                                        limits=httpx.Limits(max_connections=inflight + 8, max_keepalive_connections=inflight + 8))

    async def complete(self, png_b64: str, *, temperature: float, top_p: float, seed: int | None, max_tokens: int,
                       timeout: float) -> Completion:
        body = dict(model=self.model, messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64}},
            {"type": "text", "text": OCR_LAYOUT_PROMPT}]}], temperature=temperature, top_p=top_p, max_tokens=max_tokens)
        if seed is not None:
            body["seed"] = seed
        if self.repdet:
            body["repetition_detection"] = self.repdet
        async with self.sem:
            try:
                r = await self.client.post(self.url, json=body, timeout=max(1.0, timeout))
            except (httpx.TimeoutException, httpx.TransportError) as e:
                raise BackendError(f"{type(e).__name__}: {e}") from e
        if r.status_code != 200:
            raise BackendError(f"HTTP {r.status_code}: {r.text[:200]}")
        j = r.json()
        c = (j.get("choices") or [{}])[0]
        text = (c.get("message") or {}).get("content") or ""
        return Completion(text=strip_think(text), finish=c.get("finish_reason"), n_out=(j.get("usage") or {}).get("completion_tokens") or 0)

    async def ready(self) -> bool:
        try:
            r = await self.client.get(self.models_url, timeout=5.0)
            return r.status_code == 200
        except Exception:
            return False

    async def close(self):
        await self.client.aclose()


@dataclass
class Attempt:
    kind: str                 # greedy | retry
    temperature: float
    finish: str | None = None
    n_out: int = 0
    text: str = ""
    error: str | None = None
    repeat: bool = False
    sec: float = 0.0


@dataclass
class LadderResult:
    rung: str                 # greedy | retry | partial | tag_strip | failed
    blocks: list[Block]
    attempts: list[Attempt]
    finish: str | None
    blank: bool = False
    flags: list[str] = field(default_factory=list)
    raw: str = ""


def _clean(a: Attempt) -> bool:
    return a.error is None and not a.repeat and a.finish == "stop"


async def run_ladder(backend, png_b64: str, *, page_no: int, width: float, height: float, deadline: float,
                     max_retries: int = 6, max_tokens: int = 12384, min_attempt_s: float = 5.0,
                     sleep=asyncio.sleep) -> LadderResult:
    """deadline: absolute time.monotonic() value for this page"""
    attempts: list[Attempt] = []
    flags: list[str] = []

    async def once(kind: str, temperature: float, top_p: float, seed: int | None) -> Attempt:
        a = Attempt(kind, temperature)
        t = time.monotonic()
        left = deadline - t
        try:
            c = await asyncio.wait_for(backend.complete(png_b64, temperature=temperature, top_p=top_p, seed=seed,
                                                        max_tokens=max_tokens, timeout=left), timeout=left)
            a.text, a.finish, a.n_out = c.text, c.finish, c.n_out
            a.repeat = a.finish == "repetition" or has_repeat(a.text)
        except asyncio.TimeoutError:
            a.error = "deadline"
        except BackendError as e:
            a.error = str(e)[:300]
        a.sec = round(time.monotonic() - t, 3)
        attempts.append(a)
        return a

    a = await once("greedy", 0.0, 0.1, 0)
    retries = 0
    while not (a.error is None and not a.repeat) and retries < max_retries:
        if a.error == "deadline":
            break
        if a.error is not None:
            await sleep(2 * (retries + 1))
        if deadline - time.monotonic() < min_attempt_s:
            flags.append("deadline")
            break
        a = await once("retry", min(0.2 * (retries + 1), 0.8), 0.95, retries + 1)
        retries += 1
    if any(x.error == "deadline" for x in attempts):
        flags.append("deadline")
    if retries:
        flags.append(f"retries:{retries}")

    if _clean(a):
        blocks, info = parse_page(a.text, page_no, width, height, complete=True)
        if blocks or info["blank"]:
            return LadderResult("greedy" if a.kind == "greedy" else "retry", blocks, attempts, a.finish, info["blank"],
                                flags + (["retried"] if a.kind == "retry" else []), a.text)
    # unfinished (loop / no EOS / unparseable) or failed: best partial salvage over all attempts
    best, best_len, best_att = None, 0, None
    for x in attempts:
        if x.error is not None or not x.text:
            continue
        blocks, info = parse_page(x.text, page_no, width, height, complete=_clean(x))
        n = sum(len(b.text) for b in blocks)
        if n > best_len:
            best, best_len, best_att = (blocks, info), n, x
    if best is not None:
        blocks, info = best
        if not _clean(best_att):
            for b in blocks:
                b.quality = "repaired"
                if "partial" not in b.flags:
                    b.flags.append("partial")
        fl = flags + ["partial"] + (["loop_trimmed"] if info["dropped_dupes"] else []) + \
            ([f"finish:{best_att.finish}"] if best_att.finish != "stop" else [])
        return LadderResult("partial", blocks, attempts, best_att.finish, False, fl, best_att.text)
    texted = [x for x in attempts if x.error is None and x.text.strip()]
    if texted:
        x = max(texted, key=lambda x: len(strip_tags(x.text)))
        b = tag_strip(x.text, page_no)
        if b is not None:
            return LadderResult("tag_strip", [b], attempts, x.finish, False, flags + ["tag_strip"], x.text)
    errs = [x.error for x in attempts if x.error]
    return LadderResult("failed", [], attempts, a.finish, False, flags + (["error"] if errs else ["empty"]), a.text)
