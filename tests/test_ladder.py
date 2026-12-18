import asyncio
import time

from docpipe.chandra import BackendError, Completion, run_ladder
from conftest import LOOP_HTML, PAGE_HTML, FakeBackend

GOOD = Completion(PAGE_HTML, "stop", 300)
LOOP = Completion(LOOP_HTML, "repetition", 900)          # stopped by vLLM repetition_detection
LOOP_LEN = Completion(LOOP_HTML, "length", 12384)         # ran to the token cap
NOLAYOUT = Completion("just some words " + "la " * 300, "length", 12384)


def run(backend, deadline_s=600.0, **kw):
    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)

    r = asyncio.run(run_ladder(backend, "b64", page_no=1, width=612, height=792,
                               deadline=time.monotonic() + deadline_s, sleep=fake_sleep, **kw))
    return r, sleeps


def test_clean_greedy():
    be = FakeBackend([GOOD])
    r, _ = run(be)
    assert r.rung == "greedy" and len(r.attempts) == 1 and all(b.quality == "exact" for b in r.blocks)
    assert be.calls[0]["temperature"] == 0.0 and be.calls[0]["top_p"] == 0.1 and be.calls[0]["max_tokens"] == 12384


def test_official_retry_schedule_after_repeats():
    be = FakeBackend([LOOP, LOOP, GOOD])
    r, sleeps = run(be)
    assert r.rung == "retry" and len(r.attempts) == 3 and "retries:2" in r.flags
    assert [round(c["temperature"], 6) for c in be.calls] == [0.0, 0.2, 0.4]
    assert [c["top_p"] for c in be.calls] == [0.1, 0.95, 0.95]
    assert sleeps == []                                      # no wait after a repeat, only after errors
    assert all(b.quality == "exact" for b in r.blocks)


def test_error_backoff_then_success():
    be = FakeBackend([BackendError("HTTP 500"), BackendError("HTTP 503"), GOOD])
    r, sleeps = run(be)
    assert r.rung == "retry" and sleeps == [2, 4]            # official 2*(retries+1)


def test_retry_budget_and_partial_salvage():
    be = FakeBackend([LOOP] * 10)
    r, _ = run(be)
    assert len(be.calls) == 7                                # greedy + MAX_VLLM_RETRIES (6)
    assert [round(c["temperature"], 6) for c in be.calls] == [0.0, 0.2, 0.4, 0.6, 0.8, 0.8, 0.8]
    assert r.rung == "partial" and len(r.blocks) == 1 and r.blocks[0].quality == "repaired"
    assert r.blocks[0].text == "First paragraph is fine." and "partial" in r.flags


def test_length_without_repeat_is_not_retried():
    be = FakeBackend([Completion(LOOP_HTML.replace("0 0 0 0 " * 400, "unique words " + " ".join(map(str, range(3000)))),
                                 "length", 12384)])
    r, _ = run(be)
    assert len(be.calls) == 1 and r.rung == "partial" and "finish:length" in r.flags


def test_tag_strip_when_no_block_survives():
    be = FakeBackend([NOLAYOUT] * 7)
    r, _ = run(be)
    assert r.rung == "tag_strip" and r.blocks[0].quality == "degraded" and r.blocks[0].bbox is None


def test_all_errors_fail():
    be = FakeBackend([BackendError("down")] * 7)
    r, sleeps = run(be)
    assert r.rung == "failed" and r.blocks == [] and len(be.calls) == 7 and sleeps == [2, 4, 6, 8, 10, 12]


def test_one_deadline_for_all_attempts():
    be = FakeBackend(default=LOOP, delay=0.3)
    t = time.monotonic()
    r, _ = run(be, deadline_s=1.0, min_attempt_s=0.2)
    assert time.monotonic() - t < 1.5
    assert len(be.calls) <= 4 and "deadline" in r.flags
    assert r.rung == "partial"                               # the partial blocks of what came back are still returned


def test_blank_page():
    be = FakeBackend([Completion('<div data-bbox="0 0 1000 1000" data-label="Blank-Page"></div>', "stop", 10)])
    r, _ = run(be)
    assert r.rung == "greedy" and r.blank and r.blocks == []


def test_vllm_request_matches_the_official_client():
    """the HTTP body the real backend sends: image first, then the ocr_layout prompt; greedy settings; loop abort"""
    import json as _json

    import httpx

    from docpipe.chandra import VLLMBackend
    from docpipe.prompts import OCR_LAYOUT_PROMPT

    seen = []

    def handler(req):
        seen.append(_json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "<think>\n\n</think>\n\n" + PAGE_HTML},
                                                      "finish_reason": "stop"}], "usage": {"completion_tokens": 42}})

    async def go():
        be = VLLMBackend("http://x/v1", "chandra", 4, {"min_pattern_size": 30, "max_pattern_size": 90, "min_count": 10})
        be.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        r = await run_ladder(be, "QUJD", page_no=1, width=612, height=792, deadline=time.monotonic() + 60)
        await be.close()
        return r

    r = asyncio.run(go())
    body = seen[0]
    assert body["model"] == "chandra" and body["temperature"] == 0.0 and body["top_p"] == 0.1
    assert body["max_tokens"] == 12384 and body["seed"] == 0
    content = body["messages"][0]["content"]
    assert content[0] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    assert content[1] == {"type": "text", "text": OCR_LAYOUT_PROMPT}
    assert body["repetition_detection"] == {"min_pattern_size": 30, "max_pattern_size": 90, "min_count": 10}
    assert r.rung == "greedy" and r.raw.startswith("<div")          # the empty think echo is stripped
