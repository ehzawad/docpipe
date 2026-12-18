"""API behaviour with a scripted engine (no GPU): jobs, polling, per-page results, idempotency and per-key scoping,
cancel, the sync endpoint's bounded wait, limits, text-layer fast path."""

import hashlib
import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from docpipe.config import Settings
from docpipe.pipeline import Pipeline
from docpipe.render import WorkerPool
from docpipe.server import create_app
from conftest import FakeBackend
from pdfgen import ENGLISH, lines, make_pdf

KEY_A, KEY_B = "key-a-secret", "key-b-secret"


def _png(color="white"):
    b = io.BytesIO()
    Image.new("RGB", (300, 200), color).save(b, format="PNG")
    return b.getvalue()


@pytest.fixture
def make_client(tmp_path):
    made = []

    def make(backend=None, **overrides):
        s = Settings(data_dir=str(tmp_path / f"data{len(made)}"), cpu_workers=1,
                     api_keys=f"a:{hashlib.sha256(KEY_A.encode()).hexdigest()},b:{hashlib.sha256(KEY_B.encode()).hexdigest()}")
        for k, v in overrides.items():
            setattr(s, k, v)
        be = backend or FakeBackend()
        p = Pipeline(s, backend=be, pool=WorkerPool(1))
        c = TestClient(create_app(s, p))
        c.__enter__()
        made.append(c)
        return c, be

    yield make
    for c in made:
        c.__exit__(None, None, None)


def H(key):
    return {"Authorization": f"Bearer {key}"}


def wait_done(c, jid, key=KEY_A, timeout=30):
    t = time.time()
    while time.time() - t < timeout:
        st = c.get(f"/v1/jobs/{jid}", headers=H(key)).json()
        if st["status"] in ("succeeded", "partial", "failed", "cancelled"):
            return st
        time.sleep(0.05)
    raise AssertionError(f"job {jid} still {st['status']}")


def test_auth_required(make_client):
    c, _ = make_client()
    assert c.get("/v1/health").status_code == 200
    assert c.post("/v1/jobs", files={"file": ("a.png", _png())}).status_code == 401
    assert c.get("/v1/jobs/x", headers=H("wrong")).status_code == 401
    assert c.get("/v1/ready", headers={"X-API-Key": KEY_A}).json()["ready"] is True


def test_async_job_lifecycle(make_client):
    c, be = make_client()
    r = c.post("/v1/jobs", files={"file": ("page.png", _png())}, headers=H(KEY_A))
    assert r.status_code == 202
    jid = r.json()["job_id"]
    st = wait_done(c, jid)
    assert st["status"] == "succeeded" and st["pages"][0]["path"] == "chandra" and st["pages"][0]["quality"] == "exact"
    doc = c.get(f"/v1/jobs/{jid}/result", headers=H(KEY_A)).json()
    assert doc["schema"] == "docpipe/1" and doc["source"]["mime"] == "image/png"
    assert doc["pages"][0]["units"] == "px" and doc["pages"][0]["width"] == 300
    assert [b["type"] for b in doc["pages"][0]["blocks"]][:2] == ["page_header", "title"]
    pg = c.get(f"/v1/jobs/{jid}/pages/1", headers=H(KEY_A)).json()
    assert pg["page"] == 1 and pg["engine"]["ladder"] == "greedy"
    assert pg["blocks"] == doc["pages"][0]["blocks"]                    # same as in the document (normalised headings)
    md = c.get(f"/v1/jobs/{jid}/result", params={"format": "md"}, headers=H(KEY_A))
    assert md.headers["content-type"].startswith("text/markdown") and "# Docpipe Test Page" in md.text
    assert c.get(f"/v1/jobs/{jid}/pages/9", headers=H(KEY_A)).status_code == 404


def test_idempotency_and_key_scoping(make_client):
    c, be = make_client()
    f = _png()
    j1 = c.post("/v1/jobs", files={"file": ("a.png", f)}, headers=H(KEY_A)).json()["job_id"]
    wait_done(c, j1)
    r2 = c.post("/v1/jobs", files={"file": ("renamed.png", f)}, headers=H(KEY_A))
    assert r2.status_code == 200 and r2.json()["job_id"] == j1           # same bytes + options -> same job
    assert len(be.calls) == 1                                            # not recomputed
    rb = c.post("/v1/jobs", files={"file": ("a.png", f)}, headers=H(KEY_B))
    assert rb.status_code == 202 and rb.json()["job_id"] != j1           # another key never sees key A's job
    assert c.get(f"/v1/jobs/{j1}", headers=H(KEY_B)).status_code == 404
    assert c.get(f"/v1/jobs/{j1}/result", headers=H(KEY_B)).status_code == 404
    assert c.delete(f"/v1/jobs/{j1}", headers=H(KEY_B)).status_code == 404
    r3 = c.post("/v1/jobs", files={"file": ("a.png", f)}, data={"text_layer": "ignore"}, headers=H(KEY_A))
    assert r3.json()["job_id"] != j1                                     # different options -> different job


def test_idempotency_key_header_conflict(make_client):
    c, _ = make_client()
    h = {**H(KEY_A), "Idempotency-Key": "req-1"}
    j = c.post("/v1/jobs", files={"file": ("a.png", _png())}, headers=h).json()["job_id"]
    assert c.post("/v1/jobs", files={"file": ("a.png", _png())}, headers=h).json()["job_id"] == j
    r = c.post("/v1/jobs", files={"file": ("b.png", _png("black"))}, headers=h)
    assert r.status_code == 409 and r.json()["error"]["code"] == "idempotency_conflict"


def test_cancel_deletes_and_is_not_reused(make_client):
    c, be = make_client(FakeBackend(delay=5.0))
    f = _png()
    j = c.post("/v1/jobs", files={"file": ("a.png", f)}, headers=H(KEY_A)).json()["job_id"]
    time.sleep(0.2)
    assert c.delete(f"/v1/jobs/{j}", headers=H(KEY_A)).json()["status"] == "cancelled"
    assert c.get(f"/v1/jobs/{j}", headers=H(KEY_A)).json()["status"] == "cancelled"
    assert c.get(f"/v1/jobs/{j}/result", headers=H(KEY_A)).status_code == 410
    r = c.post("/v1/jobs", files={"file": ("a.png", f)}, headers=H(KEY_A))
    assert r.status_code == 202 and r.json()["job_id"] != j              # a cancelled job is never handed back


def test_sync_parse_bounded_wait(make_client):
    c, _ = make_client()
    r = c.post("/v1/parse", files={"file": ("a.png", _png())}, headers=H(KEY_A))
    assert r.status_code == 200 and r.json()["status"] == "succeeded"
    r = c.post("/v1/parse", files={"file": ("a.png", _png())}, data={"format": "md"}, headers=H(KEY_A))
    assert "# Docpipe Test Page" in r.text
    c2, _ = make_client(FakeBackend(delay=3.0))
    t = time.time()
    r = c2.post("/v1/parse", files={"file": ("slow.png", _png("gray"))}, data={"wait": "0.5"}, headers=H(KEY_A))
    assert r.status_code == 202 and r.json()["status"] in ("queued", "running") and time.time() - t < 2.5
    st = wait_done(c2, r.json()["job_id"])                               # the same job finishes in the background
    assert st["status"] == "succeeded"


def test_upload_limits(make_client):
    c, _ = make_client(max_upload_bytes=1000, max_image_pixels=50_000)
    big = c.post("/v1/jobs", files={"file": ("a.bin", b"%PDF-" + b"x" * 5000)}, headers=H(KEY_A))
    assert big.status_code == 413 and big.json()["error"]["code"] == "too_large"       # streamed limit (file part)
    huge = c.post("/v1/jobs", files={"file": ("a.bin", b"%PDF-" + b"x" * 2_000_000)}, headers=H(KEY_A))
    assert huge.status_code == 413 and huge.json()["error"]["code"] == "too_large"     # refused before parsing (body)
    r = c.post("/v1/jobs", files={"file": ("a.png", _png())}, headers=H(KEY_A))   # 300x200 = 60k decoded pixels
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_many_pixels"
    r = c.post("/v1/jobs", files={"file": ("a.zip", b"PK\x03\x04zip")}, headers=H(KEY_A))
    assert r.status_code == 415
    r = c.post("/v1/jobs", files={"file": ("e.png", b"")}, headers=H(KEY_A))
    assert r.status_code == 422


def test_active_job_cap_per_key(make_client):
    c, _ = make_client(FakeBackend(delay=3.0), max_active_jobs_per_key=2)
    codes = [c.post("/v1/jobs", files={"file": (f"{i}.png", _png((i, i, i)))}, headers=H(KEY_A)).status_code
             for i in range(3)]
    assert codes == [202, 202, 429]
    assert c.post("/v1/jobs", files={"file": ("b.png", _png((9, 9, 9)))}, headers=H(KEY_B)).status_code == 202


def test_pdf_text_layer_fast_path_and_ignore(make_client):
    from docpipe import textlayer
    if not textlayer.pdftotext_available():
        pytest.skip("pdftotext not installed")
    c, be = make_client()
    pdf = make_pdf([dict(runs=lines(ENGLISH)), dict(image=True)])        # page 1 born-digital, page 2 a picture
    j = c.post("/v1/jobs", files={"file": ("d.pdf", pdf)}, headers=H(KEY_A)).json()["job_id"]
    wait_done(c, j)
    doc = c.get(f"/v1/jobs/{j}/result", headers=H(KEY_A)).json()
    p1, p2 = doc["pages"]
    assert p1["engine"]["path"] == "text_layer" and p1["text_layer"]["usable"] and p1["blocks"][0]["source"] == "text_layer"
    assert p2["engine"]["path"] == "chandra" and p2["text_layer"]["reasons"] == ["no_text"] and p2["kind"] == "scanned"
    assert len(be.calls) == 1 and p1["units"] == "pt" and p1["width"] == 612
    j2 = c.post("/v1/jobs", files={"file": ("d.pdf", pdf)}, data={"text_layer": "ignore", "pages": "1"},
                headers=H(KEY_A)).json()["job_id"]
    wait_done(c, j2)
    doc2 = c.get(f"/v1/jobs/{j2}/result", headers=H(KEY_A)).json()
    assert [p["page"] for p in doc2["pages"]] == [1] and doc2["pages"][0]["engine"]["path"] == "chandra"


def test_failed_page_is_reported_not_raised(make_client):
    from docpipe.chandra import BackendError
    c, _ = make_client(FakeBackend(default=BackendError("HTTP 500")), max_retries=1)
    j = c.post("/v1/jobs", files={"file": ("a.png", _png())}, headers=H(KEY_A)).json()["job_id"]
    st = wait_done(c, j)
    assert st["status"] == "failed"
    doc = c.get(f"/v1/jobs/{j}/result", headers=H(KEY_A)).json()
    assert doc["pages"][0]["quality"] == "failed" and doc["pages"][0]["errors"][0]["code"] == "ocr_failed"
    r = c.post("/v1/jobs", files={"file": ("a.png", _png())}, headers=H(KEY_A))   # a failed job is retried, not handed back
    assert r.status_code == 202 and r.json()["job_id"] != j


def test_restart_resumes_unfinished_jobs(make_client, tmp_path):
    dd = str(tmp_path / "shared")
    c, _ = make_client(FakeBackend(delay=30.0), data_dir=dd)
    j = c.post("/v1/jobs", files={"file": ("a.png", _png())}, headers=H(KEY_A)).json()["job_id"]
    time.sleep(0.3)
    c.__exit__(None, None, None)                                         # server stops mid-job
    c2, be2 = make_client(FakeBackend(), data_dir=dd)                    # restart on the same store
    st = wait_done(c2, j)
    assert st["status"] == "succeeded" and len(be2.calls) == 1


def test_chunked_body_is_capped_while_streaming(make_client):
    c, _ = make_client(max_upload_bytes=1000)

    def gen():                                                           # a valid multipart stream, 10 MB, chunked
        yield (b'--zz\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n'
               b"Content-Type: application/pdf\r\n\r\n%PDF-")
        for _ in range(100):
            yield b"x" * 100_000
        yield b"\r\n--zz--\r\n"

    r = c.post("/v1/jobs", content=gen(), headers={**H(KEY_A), "content-type": "multipart/form-data; boundary=zz"})
    assert r.status_code == 413
