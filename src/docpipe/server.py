"""docpipe HTTP API (FastAPI). Private/internal: every route except /v1/health needs an API key.

POST   /v1/jobs                    multipart `file` (+ pages, text_layer, include_raw) -> 202 {job_id, ...} (200 if the same
                                   job already exists for this key: idempotent)
GET    /v1/jobs/{id}               status + per-page status
GET    /v1/jobs/{id}/result        format=json|md|text (202 + status while running)
GET    /v1/jobs/{id}/pages/{n}     one finished page (202 while pending)
DELETE /v1/jobs/{id}               cancel; stored input and results are deleted
POST   /v1/parse                   the same job, waited for at most `wait` seconds (<= sync_wait_s): 200 result or 202 status
GET    /v1/health, /v1/ready       liveness; engine reachable
Errors: {"error": {"code", "message"}}.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import tempfile

from fastapi import FastAPI, File, Form, Header, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

from . import __version__
from .config import Settings
from .jobs import DONE, Conflict, JobManager, TooBusy
from .pipeline import Options, Pipeline
from .render import InputError, sniff
from .schema import to_markdown, to_text

_log = logging.getLogger("docpipe.server")


def err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


class BodyLimit:
    """ASGI middleware: refuse request bodies over `limit` bytes before they are parsed or spooled (Content-Length
    checked up front; chunked bodies counted while streaming: reading stops at the limit and the reply becomes 413,
    whatever error the body parser raised)."""

    def __init__(self, app, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT"):
            return await self.app(scope, receive, send)
        too_large = err(413, "too_large", f"request body exceeds {self.limit} bytes")
        cl = dict(scope.get("headers") or []).get(b"content-length")
        if cl is not None and cl.isdigit() and int(cl) > self.limit:
            return await too_large(scope, receive, send)
        state = {"seen": 0, "over": False, "replied": False}

        async def capped():
            if state["over"]:
                return {"type": "http.disconnect"}
            msg = await receive()
            if msg["type"] == "http.request":
                state["seen"] += len(msg.get("body", b""))
                if state["seen"] > self.limit:
                    state["over"] = True
                    raise _TooLarge()
            return msg

        async def guarded_send(msg):
            if not state["over"]:
                return await send(msg)
            if msg["type"] == "http.response.start" and not state["replied"]:
                state["replied"] = True
                await too_large(scope, receive, send)

        try:
            await self.app(scope, capped, guarded_send)
        except _TooLarge:
            pass
        if state["over"] and not state["replied"]:
            state["replied"] = True
            await too_large(scope, receive, send)


class _TooLarge(Exception):
    pass


def load_keys(s: Settings) -> dict[str, str]:
    """sha256(key) -> key name. Keys are never stored or logged in clear."""
    pairs = {}
    if s.api_keys_file:
        with open(s.api_keys_file) as f:
            pairs.update(json.load(f))
    for item in filter(None, (x.strip() for x in s.api_keys.split(","))):
        name, h = item.split(":", 1)
        pairs[name.strip()] = h.strip()
    return {h.lower(): name for name, h in pairs.items()}


def create_app(settings: Settings | None = None, pipeline: Pipeline | None = None) -> FastAPI:
    s = settings or Settings.from_env()
    keys = load_keys(s)
    if not keys and os.environ.get("DOCPIPE_ALLOW_NO_AUTH") != "1":
        raise SystemExit("docpipe: no API keys configured (DOCPIPE_API_KEYS or DOCPIPE_API_KEYS_FILE); "
                         "set DOCPIPE_ALLOW_NO_AUTH=1 only for a local, single-user run")
    state: dict = {}

    @contextlib.asynccontextmanager
    async def lifespan(app):
        p = pipeline or Pipeline(s)
        jm = JobManager(p)
        state.update(p=p, jm=jm)
        n = jm.recover()
        if n:
            _log.info("recovered %d unfinished jobs", n)

        async def purger():
            while True:
                await asyncio.sleep(600)
                try:
                    jm.purge()
                except Exception:
                    _log.exception("purge failed")

        pt = asyncio.create_task(purger())
        yield
        pt.cancel()
        await jm.close()
        if hasattr(p.backend, "close"):
            await p.backend.close()
        p.pool.close()

    app = FastAPI(title="docpipe", version=__version__, lifespan=lifespan)
    app.add_middleware(BodyLimit, limit=s.max_upload_bytes + 1_000_000)     # file limit + room for the form fields

    @app.exception_handler(RequestValidationError)
    async def _bad(request, exc):
        return err(422, "bad_request", str(exc.errors())[:500])

    def key_of(request: Request) -> str | None:
        k = request.headers.get("x-api-key")
        a = request.headers.get("authorization", "")
        if not k and a.lower().startswith("bearer "):
            k = a[7:].strip()
        if not keys:
            return "local"
        if not k:
            return None
        return keys.get(hashlib.sha256(k.encode()).hexdigest())

    async def receive(upload: UploadFile) -> tuple[str, int, str, str]:
        """stream the upload to a temp file under data_dir: byte limit, sha256, type sniffing"""
        tmpdir = os.path.join(s.data_dir, "tmp")
        os.makedirs(tmpdir, exist_ok=True)
        fd, path = tempfile.mkstemp(dir=tmpdir)
        h, n, head = hashlib.sha256(), 0, b""
        try:
            with os.fdopen(fd, "wb") as out:
                while True:
                    chunk = await upload.read(1 << 20)
                    if not chunk:
                        break
                    n += len(chunk)
                    if n > s.max_upload_bytes:
                        raise InputError("too_large", f"upload exceeds {s.max_upload_bytes} bytes", 413)
                    if len(head) < 2048:
                        head += chunk[:2048 - len(head)]
                    h.update(chunk)
                    out.write(chunk)
            if n == 0:
                raise InputError("empty_file", "the uploaded file is empty", 422)
            return path, n, h.hexdigest(), sniff(head)
        except Exception:
            with contextlib.suppress(OSError):
                os.remove(path)
            raise

    async def make_job(request, file, pages, text_layer, include_raw, idem):
        key = key_of(request)
        if key is None:
            return None, err(401, "unauthorized", "missing or unknown API key")
        if text_layer not in ("auto", "ignore"):
            return None, err(422, "bad_option", "text_layer must be auto or ignore")
        try:
            path, size, sha, mime = await receive(file)
            job, created = await state["jm"].submit(key, path, filename=os.path.basename(file.filename or "upload"),
                                                    size=size, sha256=sha, mime=mime,
                                                    opts=Options(text_layer=text_layer, include_raw=include_raw),
                                                    pages_spec=pages, idem_header=idem)
        except InputError as e:
            return None, err(e.status, e.code, e.message)
        except Conflict as e:
            return None, err(409, "idempotency_conflict", str(e))
        except TooBusy as e:
            return None, err(429, "too_many_jobs", str(e))
        return (key, job, created), None

    @app.get("/v1/health")
    async def health():
        return {"status": "ok", "version": __version__}

    @app.get("/v1/ready")
    async def ready(request: Request):
        if key_of(request) is None:
            return err(401, "unauthorized", "missing or unknown API key")
        ok = await state["p"].backend.ready()
        body = {"ready": ok, "model": state["p"].model_label(), "config_hash": state["jm"].config_hash,
                "text_layer_fast_path": state["p"]._pdftotext}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.post("/v1/jobs")
    async def create_job(request: Request, file: UploadFile = File(...), pages: str | None = Form(None),
                         text_layer: str = Form("auto"), include_raw: bool = Form(False),
                         idempotency_key: str | None = Header(None)):
        r, e = await make_job(request, file, pages, text_layer, include_raw, idempotency_key)
        if e:
            return e
        key, job, created = r
        v = state["jm"].status_view(job)
        return JSONResponse(v, status_code=202 if created else 200)

    @app.post("/v1/parse")
    async def parse_sync(request: Request, file: UploadFile = File(...), pages: str | None = Form(None),
                         text_layer: str = Form("auto"), include_raw: bool = Form(False),
                         format: str = Form("json"), include_furniture: bool = Form(False),
                         wait: float = Form(None), idempotency_key: str | None = Header(None)):
        r, e = await make_job(request, file, pages, text_layer, include_raw, idempotency_key)
        if e:
            return e
        key, job, _ = r
        jm = state["jm"]
        await jm.wait(job["id"], min(s.sync_wait_s, wait if wait is not None else s.sync_wait_s))
        job = jm.get(key, job["id"])
        if job["status"] not in DONE:
            return JSONResponse(jm.status_view(job), status_code=202)
        return render_result(jm, job, format, include_furniture)

    def render_result(jm, job, fmt, include_furniture):
        doc = jm.document(job)
        if fmt == "md":
            return PlainTextResponse(to_markdown(doc, include_furniture), media_type="text/markdown; charset=utf-8")
        if fmt == "text":
            return PlainTextResponse(to_text(doc, include_furniture))
        return JSONResponse(doc.dump())

    @app.get("/v1/jobs/{job_id}")
    async def get_job(request: Request, job_id: str):
        key = key_of(request)
        if key is None:
            return err(401, "unauthorized", "missing or unknown API key")
        job = state["jm"].get(key, job_id)
        if job is None:
            return err(404, "not_found", "no such job")
        return state["jm"].status_view(job)

    @app.get("/v1/jobs/{job_id}/result")
    async def get_result(request: Request, job_id: str, format: str = Query("json", pattern="^(json|md|text)$"),
                         include_furniture: bool = False):
        key = key_of(request)
        if key is None:
            return err(401, "unauthorized", "missing or unknown API key")
        jm = state["jm"]
        job = jm.get(key, job_id)
        if job is None:
            return err(404, "not_found", "no such job")
        if job["status"] == "cancelled":
            return err(410, "cancelled", "the job was cancelled and its data deleted")
        if job["status"] not in DONE:
            return JSONResponse(jm.status_view(job), status_code=202)
        return render_result(jm, job, format, include_furniture)

    @app.get("/v1/jobs/{job_id}/pages/{n}")
    async def get_page(request: Request, job_id: str, n: int):
        key = key_of(request)
        if key is None:
            return err(401, "unauthorized", "missing or unknown API key")
        jm = state["jm"]
        job = jm.get(key, job_id)
        if job is None:
            return err(404, "not_found", "no such job")
        if job["status"] == "cancelled":
            return err(410, "cancelled", "the job was cancelled and its data deleted")
        if job["status"] in DONE:                     # finished: the page as in the document (heading levels normalised)
            pg = next((p for p in jm.document(job).pages if p.page == n), None)
        else:                                         # running: the stored page (raw heading levels)
            pg = jm.page(job, n)
        if pg is None:
            known = any(p["page"] == n for p in jm.status_view(job)["pages"])
            return err(404, "not_found", "no such page in this job") if not known else \
                JSONResponse({"page": n, "status": "pending"}, status_code=202)
        return JSONResponse(pg.model_dump(mode="json"))

    @app.delete("/v1/jobs/{job_id}")
    async def delete_job(request: Request, job_id: str):
        key = key_of(request)
        if key is None:
            return err(401, "unauthorized", "missing or unknown API key")
        ok = await state["jm"].cancel(key, job_id)
        if not ok:
            return err(404, "not_found", "no such job")
        return {"job_id": job_id, "status": "cancelled"}

    return app


def app_from_env() -> FastAPI:
    return create_app()
