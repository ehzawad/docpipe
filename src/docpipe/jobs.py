"""Job store and runner. SQLite (WAL) for jobs and per-page results, files on disk, everything scoped by API key id.

Idempotency: within one key, the same file bytes + the same options + the same pipeline config = the same job (or the
client's Idempotency-Key header; reusing it for a different request is a 409). Only queued, running and succeeded jobs are
handed back; a cancelled, failed or partial job is replaced by a fresh one (so a resubmit retries failed pages).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import threading
import time
import uuid

from .pipeline import FileInfo, Options, Pipeline, assemble, doc_status, parse_pages
from .render import InputError
from .schema import Document, Page

_log = logging.getLogger("docpipe.jobs")
DONE = ("succeeded", "partial", "failed", "cancelled")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, key_id TEXT NOT NULL, idem TEXT NOT NULL, fingerprint TEXT NOT NULL, status TEXT NOT NULL,
  created REAL NOT NULL, updated REAL NOT NULL, finished REAL, filename TEXT, mime TEXT, bytes INTEGER, sha256 TEXT,
  n_pages INTEGER, sizes TEXT, units TEXT, sel_pages TEXT, options TEXT, config_hash TEXT, error TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS jobs_idem ON jobs(key_id, idem);
CREATE TABLE IF NOT EXISTS pages (
  job_id TEXT NOT NULL, page INTEGER NOT NULL, status TEXT NOT NULL, result TEXT, PRIMARY KEY (job_id, page));
"""


class Conflict(Exception):
    pass


class TooBusy(Exception):
    pass


class JobManager:
    def __init__(self, pipeline: Pipeline):
        self.p = pipeline
        self.s = pipeline.settings
        os.makedirs(self.s.data_dir, exist_ok=True)
        self.db = sqlite3.connect(os.path.join(self.s.data_dir, "docpipe.sqlite3"), check_same_thread=False,
                                  isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA_SQL)
        self.lock = threading.Lock()
        self.tasks: dict[str, asyncio.Task] = {}
        self.events: dict[str, asyncio.Event] = {}
        self.config_hash = self.s.config_hash()

    # ------------------------------------------------------------ db helpers
    def _q(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def _x(self, sql, args=()):
        with self.lock:
            self.db.execute(sql, args)

    def job_dir(self, key_id: str, job_id: str) -> str:
        return os.path.join(self.s.data_dir, "keys", hashlib.sha256(key_id.encode()).hexdigest()[:16], job_id)

    def get(self, key_id: str, job_id: str):
        r = self._q("SELECT * FROM jobs WHERE id=? AND key_id=?", (job_id, key_id))
        return r[0] if r else None

    # ------------------------------------------------------------ submit
    async def submit(self, key_id: str, tmp_path: str, *, filename: str, size: int, sha256: str, mime: str, opts: Options,
                     pages_spec: str | None, idem_header: str | None) -> tuple[sqlite3.Row, bool]:
        fingerprint = hashlib.sha256(json.dumps(dict(sha256=sha256, opts=opts.canonical(), pages=pages_spec or "",
                                                     config=self.config_hash), sort_keys=True).encode()).hexdigest()
        idem = ("h:" + hashlib.sha256(idem_header.encode()).hexdigest()) if idem_header else ("f:" + fingerprint)
        old = self._q("SELECT * FROM jobs WHERE key_id=? AND idem=?", (key_id, idem))
        if old:
            old = old[0]
            if old["fingerprint"] != fingerprint:
                _rm(tmp_path)
                raise Conflict("Idempotency-Key reused with a different file or different options")
            if old["status"] in ("queued", "running", "succeeded"):
                _rm(tmp_path)
                return old, False
            shutil.rmtree(self.job_dir(key_id, old["id"]), ignore_errors=True)    # cancelled / failed / partial: start fresh
            self._x("DELETE FROM pages WHERE job_id=?", (old["id"],))
            self._x("DELETE FROM jobs WHERE id=?", (old["id"],))
        active = self._q("SELECT COUNT(*) AS n FROM jobs WHERE key_id=? AND status IN ('queued','running')", (key_id,))[0]["n"]
        if active >= self.s.max_active_jobs_per_key:
            _rm(tmp_path)
            raise TooBusy(f"{active} active jobs for this key (limit {self.s.max_active_jobs_per_key})")
        job_id = uuid.uuid4().hex
        d = self.job_dir(key_id, job_id)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "input")
        shutil.move(tmp_path, path)
        try:
            info = await self.p.inspect(path, mime)
            sel = parse_pages(pages_spec, info.pages) or list(range(1, info.pages + 1))
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise
        now = time.time()
        self._x("INSERT INTO jobs (id,key_id,idem,fingerprint,status,created,updated,filename,mime,bytes,sha256,n_pages,sizes,"
                "units,sel_pages,options,config_hash) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (job_id, key_id, idem, fingerprint, "queued", now, now, filename, mime, size, sha256, info.pages,
                 json.dumps(info.sizes), info.units, json.dumps(sel), json.dumps(opts.canonical()), self.config_hash))
        with self.lock:
            self.db.executemany("INSERT INTO pages (job_id,page,status) VALUES (?,?,?)", [(job_id, n, "pending") for n in sel])
        self._start(job_id)
        return self._q("SELECT * FROM jobs WHERE id=?", (job_id,))[0], True

    def _start(self, job_id: str):
        self.events.setdefault(job_id, asyncio.Event())
        self.tasks[job_id] = asyncio.create_task(self._run(job_id))

    # ------------------------------------------------------------ run
    async def _run(self, job_id: str):
        job = self._q("SELECT * FROM jobs WHERE id=?", (job_id,))[0]
        d = self.job_dir(job["key_id"], job_id)
        f = FileInfo(os.path.join(d, "input"), job["mime"], job["n_pages"], [tuple(x) for x in json.loads(job["sizes"])],
                     job["units"])
        o = json.loads(job["options"])
        opts = Options(text_layer=o["text_layer"], pages=None, include_raw=o["include_raw"])
        todo = [r["page"] for r in self._q("SELECT page FROM pages WHERE job_id=? AND status IN ('pending','running')", (job_id,))]
        self._x("UPDATE jobs SET status='running', updated=? WHERE id=?", (time.time(), job_id))
        sem = asyncio.Semaphore(max(1, self.s.inflight))

        async def one(n):
            async with sem:
                self._x("UPDATE pages SET status='running' WHERE job_id=? AND page=?", (job_id, n))
                pg = await self.p.process_page(f, n, opts)
                self._x("UPDATE pages SET status=?, result=? WHERE job_id=? AND page=?",
                        (pg.status, pg.model_dump_json(), job_id, n))
                self._x("UPDATE jobs SET updated=? WHERE id=?", (time.time(), job_id))

        try:
            await asyncio.gather(*(one(n) for n in todo))
            pages = self.pages(job_id)
            st = doc_status(pages)
            self._x("UPDATE jobs SET status=?, updated=?, finished=? WHERE id=?", (st, time.time(), time.time(), job_id))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            _log.exception("job %s crashed", job_id)
            self._x("UPDATE jobs SET status='failed', error=?, updated=?, finished=? WHERE id=?",
                    (f"{type(e).__name__}: {str(e)[:300]}", time.time(), time.time(), job_id))
        finally:
            ev = self.events.get(job_id)
            if ev:
                ev.set()
            self.tasks.pop(job_id, None)

    # ------------------------------------------------------------ views
    def pages(self, job_id: str) -> list[Page]:
        job = self._q("SELECT * FROM jobs WHERE id=?", (job_id,))[0]
        sizes = json.loads(job["sizes"] or "[]")
        out = []
        for r in self._q("SELECT * FROM pages WHERE job_id=? ORDER BY page", (job_id,)):
            if r["result"]:
                out.append(Page.model_validate_json(r["result"]))
            else:
                w, h = sizes[r["page"] - 1] if sizes else (0, 0)
                out.append(Page(page=r["page"], width=w, height=h, units=job["units"] or "pt", status=r["status"]))
        return out

    def status_view(self, job) -> dict:
        rows = self._q("SELECT page, status, result FROM pages WHERE job_id=? ORDER BY page", (job["id"],))
        pages, counts = [], {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            v = {"page": r["page"], "status": r["status"]}
            if r["result"]:
                p = json.loads(r["result"])
                v.update(path=p["engine"]["path"], quality=p.get("quality"), ladder=p["engine"].get("ladder"))
            pages.append(v)
        return {"job_id": job["id"], "status": job["status"], "created": job["created"], "updated": job["updated"],
                "filename": job["filename"], "pages_total": len(rows), "counts": counts, "pages": pages,
                "error": job["error"]}

    def document(self, job) -> Document:
        pages = self.pages(job["id"]) if job["status"] != "cancelled" else []
        return assemble(job_id=job["id"], sha256=job["sha256"], filename=job["filename"], mime=job["mime"], size=job["bytes"],
                        n_pages=job["n_pages"], pages=pages, status=job["status"], config_hash=job["config_hash"],
                        model=self.p.model_label(), options=json.loads(job["options"]))

    def page(self, job, n: int) -> Page | None:
        r = self._q("SELECT result, status FROM pages WHERE job_id=? AND page=?", (job["id"], n))
        if not r:
            return None
        return Page.model_validate_json(r[0]["result"]) if r[0]["result"] else None

    async def wait(self, job_id: str, timeout: float) -> bool:
        ev = self.events.get(job_id)
        if ev is None:
            row = self._q("SELECT status FROM jobs WHERE id=?", (job_id,))
            return bool(row) and row[0]["status"] in DONE
        try:
            await asyncio.wait_for(ev.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    # ------------------------------------------------------------ cancel / purge / recover
    async def cancel(self, key_id: str, job_id: str) -> bool:
        job = self.get(key_id, job_id)
        if job is None:
            return False
        t = self.tasks.get(job_id)
        if t is not None:
            t.cancel()
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._x("UPDATE jobs SET status='cancelled', updated=?, finished=? WHERE id=?", (time.time(), time.time(), job_id))
        self._x("DELETE FROM pages WHERE job_id=?", (job_id,))
        shutil.rmtree(self.job_dir(key_id, job_id), ignore_errors=True)
        ev = self.events.get(job_id)
        if ev:
            ev.set()
        return True

    def purge(self, now: float | None = None) -> int:
        cut = (now or time.time()) - self.s.retention_h * 3600
        old = self._q("SELECT id, key_id FROM jobs WHERE updated < ? AND status IN ('succeeded','partial','failed','cancelled')",
                      (cut,))
        for r in old:
            shutil.rmtree(self.job_dir(r["key_id"], r["id"]), ignore_errors=True)
            self._x("DELETE FROM pages WHERE job_id=?", (r["id"],))
            self._x("DELETE FROM jobs WHERE id=?", (r["id"],))
            self.events.pop(r["id"], None)
        return len(old)

    def recover(self) -> int:
        """restart jobs left queued/running by a previous process (finished pages are kept)"""
        rows = self._q("SELECT id FROM jobs WHERE status IN ('queued','running')")
        for r in rows:
            self._x("UPDATE pages SET status='pending' WHERE job_id=? AND status='running'", (r["id"],))
            self._start(r["id"])
        return len(rows)

    async def close(self):
        for t in list(self.tasks.values()):
            t.cancel()
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)


def _rm(p):
    try:
        os.remove(p)
    except OSError:
        pass
