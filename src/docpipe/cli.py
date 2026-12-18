"""docpipe command line.

  docpipe parse FILE... -o OUTDIR [--format json,md] [--pages 1-3] [--text-layer auto|ignore]
          local: runs the pipeline in this process against a vLLM server (--vllm-url, default DOCPIPE_VLLM_URL)
          remote: --server URL (+ DOCPIPE_API_KEY) submits jobs to a docpipe API and polls them
  docpipe serve [--host 127.0.0.1] [--port 8080]
  docpipe hash-key KEY        sha256 of an API key, for DOCPIPE_API_KEYS="name:<sha256>"
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time

from . import __version__


def _write(outdir: str, src: str, doc: dict | None, md: str | None, fmts: list[str]):
    os.makedirs(outdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]
    written = []
    if "json" in fmts and doc is not None:
        p = os.path.join(outdir, stem + ".json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
        written.append(p)
    if "md" in fmts and md is not None:
        p = os.path.join(outdir, stem + ".md")
        with open(p, "w", encoding="utf-8") as f:
            f.write(md)
        written.append(p)
    return written


async def _local(files, a, fmts) -> int:
    from .config import Settings
    from .pipeline import Options, Pipeline, assemble, doc_status, parse_pages
    from .render import InputError, sniff
    from .schema import to_markdown
    s = Settings.from_env()
    if a.vllm_url:
        s.vllm_url = a.vllm_url
    p = Pipeline(s)
    rc = 0
    try:
        for path in files:
            with open(path, "rb") as f:
                data = f.read()
            if len(data) > s.max_upload_bytes:
                print(f"{path}: too large ({len(data)} bytes)", file=sys.stderr); rc = 2; continue
            try:
                mime = sniff(data[:2048])
                info = await p.inspect(path, mime)
                sel = parse_pages(a.pages, info.pages) or list(range(1, info.pages + 1))
            except InputError as e:
                print(f"{path}: {e.code}: {e.message}", file=sys.stderr); rc = 2; continue
            opts = Options(text_layer=a.text_layer, include_raw=a.include_raw)
            t = time.time()
            pages = await asyncio.gather(*(p.process_page(info, n, opts) for n in sel))
            doc = assemble(job_id=None, sha256=hashlib.sha256(data).hexdigest(), filename=os.path.basename(path), mime=mime,
                           size=len(data), n_pages=info.pages, pages=list(pages), status=doc_status(list(pages)),
                           config_hash=s.config_hash(), model=p.model_label(), options=opts.canonical())
            out = _write(a.output, path, doc.dump(), to_markdown(doc, a.include_furniture), fmts)
            print(f"{path}: {doc.status}, {len(sel)} pages in {time.time() - t:.1f} s -> {', '.join(out)}")
            rc = rc or (0 if doc.status == "succeeded" else 1)
    finally:
        if hasattr(p.backend, "close"):
            await p.backend.close()
        p.pool.close()
    return rc


def _remote(files, a, fmts) -> int:
    import httpx
    key = os.environ.get("DOCPIPE_API_KEY", "")
    h = {"Authorization": f"Bearer {key}"} if key else {}
    base = a.server.rstrip("/")
    rc = 0
    with httpx.Client(timeout=300, headers=h) as c:
        jobs = []
        for path in files:
            data = {"text_layer": a.text_layer, "include_raw": str(a.include_raw).lower()}
            if a.pages:
                data["pages"] = a.pages
            with open(path, "rb") as f:
                r = c.post(f"{base}/v1/jobs", files={"file": (os.path.basename(path), f)}, data=data)
            if r.status_code not in (200, 202):
                print(f"{path}: HTTP {r.status_code} {r.text[:300]}", file=sys.stderr); rc = 2; continue
            jobs.append((path, r.json()["job_id"], time.time()))
        for path, jid, t in jobs:
            while True:
                st = c.get(f"{base}/v1/jobs/{jid}").json()
                if st["status"] in ("succeeded", "partial", "failed", "cancelled"):
                    break
                if time.time() - t > a.timeout:
                    print(f"{path}: still {st['status']} after {a.timeout} s (job {jid})", file=sys.stderr); rc = 3
                    st = None
                    break
                time.sleep(2)
            if st is None:
                continue
            doc = c.get(f"{base}/v1/jobs/{jid}/result", params={"format": "json"}).json() if "json" in fmts else None
            md = c.get(f"{base}/v1/jobs/{jid}/result",
                       params={"format": "md", "include_furniture": str(a.include_furniture).lower()}).text if "md" in fmts else None
            out = _write(a.output, path, doc, md, fmts)
            print(f"{path}: {st['status']} (job {jid}) in {time.time() - t:.1f} s -> {', '.join(out)}")
            rc = rc or (0 if st["status"] == "succeeded" else 1)
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(prog="docpipe", description=f"docpipe {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("parse", help="parse files to docpipe/1 JSON and Markdown")
    pp.add_argument("files", nargs="+")
    pp.add_argument("-o", "--output", default="docpipe_out")
    pp.add_argument("--format", default="json,md")
    pp.add_argument("--pages", default=None, help="e.g. 1-3,5")
    pp.add_argument("--text-layer", default="auto", choices=["auto", "ignore"])
    pp.add_argument("--include-raw", action="store_true")
    pp.add_argument("--include-furniture", action="store_true", help="keep page headers/footers in the Markdown")
    pp.add_argument("--server", default=None, help="docpipe API base URL (remote mode); key from DOCPIPE_API_KEY")
    pp.add_argument("--vllm-url", default=None, help="local mode: vLLM OpenAI base URL (default DOCPIPE_VLLM_URL)")
    pp.add_argument("--timeout", type=float, default=3600)
    sp = sub.add_parser("serve", help="run the HTTP API")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8080)
    kp = sub.add_parser("hash-key", help="sha256 of an API key")
    kp.add_argument("key")
    a = ap.parse_args(argv)
    if a.cmd == "hash-key":
        print(hashlib.sha256(a.key.encode()).hexdigest())
        return 0
    if a.cmd == "serve":
        import uvicorn
        uvicorn.run("docpipe.server:app_from_env", factory=True, host=a.host, port=a.port, log_level="info")
        return 0
    fmts = [x.strip() for x in a.format.split(",") if x.strip()]
    if a.server:
        return _remote(a.files, a, fmts)
    return asyncio.run(_local(a.files, a, fmts))


if __name__ == "__main__":
    sys.exit(main())
