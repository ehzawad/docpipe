"""Throughput through the docpipe API (run on the GPU VM): submit all files at once, wait for all, report pages/s
(first submit -> last job done), per-page timings, and path / ladder / quality counts.

usage: python bench_throughput.py --server URL --label NAME --text-layer auto|ignore --out OUT.json FILE...
       (API key from DOCPIPE_API_KEY; the server's DOCPIPE_MAX_ACTIVE_JOBS_PER_KEY must be >= the number of files)
"""

import argparse
import collections
import json
import os
import statistics
import time

import httpx


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--label", required=True)
    ap.add_argument("--text-layer", default="ignore")
    ap.add_argument("--out", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    c = httpx.Client(base_url=a.server, headers={"Authorization": f"Bearer {os.environ['DOCPIPE_API_KEY']}"}, timeout=600)
    t0 = time.time()
    jobs = {}
    for p in a.files:
        with open(p, "rb") as f:
            r = c.post("/v1/jobs", files={"file": (os.path.basename(p), f)}, data={"text_layer": a.text_layer},
                       headers={"Idempotency-Key": f"{a.label}:{os.path.basename(p)}:{t0}"})
        r.raise_for_status()
        jobs[p] = r.json()["job_id"]
    done = {}
    while len(done) < len(jobs):
        for p, j in jobs.items():
            if p in done:
                continue
            st = c.get(f"/v1/jobs/{j}").json()
            if st["status"] in ("succeeded", "partial", "failed", "cancelled"):
                done[p] = time.time()
        time.sleep(0.5)
    wall = max(done.values()) - t0
    pages, model_ms, tl_ms, render_ms = [], [], [], []
    for p, j in jobs.items():
        d = c.get(f"/v1/jobs/{j}/result").json()
        for pg in d["pages"]:
            pages.append(pg)
            tm = pg["timings_ms"]
            if "model" in tm:
                model_ms.append(tm["model"])
            if "render" in tm:
                render_ms.append(tm["render"])
            if pg["engine"]["path"] == "text_layer":
                tl_ms.append(tm.get("text_layer", 0))
    n = len(pages)
    path = collections.Counter(p["engine"]["path"] for p in pages)
    rep = {
        "label": a.label, "text_layer": a.text_layer, "files": len(jobs), "pages": n, "wall_s": round(wall, 1),
        "pages_per_s": round(n / wall, 3), "path": dict(path),
        "ladder": dict(collections.Counter(p["engine"]["ladder"] for p in pages)),
        "quality": dict(collections.Counter(p["quality"] for p in pages)),
        "status": dict(collections.Counter(p["status"] for p in pages)),
        "text_layer_reasons": dict(collections.Counter(",".join(p["text_layer"]["reasons"]) or "usable" for p in pages
                                                       if p["text_layer"]["present"] or p["text_layer"]["reasons"])),
        "model_ms_p50": pct(model_ms, 0.5), "model_ms_p90": pct(model_ms, 0.9), "model_ms_max": max(model_ms or [0]),
        "render_ms_p50": pct(render_ms, 0.5), "text_layer_ms_p50": pct(tl_ms, 0.5), "text_layer_ms_p90": pct(tl_ms, 0.9),
        "attempts_mean": round(statistics.mean(p["engine"]["attempts"] for p in pages), 3),
    }
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
