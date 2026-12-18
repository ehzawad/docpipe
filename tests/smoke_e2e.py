"""End-to-end smoke test against a running docpipe API backed by a real Chandra vLLM server (run on the GPU VM).

5 public pages: arXiv 1706.03762 pages 2 and 8 as one PDF (text_layer auto: page 2 is prose and should take the CPU
text-layer path; page 8 holds Tables 2-3 and should go to Chandra), and three public-domain Bengali book scans from
Wikisource (PNG). Checks every page succeeds, the expected
content is there, the JSON validates against docpipe/1, idempotent resubmission, per-page GET, the sync endpoint, and
both CLI modes. Writes a JSON report and exits non-zero on any failed check.

usage: python smoke_e2e.py --server http://127.0.0.1:8080 --inputs DIR --out report.json [--vllm-url URL] [--docpipe BIN]
       (API key from DOCPIPE_API_KEY)
"""

import argparse
import json
import os
import subprocess
import sys
import time

import httpx

from docpipe.schema import Document

PDF = "attention_p2_p8.pdf"
BN = ["bn0_p33.png", "bn2_p19.png", "bn4_p86.png"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--docpipe", default="docpipe")
    a = ap.parse_args()
    key = os.environ["DOCPIPE_API_KEY"]
    c = httpx.Client(base_url=a.server, headers={"Authorization": f"Bearer {key}"}, timeout=600)
    checks, pages_report = [], []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": str(detail)[:300]})
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""), flush=True)

    check("ready", c.get("/v1/ready").json().get("ready"))
    t0 = time.time()
    jobs = {}
    for name in [PDF] + BN:
        with open(os.path.join(a.inputs, name), "rb") as f:
            r = c.post("/v1/jobs", files={"file": (name, f)})
        check(f"submit {name}", r.status_code == 202, r.text)
        jobs[name] = r.json()["job_id"]
    docs = {}
    for name, jid in jobs.items():
        while True:
            st = c.get(f"/v1/jobs/{jid}").json()
            if st["status"] in ("succeeded", "partial", "failed", "cancelled"):
                break
            time.sleep(1)
        check(f"{name} succeeded", st["status"] == "succeeded", st)
        d = c.get(f"/v1/jobs/{jid}/result").json()
        Document.model_validate(d)
        check(f"{name} validates as docpipe/1", d["schema"] == "docpipe/1")
        docs[name] = d
        for p in d["pages"]:
            text = "\n".join(b["text"] for b in p["blocks"])
            pages_report.append({"file": name, "page": p["page"], "path": p["engine"]["path"], "ladder": p["engine"]["ladder"],
                                 "attempts": p["engine"]["attempts"], "quality": p["quality"], "kind": p["kind"],
                                 "text_layer": p["text_layer"], "blocks": len(p["blocks"]),
                                 "types": sorted({b["type"] for b in p["blocks"]}),
                                 "languages": sorted({b["language"] for b in p["blocks"]}),
                                 "timings_ms": p["timings_ms"], "chars": len(text), "head": text[:160]})
    wall = time.time() - t0

    pdf = docs[PDF]
    p2, p8 = pdf["pages"]
    t2 = " ".join(b["text"] for b in p2["blocks"])
    check("pdf p2 took the text-layer path", p2["engine"]["path"] == "text_layer", p2["text_layer"])
    check("pdf p2 text", "Recurrent neural networks" in t2 and "Introduction" in t2, t2[:200])
    tables = [b for b in p8["blocks"] if b["type"] == "table"]
    check("pdf p8 OCR'd with tables", p8["engine"]["path"] == "chandra" and len(tables) >= 1,
          f"path={p8['engine']['path']} tables={len(tables)} reasons={p8['text_layer']['reasons']}")
    check("pdf p8 table content", any("BLEU" in (b["text"] + (b["html"] or "")) for b in tables))
    check("pdf p8 table html", all((b["html"] or "").startswith("<table") for b in tables))
    for name in BN:
        p = docs[name]["pages"][0]
        # Bengali share of the letters outside formula blocks (LaTeX in formulas is Latin by design)
        txt = "".join(b["text"] for b in p["blocks"] if b["type"] != "formula")
        bn = sum(1 for ch in txt if "\u0980" <= ch <= "\u09ff" and ch.isalpha())
        lat = sum(1 for ch in txt if ch.isascii() and ch.isalpha())
        share = bn / max(1, bn + lat)
        check(f"{name} is Bengali text", share >= 0.8 and len(txt) >= 300, f"Bengali letter share {share:.2f}, {len(txt)} chars")
        check(f"{name} quality exact", p["quality"] == "exact", p["quality"])
    md = c.get(f"/v1/jobs/{jobs[PDF]}/result", params={"format": "md"})
    check("markdown export", md.status_code == 200 and "|" in md.text and "<!-- page break -->" in md.text)
    with open(os.path.join(a.inputs, PDF), "rb") as f:
        r = c.post("/v1/jobs", files={"file": ("again.pdf", f)})
    check("idempotent resubmit", r.status_code == 200 and r.json()["job_id"] == jobs[PDF], r.status_code)
    pg = c.get(f"/v1/jobs/{jobs[PDF]}/pages/2").json()
    check("per-page GET", pg["page"] == 2 and pg["blocks"] == p8["blocks"])
    ts = time.time()
    with open(os.path.join(a.inputs, PDF), "rb") as f:
        r = c.post("/v1/parse", files={"file": (PDF, f)}, data={"text_layer": "ignore", "wait": "120"})
    sync_s = time.time() - ts
    ok = r.status_code == 200 and r.json()["status"] == "succeeded"
    check("sync /v1/parse (OCR both pages)", ok, r.text[:200])
    if ok:
        q = r.json()["pages"][0]
        check("text_layer=ignore OCRs page 2", q["engine"]["path"] == "chandra")
        t2o = " ".join(b["text"] for b in q["blocks"] if b["type"] not in ("page_header", "page_footer"))
        check("OCR p2 text", "Recurrent neural networks" in t2o, t2o[:200])
        from rapidfuzz.distance import Levenshtein
        sq = lambda s: "".join(s.split())
        sim = Levenshtein.normalized_similarity(sq(t2), sq(t2o))
        checks.append({"check": "p2 OCR vs text layer 1-NED (informational)", "ok": True, "detail": f"{sim:.4f}"})

    env = dict(os.environ)
    out_r = os.path.join(os.path.dirname(a.out), "cli_remote")
    pr = subprocess.run([a.docpipe, "parse", "--server", a.server, os.path.join(a.inputs, BN[0]), "-o", out_r],
                        capture_output=True, text=True, env=env, timeout=900)
    stem = os.path.splitext(BN[0])[0]
    check("CLI remote", pr.returncode == 0 and os.path.exists(os.path.join(out_r, stem + ".json"))
          and os.path.exists(os.path.join(out_r, stem + ".md")), pr.stderr[-300:])
    out_l = os.path.join(os.path.dirname(a.out), "cli_local")
    pl = subprocess.run([a.docpipe, "parse", "--vllm-url", a.vllm_url, os.path.join(a.inputs, BN[1]), "-o", out_l],
                        capture_output=True, text=True, env=env, timeout=900)
    stem = os.path.splitext(BN[1])[0]
    ok = pl.returncode == 0 and os.path.exists(os.path.join(out_l, stem + ".json"))
    check("CLI local", ok, pl.stderr[-300:])
    if ok:
        loc = json.load(open(os.path.join(out_l, stem + ".json"), encoding="utf-8"))
        api = docs[BN[1]]
        same = [b["text"] for b in loc["pages"][0]["blocks"]] == [b["text"] for b in api["pages"][0]["blocks"]]
        checks.append({"check": "CLI local text == API text (informational)", "ok": True, "detail": str(same)})

    rep = {"wall_s_5_pages": round(wall, 1), "sync_parse_s_2_pages": round(sync_s, 1), "checks": checks,
           "pages": pages_report, "passed": all(x["ok"] for x in checks)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(f"SMOKE {'PASSED' if rep['passed'] else 'FAILED'}: {sum(x['ok'] for x in checks)}/{len(checks)} checks, "
          f"5 pages in {wall:.1f} s")
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
