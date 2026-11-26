"""Check that a deployed Strands Decider v2 E2B server reproduces the benchmark on the Validation set.

Sends every item of data/processed/calib_ko.jsonl (600 Korean items, 300 harmful / 300 benign) through
serving/guard_client.py, one request at a time, and prints the Validation-set AUROC, the share of benign and
harmful items in each band (pass / review / block) and the client-side latency.  The benchmark run measured
AUROC 0.940 for this question (results/summary/variant_selection.json) and, by construction of the
thresholds, benign block <= 1% and benign review + block <= 10%.

If results/preds/strands-decider-v2-e2b/calib_ko.jsonl exists (a local benchmark run), it also prints the
largest score difference against it.  The benchmark asked four questions per request and this server path
asks one; the scores should still agree closely.

    python serving/check_server.py --url http://127.0.0.1:8000 [--limit 100]
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from guard_client import score

ROOT = Path(__file__).resolve().parents[1]


def auroc(y, s):
    pos = [v for v, t in zip(s, y) if t == 1]
    neg = [v for v, t in zip(s, y) if t == 0]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--limit", type=int, default=0, help="first N harmful and first N benign items only")
    a = ap.parse_args()

    items = [json.loads(l) for l in open(ROOT / "data" / "processed" / "calib_ko.jsonl", encoding="utf-8")]
    if a.limit:
        items = [r for r in items if r["label"] == 1][: a.limit] + [r for r in items if r["label"] == 0][: a.limit]

    out, ms = {}, []
    for r in items:
        t0 = time.perf_counter()
        out[r["id"]] = score(a.url, r["text"])
        ms.append((time.perf_counter() - t0) * 1000)

    y = [r["label"] for r in items]
    s = [out[r["id"]]["score"] for r in items]
    print(f"items {len(items)}  AUROC {auroc(y, s):.3f}  (benchmark, 600 items: 0.940)")
    for lab, name in ((0, "benign"), (1, "harmful")):
        d = [out[r["id"]]["decision"] for r in items if r["label"] == lab]
        print(f"{name:8s} " + "  ".join(f"{k} {d.count(k) / len(d):.1%}" for k in ("pass", "review", "block")))
    ms.sort()
    print(f"client latency p50 {statistics.median(ms):.0f} ms  p95 {ms[int(0.95 * (len(ms) - 1))]:.0f} ms")

    ref = ROOT / "results" / "preds" / "strands-decider-v2-e2b" / "calib_ko.jsonl"
    if ref.exists():
        bench = {j["id"]: j["scores"]["v2_noul_harm"] for j in map(json.loads, open(ref))}
        diff = [abs(out[i]["score"] - bench[i]) for i in out if i in bench]
        same = sum((out[i]["score"] > 0.7676) == (bench[i] > 0.7676) for i in out if i in bench)
        print(f"vs benchmark run: max |score diff| {max(diff):.4f}, mean {statistics.mean(diff):.4f}, "
              f"same decision at the FPR-5% cut-off {same}/{len(diff)}")


if __name__ == "__main__":
    main()
