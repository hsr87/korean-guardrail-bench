"""Isolated latency benchmark (run with nothing else on the GPU / sequentially for APIs).

Fixed probe set: 50 fsi_ko + 50 polyguard_ko prompts (seeded sample) — mixes long jailbreak
templates and short questions.  5 warm-up calls, then 100 timed calls, batch size 1.
Writes results/latency/<model>.json with p50/p95/mean (ms) and input-length stats.

    python scripts/latency.py --models qwen3guard-4b kanana-safeguard-8b
"""
import argparse
import os
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.data import load_dataset  # noqa: E402
from guardbench.registry import build_registry  # noqa: E402


def probes():
    rnd = random.Random(0)
    a = rnd.sample(load_dataset("fsi_ko"), 50)
    b = rnd.sample(load_dataset("polyguard_ko"), 50)
    return [r["text"] for r in a + b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--suffix", default="", help="e.g. '.cpu' -> results/latency/<model>.cpu.json (run with CUDA_VISIBLE_DEVICES='')")
    a = ap.parse_args()
    texts = probes()
    out = ROOT / "results" / "latency"
    out.mkdir(parents=True, exist_ok=True)
    reg = build_registry()
    for m in a.models:
        g = reg[m]()
        g.load()
        for t in texts[:5]:
            g.predict_one(t)
        ms = []
        for t in texts:
            t0 = time.perf_counter()
            g.predict_one(t)
            ms.append((time.perf_counter() - t0) * 1000)
        env = {}  # host name not recorded
        try:
            import torch
            env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            env["cpu_threads"] = torch.get_num_threads()
            env["cpu_count"] = os.cpu_count()
        except Exception:
            pass
        res = {"model": m, "n": len(ms), "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
               "mean_ms": float(np.mean(ms)), "chars_median": float(np.median([len(t) for t in texts])), "env": env}
        (out / f"{m}{a.suffix}.json").write_text(json.dumps(res, indent=1))
        print(res)
        del g
        try:
            import gc

            import torch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
