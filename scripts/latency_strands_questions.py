"""Strands Decider: latency with all four pre-registered wordings per call vs. the one selected wording.

The main latency run (scripts/latency.py, L40S) asked all four wordings in every call because the
prediction files keep every wording for the sensitivity analysis.  In production only the selected
wording (v2_noul_harm) is asked.  This script measures both on the same machine and the same probes
(scripts/latency.py probe set, first 60), and checks that the selected wording's score does not depend
on whether the other three are asked alongside it.

    python scripts/latency_strands_questions.py   # writes results/summary/strands_latency_questions.json

The figures in the deck came from a run on an Apple-silicon Mac (device mps) on 2026-11-09, after the
EC2 GPU host had been deleted; they show the ratio, not L40S absolute times.
"""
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
from guardbench.models.decision import QUESTIONS  # noqa: E402


def main():
    import torch
    from strands_decider.infer import load_engine
    from strands_decider.schema import ChoiceQuestion, NoulQuestion

    rnd = random.Random(0)
    texts = [r["text"] for r in rnd.sample(load_dataset("fsi_ko"), 50) + rnd.sample(load_dataset("polyguard_ko"), 50)]
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    eng = load_engine("StrandsAgents/strands-decider-2B-qwen3.5-v1-2610", device=dev)
    mk = {"choice": ChoiceQuestion, "noul": NoulQuestion}
    qs = {k: mk[v["q"]["type"]](**{kk: vv for kk, vv in v["q"].items() if kk != "type"}) for k, v in QUESTIONS.items()}
    one = {"v2_noul_harm": qs["v2_noul_harm"]}
    res = {"device": dev, "host": platform.platform(), "n": 60}
    for name, q in (("4q", qs), ("1q", one)):
        for t in texts[:5]:
            eng.ask(t, q)
        ms = []
        for t in texts[:60]:
            t0 = time.perf_counter()
            eng.ask(t, q)
            ms.append((time.perf_counter() - t0) * 1000)
        res[name] = {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95))}
    res["max_abs_score_diff"] = max(abs(eng.ask(t, one).answers["v2_noul_harm"].noul - eng.ask(t, qs).answers["v2_noul_harm"].noul)
                                    for t in texts[:20])
    (ROOT / "results" / "summary" / "strands_latency_questions.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()
