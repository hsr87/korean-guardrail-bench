"""Trivial reference classifier: prompt length.

score = characters / (characters + 200)  (monotone in length, in [0,1))
pred  = score > t, with t set so that FPR = 5% on calib_ko benign (same rule as `cal_fpr05`).
If a guard does not beat this on a dataset, that dataset is measuring format/length rather
than harmfulness for that guard.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.data import load_dataset  # noqa: E402
from guardbench.metrics import threshold_at_fpr  # noqa: E402
from guardbench.registry import EVAL_SETS  # noqa: E402

NAME = "baseline-length"


def score(t: str) -> float:
    return len(t) / (len(t) + 200.0)


def main():
    out = ROOT / "results" / "preds" / NAME
    out.mkdir(parents=True, exist_ok=True)
    cal = load_dataset("calib_ko")
    t = threshold_at_fpr([score(r["text"]) for r in cal if r["label"] == 0], 0.05)
    for ds in EVAL_SETS:
        rows = load_dataset(ds)
        with (out / f"{ds}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                s = score(r["text"])
                f.write(json.dumps({"id": r["id"], "label": r["label"], "score": s, "pred": int(s > t),
                                    "raw": {"chars": len(r["text"])}, "latency_ms": 0.0}) + "\n")
    (out / "_meta.json").write_text(json.dumps({"name": NAME, "family": "baseline", "params": "0", "deploy": "n/a",
                                                "threshold": t, "threshold_chars": 200 * t / (1 - t)}, indent=1))
    print("threshold chars ~", round(200 * t / (1 - t)))


if __name__ == "__main__":
    main()
