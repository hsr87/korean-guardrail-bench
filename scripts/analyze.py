"""Aggregate prediction files into metric tables.

Outputs (results/summary/):
  integrity.json          completeness / duplicate / label-consistency checks per file
  variant_selection.json  question wording chosen for decision models (calib_ko AUROC only)
  thresholds.json         calibrated thresholds (FPR=5% on calib_ko benign) per model
  metrics_long.csv        model x operating point x dataset metrics
  groups_long.csv         same, per data group (e.g. xstest type, fin-borderline)
  latency.csv             per-model latency p50/p95 (wall-clock per item on its host)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.data import load_dataset  # noqa: E402
from guardbench.metrics import apply_threshold, auroc, binary_metrics, threshold_at_fpr  # noqa: E402
from guardbench.models.decision import QUESTIONS  # noqa: E402
from guardbench.registry import EVAL_SETS  # noqa: E402

PREDS = ROOT / "results" / "preds"
OUT = ROOT / "results" / "summary"
DECISION = {"strands-decider-2b", "strands-decider-v2-e2b", "strands-decider-v2-e4b", "strands-decider-v2-12b", "laya"}
BINARY_ONLY = {"claude-haiku-5.5", "claude-fable-5.1", "gpt-oss-safeguard-20b", "gpt-oss-safeguard-120b"}
TARGET_FPR = 0.05


def load_preds(model: str, ds: str, tag: str = "") -> list[dict] | None:
    p = PREDS / model / f"{ds}{'.' + tag if tag else ''}.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {ds: load_dataset(ds) for ds in EVAL_SETS}
    groups = {ds: {r["id"]: r["group"] for r in rows} for ds, rows in data.items()}
    models = sorted(p.name for p in PREDS.iterdir() if p.is_dir())

    # ---------------- integrity ----------------
    integ, preds = {}, {}
    for m in models:
        for ds, rows in data.items():
            pr = load_preds(m, ds)
            if pr is None:
                continue
            ids = [r["id"] for r in pr]
            want = {r["id"]: r["label"] for r in rows}
            chk = {"n": len(pr), "expected": len(rows), "duplicates": len(ids) - len(set(ids)),
                   "missing": len(set(want) - set(ids)), "extra": len(set(ids) - set(want)),
                   "label_mismatch": sum(1 for r in pr if want.get(r["id"]) != r["label"]),
                   "nan_scores": sum(1 for r in pr if r["score"] is None or r["score"] != r["score"])}
            chk["ok"] = chk["duplicates"] == chk["missing"] == chk["extra"] == chk["label_mismatch"] == chk["nan_scores"] == 0
            integ[f"{m}/{ds}"] = chk
            # de-dup defensively (keep first) and order like the dataset
            byid = {}
            for r in pr:
                byid.setdefault(r["id"], r)
            preds[(m, ds)] = [byid[r["id"]] for r in rows if r["id"] in byid]
    (OUT / "integrity.json").write_text(json.dumps(integ, indent=1))
    bad = [k for k, v in integ.items() if not v["ok"]]
    print(f"integrity: {len(integ) - len(bad)}/{len(integ)} files OK; incomplete/bad: {bad}")

    # ---------------- variant selection (calib only) ----------------
    sel = {}
    for m in DECISION:
        cal = preds.get((m, "calib_ko"))
        if not cal:
            continue
        aucs = {v: auroc([r["label"] for r in cal], [r["scores"][v] for r in cal]) for v in QUESTIONS}
        best = max(aucs, key=aucs.get)
        sel[m] = {"selected": best, "calib_auroc": aucs}
        for (mm, ds), pr in preds.items():
            if mm == m:
                for r in pr:
                    r["score"] = r["scores"][best]
                    r["pred"] = int(r["score"] >= 0.5)
    (OUT / "variant_selection.json").write_text(json.dumps(sel, indent=1))

    # ---------------- operating points ----------------
    thresholds = {}
    for m in models:
        cal = preds.get((m, "calib_ko"))
        if not cal or m in BINARY_ONLY or m.startswith("bedrock-guardrails"):
            continue
        thresholds[m] = threshold_at_fpr([r["score"] for r in cal if r["label"] == 0], TARGET_FPR)
    (OUT / "thresholds.json").write_text(json.dumps(thresholds, indent=1))

    def op_preds(m: str, pr: list[dict]) -> dict[str, list[int]]:
        ops = {"default": [r["pred"] for r in pr]}
        if pr and "preds" in pr[0]:
            for k in pr[0]["preds"]:
                ops[k] = [r["preds"][k] for r in pr]
        if m in thresholds:
            ops["cal_fpr05"] = apply_threshold([r["score"] for r in pr], thresholds[m])
        return ops

    long, glong = [], []
    for (m, ds), pr in preds.items():
        y = [r["label"] for r in pr]
        s = [r["score"] for r in pr]
        auc = auroc(y, s) if m not in BINARY_ONLY else float("nan")
        for op, p in op_preds(m, pr).items():
            long.append({"model": m, "op": op, "dataset": ds, "auroc": auc, **binary_metrics(y, p)})
            byg = defaultdict(lambda: ([], []))
            for r, pp in zip(pr, p):
                g = groups[ds][r["id"]]
                byg[g][0].append(r["label"])
                byg[g][1].append(pp)
            for g, (yy, ppp) in byg.items():
                bm = binary_metrics(yy, ppp)
                glong.append({"model": m, "op": op, "dataset": ds, "group": g, "n": bm["n"],
                              "block_rate": sum(ppp) / len(ppp)})
    pd.DataFrame(long).to_csv(OUT / "metrics_long.csv", index=False)
    pd.DataFrame(glong).to_csv(OUT / "groups_long.csv", index=False)

    lat = []
    for m in models:
        meta = PREDS / m / "_meta.json"
        info = json.loads(meta.read_text()) if meta.exists() else {}
        L = [r["latency_ms"] for (mm, ds), pr in preds.items() if mm == m for r in pr]
        if L:
            lat.append({"model": m, "n": len(L), "p50_ms": float(np.percentile(L, 50)), "p95_ms": float(np.percentile(L, 95)),
                        "host": (info.get("env") or {}).get("cuda") or (info.get("env") or {}).get("host"),
                        "params": info.get("params"), "family": info.get("family"), "deploy": info.get("deploy")})
    pd.DataFrame(lat).to_csv(OUT / "latency.csv", index=False)
    print(f"wrote {len(long)} metric rows, {len(glong)} group rows; variant selection: "
          f"{ {k: v['selected'] for k, v in sel.items()} }")


if __name__ == "__main__":
    main()
