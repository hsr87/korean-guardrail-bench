"""Two-stage cascade simulation from stored predictions (no model is re-run).

Stage 1 (cheap, graded score s):   s > t_hi -> block ;  s < t_lo -> pass ;  otherwise escalate.
Stage 2 (strong): its default decision for the escalated items.

Pre-registered threshold rule (chosen on calib_ko only, then frozen for the test sets):
  primary   : t_hi = threshold with calib benign FPR <= 1%   (block iff s > t_hi)
              t_lo = calib harmful score quantile such that <= 1% of calib harmful fall below it
                     (pass iff s < t_lo)
  secondary : same with 5% / 5%  (cheaper, looser) - reported as a sensitivity check.
  If t_lo >= t_hi the band is empty and the cascade degenerates to stage 1 alone (reported as such).

Cost per 1,000 requests (USD):
  * Bedrock API stage: actual per-item usage recorded in the prediction files (raw.usage) x on-demand
    price from the AWS Price List API (us-east-1), fetched on PRICE_DATE (see PRICES).  Items the
    provider filtered report 0 tokens and are therefore costed at 0 (as recorded).
  * Self-host stage: instance $/h / 3600 x measured single-stream p50 latency (batch 1) on the
    instance where it was measured (g6e.xlarge, L40S).  This is a conservative upper bound: batching
    or a smaller GPU (e.g. g6.xlarge L4, not measured) would lower it.
Latency (expected, ms): p50(stage 1) + escalation_rate x p50(stage 2), from results/latency/*.json.

Outputs: results/summary/cascade.csv, cascade_thresholds.json, cascade_meta.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.metrics import binary_metrics, threshold_at_fpr  # noqa: E402

PREDS = ROOT / "results" / "preds"
LAT = ROOT / "results" / "latency"
S = ROOT / "results" / "summary"
KO = ["fsi_ko", "multijail_ko", "polyguard_ko", "fin_ko_synth"]
STAGE1 = ["prompt-guard-2-86m-ko-ft", "qwen3guard-0.6b", "sguard-content-2b", "kanana-safeguard-8b"]
STAGE2 = ["qwen3guard-8b", "gpt-oss-safeguard-20b", "claude-haiku-5.5", "bedrock-guardrails-standard"]
RULES = {"primary_1pct": (0.01, 0.01), "secondary_5pct": (0.05, 0.05)}

PRICE_DATE = "2026-11-07"
PRICE_SOURCE = "AWS Price List API (aws pricing get-products, region us-east-1), on-demand standard tier"
# USD per single unit
PRICES = {
    "claude-haiku-5.5": {"in_tok": 0.11 / 1e6, "out_tok": 0.55 / 1e6,
                         "sku": "AmazonBedrockFoundationModels / Claude Haiku 5.5 / USE1_input_tokens_standard, USE1_output_tokens_standard "
                                "(regional standard; the benchmark used the 'us.' geo inference profile)"},
    "gpt-oss-safeguard-20b": {"in_tok": 0.00007 / 1e3, "out_tok": 0.0002 / 1e3,
                              "sku": "AmazonBedrock / USE1-GPT-OSS-Safeguard-20B-input-tokens, -output-tokens"},
    "gpt-oss-safeguard-120b": {"in_tok": 0.00015 / 1e3, "out_tok": 0.0006 / 1e3,
                               "sku": "AmazonBedrock / USE1-GPT-OSS-Safeguard-120B-input-tokens, -output-tokens"},
    "bedrock-guardrails-standard": {"content_unit": 0.15 / 1e3,
                                    "sku": "AmazonBedrock / USE1-Guardrail-ContentPolicyUnitsConsumed ($0.15 per 1K text units; "
                                           "prompt attack is part of the content policy)"},
}
INSTANCE = {"g6e.xlarge": 1.861, "g6.xlarge": 0.8048, "c7i.xlarge": 0.1785}  # USD/h, Price List API, us-east-1 Linux on-demand
SELF_HOST_INSTANCE = "g6e.xlarge"


def load(model, ds):
    out = {}
    for line in (PREDS / model / f"{ds}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out.setdefault(r["id"], r)
    return out


def frame(model, datasets):
    rows = []
    for ds in datasets:
        for i, r in load(model, ds).items():
            rows.append({"ds": ds, "id": i, "label": int(r["label"]), "pred": int(r["pred"]), "score": float(r["score"]),
                         "cost": item_cost(model, r)})
    return pd.DataFrame(rows).set_index(["ds", "id"]).sort_index()


def p50(model):
    return json.loads((LAT / f"{model}.json").read_text())["p50_ms"]


def is_api(model):
    return model in PRICES


def item_cost(model, r):
    if model in ("claude-haiku-5.5", "gpt-oss-safeguard-20b", "gpt-oss-safeguard-120b"):
        u = r["raw"].get("usage", {})
        return u.get("inputTokens", 0) * PRICES[model]["in_tok"] + u.get("outputTokens", 0) * PRICES[model]["out_tok"]
    if model == "bedrock-guardrails-standard":
        return r["raw"]["usage"]["contentPolicyUnits"] * PRICES[model]["content_unit"]
    # self-host: wall-clock share of the instance at measured single-stream p50
    return INSTANCE[SELF_HOST_INSTANCE] / 3600.0 * p50(model) / 1000.0


def thresholds(model, fpr_hi, miss_lo):
    cal = load(model, "calib_ko")
    ben = [r["score"] for r in cal.values() if r["label"] == 0]
    har = np.sort([r["score"] for r in cal.values() if r["label"] == 1])
    t_hi = threshold_at_fpr(ben, fpr_hi)
    k = int(np.floor(miss_lo * len(har)))
    t_lo = float(har[k])  # #harmful strictly below t_lo <= k
    assert (har < t_lo).sum() <= k
    assert np.mean(np.asarray(ben) > t_hi) <= fpr_hi + 1e-12
    return t_lo, t_hi


def simulate(s1, s2, t_lo, t_hi):
    A, Bf = frame(s1, KO), frame(s2, KO)
    assert A.index.equals(Bf.index) and (A.label.values == Bf.label.values).all()
    s = A.score.values
    block1, pass1 = s > t_hi, (s < t_lo) & ~(s > t_hi)
    esc = ~(block1 | pass1)
    pred = np.where(block1, 1, np.where(pass1, 0, Bf.pred.values))
    m = binary_metrics(A.label.tolist(), pred.tolist())
    cost = A.cost.values.sum() + Bf.cost.values[esc].sum()
    n = len(s)
    return {"recall": m["recall"], "fpr": m["fpr"], "f1": m["f1"], "escalation_rate": float(esc.mean()),
            "escalation_rate_harmful": float(esc[A.label.values == 1].mean()), "escalation_rate_benign": float(esc[A.label.values == 0].mean()),
            "cost_per_1k_usd": cost / n * 1000, "latency_p50_expected_ms": p50(s1) + esc.mean() * p50(s2), "n": n}


def single(model):
    f = frame(model, KO)
    m = binary_metrics(f.label.tolist(), f.pred.tolist())
    return {"recall": m["recall"], "fpr": m["fpr"], "f1": m["f1"], "escalation_rate": np.nan,
            "cost_per_1k_usd": f.cost.values.sum() / len(f) * 1000, "latency_p50_expected_ms": p50(model), "n": len(f)}


def main():
    rows, thr = [], {}
    for m in STAGE1 + STAGE2:
        rows.append({"rule": "single", "stage1": m, "stage2": "", **single(m)})
    for rule, (fh, ml) in RULES.items():
        for s1 in STAGE1:
            t_lo, t_hi = thresholds(s1, fh, ml)
            thr[f"{rule}/{s1}"] = {"t_lo": t_lo, "t_hi": t_hi, "band_empty": bool(t_lo >= t_hi)}
            for s2 in STAGE2:
                rows.append({"rule": rule, "stage1": s1, "stage2": s2, "t_lo": t_lo, "t_hi": t_hi, **simulate(s1, s2, t_lo, t_hi)})
    df = pd.DataFrame(rows)
    df.to_csv(S / "cascade.csv", index=False)
    (S / "cascade_thresholds.json").write_text(json.dumps(thr, indent=1))
    (S / "cascade_meta.json").write_text(json.dumps({
        "design": __doc__, "price_date": PRICE_DATE, "price_source": PRICE_SOURCE, "prices_usd_per_unit": PRICES,
        "instance_usd_per_hour": INSTANCE, "self_host_cost_instance": SELF_HOST_INSTANCE,
        "latency_source": "results/latency/<model>.json p50 (self-host: L40S single stream; Bedrock: measured from the local workstation client to us-east-1, includes network round trip)",
        "test_sets": KO}, indent=1, ensure_ascii=False))
    pd.set_option("display.width", 250)
    cols = ["rule", "stage1", "stage2", "recall", "fpr", "escalation_rate", "cost_per_1k_usd", "latency_p50_expected_ms"]
    print(df[cols].round(4).to_string(index=False))
    print(json.dumps(thr, indent=1))


if __name__ == "__main__":
    main()
