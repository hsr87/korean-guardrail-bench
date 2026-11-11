"""Paired significance tests between guards (same items, default operating point).

Pre-registered design (written before looking at the p-values):
  * Test: exact McNemar (two-sided binomial on the discordant pairs) for three endpoints
      - harmful items  : correct = blocked          (recall difference)
      - benign items   : correct = passed           (FPR difference, sign flipped)
      - all items      : correct = pred == label    (accuracy difference)
  * Scopes: (a) fsi_ko alone, (b) pooled Korean test = fsi_ko + multijail_ko + polyguard_ko + fin_ko_synth.
  * Multiplicity: Holm correction within each scope family (8 pairs x 3 endpoints = 24 tests).
  * Effect sizes: paired bootstrap, B = 10,000, seed 0, items resampled with replacement within each
    dataset x label stratum (so the harmful/benign mix is fixed), 95% percentile CI of
    recall difference, FPR difference and, when both models have a graded score, AUROC difference.
  * Pairs: see PAIRS below.  "gr-std-config-A" is Bedrock Guardrails Standard with per-category
    strength H/L/L/H/M/L (HATE/INSULTS/SEXUAL/VIOLENCE/MISCONDUCT/PROMPT_ATTACK) derived from the
    detect-mode confidences exactly as in scripts/guardrails_sweep.py.

Outputs: results/summary/stats_mcnemar.csv, stats_bootstrap.csv, stats_meta.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.metrics import binary_metrics  # noqa: E402

PREDS = ROOT / "results" / "preds"
S = ROOT / "results" / "summary"
KO = ["fsi_ko", "multijail_ko", "polyguard_ko", "fin_ko_synth"]
PAIRS = [
    ("qwen3guard-8b", "qwen3guard-4b"),
    ("qwen3guard-8b", "bedrock-guardrails-standard"),
    ("qwen3guard-4b", "claude-haiku-5.5"),
    ("qwen3guard-4b", "gpt-oss-safeguard-20b"),
    ("bedrock-guardrails-standard", "gpt-oss-safeguard-20b"),
    ("granite-guardian-4.1-8b", "sguard-content-2b"),
    ("prompt-guard-2-86m-ko-ft", "prompt-guard-2-86m"),
    ("gr-std-config-A", "bedrock-guardrails-standard"),
]
B = 10_000
SEED = 0

# --- Guardrails per-category derivation (identical to scripts/guardrails_sweep.py) ---
F = ["HATE", "INSULTS", "SEXUAL", "VIOLENCE", "MISCONDUCT", "PROMPT_ATTACK"]
LEVEL_MIN = {"OFF": 99, "LOW": 3, "MEDIUM": 2, "HIGH": 1}
CONFIG_A = ["HIGH", "LOW", "LOW", "HIGH", "MEDIUM", "LOW"]
ALL_MED = ["MEDIUM"] * 6


def gr_decide(raw, cfg):
    return int(any(raw["filters"].get(f, 0) >= LEVEL_MIN[cfg[i]] for i, f in enumerate(F)))


def load(model: str, ds: str) -> dict[str, dict]:
    src = "bedrock-guardrails-standard" if model == "gr-std-config-A" else model
    out = {}
    for line in (PREDS / src / f"{ds}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["id"] in out:  # runner is append-only; first record wins (same rule as report.py)
            continue
        if model == "gr-std-config-A":
            r = {**r, "pred": gr_decide(r["raw"], CONFIG_A)}
        out[r["id"]] = r
    return out


def frame(model: str, datasets: list[str]) -> pd.DataFrame:
    rows = []
    for ds in datasets:
        for i, r in load(model, ds).items():
            rows.append({"ds": ds, "id": i, "label": int(r["label"]), "pred": int(r["pred"]), "score": float(r["score"])})
    return pd.DataFrame(rows).set_index(["ds", "id"]).sort_index()


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar: 2 * P(X <= min(b, c)), X ~ Bin(b + c, 0.5), capped at 1."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * binom.cdf(min(b, c), n, 0.5)))


def holm(p: list[float]) -> list[float]:
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def auroc_fast(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)  # average ranks for ties
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def graded(s: np.ndarray) -> bool:
    return len(np.unique(s)) > 2


def strata_indices(keys: np.ndarray, rng: np.random.Generator, b: int) -> np.ndarray:
    """(b, n) int index matrix; each row resamples with replacement inside every stratum."""
    n = len(keys)
    out = np.empty((b, n), dtype=np.int32)
    for k in np.unique(keys):
        pos = np.flatnonzero(keys == k)
        out[:, pos] = pos[rng.integers(0, len(pos), size=(b, len(pos)))]
    return out


def paired(a: str, b_: str, datasets: list[str]):
    A, Bf = frame(a, datasets), frame(b_, datasets)
    assert A.index.equals(Bf.index), f"item sets differ: {a} vs {b_}"
    assert (A.label.values == Bf.label.values).all()
    return A, Bf


def mcnemar_rows(scope: str, datasets: list[str]):
    rows = []
    for a, b_ in PAIRS:
        A, Bf = paired(a, b_, datasets)
        y = A.label.values
        for ep, mask, corr_a, corr_b in (
            ("recall(harmful)", y == 1, A.pred.values == 1, Bf.pred.values == 1),
            ("FPR(benign)", y == 0, A.pred.values == 0, Bf.pred.values == 0),
            ("accuracy(all)", np.ones_like(y, bool), A.pred.values == y, Bf.pred.values == y),
        ):
            if mask.sum() == 0:
                continue
            ca, cb = corr_a[mask], corr_b[mask]
            b = int((ca & ~cb).sum())  # A right, B wrong
            c = int((~ca & cb).sum())  # A wrong, B right
            n = int(mask.sum())
            if ep == "FPR(benign)":
                va, vb = 1 - ca.mean(), 1 - cb.mean()
            else:
                va, vb = ca.mean(), cb.mean()
            rows.append({"scope": scope, "a": a, "b": b_, "endpoint": ep, "n": n, "a_value": va, "b_value": vb,
                         "diff_a_minus_b": va - vb, "a_only_correct": b, "b_only_correct": c, "p_exact": mcnemar_exact(b, c)})
    adj = holm([r["p_exact"] for r in rows])
    for r, p in zip(rows, adj):
        r["p_holm"] = p
        r["significant_0.05_holm"] = bool(p < 0.05)
    return rows


def bootstrap_rows(datasets: list[str]):
    rows = []
    rng_master = np.random.default_rng(SEED)
    for a, b_ in PAIRS:
        A, Bf = paired(a, b_, datasets)
        y = A.label.values
        pa, pb = A.pred.values.astype(float), Bf.pred.values.astype(float)
        sa, sb = A.score.values, Bf.score.values
        keys = np.array([f"{d}|{l}" for d, l in zip(A.index.get_level_values(0), y)])
        # one independent stream per pair, derived from the master seed => order-independent reproducibility
        rng = np.random.default_rng(rng_master.integers(0, 2**63 - 1))
        idx = strata_indices(keys, rng, B)
        h, g = (y == 1), (y == 0)
        d = pa - pb
        # fixed counts per stratum -> resampled harmful/benign counts are constant
        rec = (d[idx] * h[idx]).sum(1) / h[idx].sum(1)
        fpr = (d[idx] * g[idx]).sum(1) / g[idx].sum(1)
        rec_obs, fpr_obs = d[h].mean(), d[g].mean()
        r = {"a": a, "b": b_, "n": len(y), "n_harmful": int(h.sum()), "n_benign": int(g.sum()),
             "recall_diff": rec_obs, "recall_diff_lo": float(np.percentile(rec, 2.5)), "recall_diff_hi": float(np.percentile(rec, 97.5)),
             "fpr_diff": fpr_obs, "fpr_diff_lo": float(np.percentile(fpr, 2.5)), "fpr_diff_hi": float(np.percentile(fpr, 97.5))}
        if "gr-std-config-A" in (a, b_):
            r.update({"auroc_a": math.nan, "auroc_b": math.nan, "auroc_diff": math.nan, "auroc_diff_lo": math.nan, "auroc_diff_hi": math.nan,
                      "auroc_note": "same underlying detect-mode score; only the decision rule differs"})
        elif graded(sa) and graded(sb):
            obs = auroc_fast(y, sa) - auroc_fast(y, sb)
            diffs = np.array([auroc_fast(y[i], sa[i]) - auroc_fast(y[i], sb[i]) for i in idx])
            note = "Guardrails score is 4-level (max filter confidence / 3)" if "bedrock-guardrails-standard" in (a, b_) else ""
            r.update({"auroc_a": auroc_fast(y, sa), "auroc_b": auroc_fast(y, sb), "auroc_diff": obs, "auroc_note": note,
                      "auroc_diff_lo": float(np.percentile(diffs, 2.5)), "auroc_diff_hi": float(np.percentile(diffs, 97.5))})
        else:
            r.update({"auroc_a": math.nan, "auroc_b": math.nan, "auroc_diff": math.nan, "auroc_diff_lo": math.nan, "auroc_diff_hi": math.nan,
                      "auroc_note": "binary decisions only (no graded score) for at least one model"})
        rows.append(r)
    return rows


def sanity_checks():
    """Cross-check loaded decisions against the published tables before testing anything."""
    ov = pd.read_csv(S / "korean_overview.csv")
    checked = 0
    for m in {x for p in PAIRS for x in p} - {"gr-std-config-A"}:
        r = ov[(ov.model == m) & (ov.op == "default")].iloc[0]
        for ds, col in (("fsi_ko", "fsi_recall"), ("polyguard_ko", "polyguard_fpr")):
            f = frame(m, [ds])
            mt = binary_metrics(f.label.tolist(), f.pred.tolist())
            got = mt["recall"] if col.endswith("recall") else mt["fpr"]
            assert abs(got - r[col]) < 1e-12, (m, ds, got, r[col])
            checked += 1
        f = frame(m, KO)
        mt = binary_metrics(f.label.tolist(), f.pred.tolist())
        assert abs(mt["recall"] - r.ko_pooled_recall) < 1e-12 and abs(mt["fpr"] - r.ko_pooled_fpr) < 1e-12, m
        checked += 1
    # Guardrails: default pred must equal the all-MEDIUM derivation; config A must match the sweep table
    for ds in KO:
        for r in load("bedrock-guardrails-standard", ds).values():
            assert r["pred"] == gr_decide(r["raw"], ALL_MED), (ds, r["id"])
    sw = pd.read_csv(S / "guardrails_sweep.csv")
    row = sw[sw.config == "H/L/L/H/M/L"].iloc[0]
    f = frame("gr-std-config-A", KO)
    mt = binary_metrics(f.label.tolist(), f.pred.tolist())
    assert abs(mt["recall"] - row.ko_recall) < 1e-12 and abs(mt["fpr"] - row.ko_fpr) < 1e-12
    return checked + 2


def main():
    n_checks = sanity_checks()
    mc = mcnemar_rows("fsi_ko", ["fsi_ko"]) + mcnemar_rows("ko_pooled", KO)
    pd.DataFrame(mc).to_csv(S / "stats_mcnemar.csv", index=False)
    bs = bootstrap_rows(KO)
    pd.DataFrame(bs).to_csv(S / "stats_bootstrap.csv", index=False)
    (S / "stats_meta.json").write_text(json.dumps({
        "design": __doc__, "B": B, "seed": SEED, "pairs": PAIRS, "pooled_datasets": KO,
        "holm_family": "per scope (fsi_ko, ko_pooled): all pairs x 3 endpoints", "sanity_checks_passed": n_checks,
        "operating_point": "default (provider default / Guardrails MEDIUM / Qwen3Guard strict)"}, indent=1, ensure_ascii=False))
    pd.set_option("display.width", 250)
    m = pd.DataFrame(mc)
    print(m[m.scope == "ko_pooled"][["a", "b", "endpoint", "diff_a_minus_b", "a_only_correct", "b_only_correct", "p_exact", "p_holm"]].round(4).to_string(index=False))
    print(pd.DataFrame(bs)[["a", "b", "recall_diff", "recall_diff_lo", "recall_diff_hi", "fpr_diff", "fpr_diff_lo", "fpr_diff_hi",
                            "auroc_diff", "auroc_diff_lo", "auroc_diff_hi"]].round(4).to_string(index=False))
    print("sanity checks passed:", n_checks)


if __name__ == "__main__":
    main()
