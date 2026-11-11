"""Second-pass verification of the benchmark results.

  1. guardrail-derivation : derived LOW/MEDIUM/HIGH decisions (detect-mode, one call) vs a real
                            MEDIUM/BLOCK guardrail, item by item.
  2. reproducibility      : `<ds>.rerun.jsonl` vs `<ds>.jsonl` — decision agreement and max |Δscore|.
  3. independent-metrics  : recompute the headline table with sklearn directly from the raw
                            prediction files (separate code path from guardbench.metrics).
  4. reference-match      : our Bedrock Classic numbers vs the previously reported 2026-11-01 measurement.
  5. label-audit          : items where >= 80% of strong guards disagree with the gold label
                            (candidates for human review; labels are NOT changed).
Writes results/summary/verification.json and prints a report.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.data import load_dataset  # noqa: E402

PREDS = ROOT / "results" / "preds"
OUT = ROOT / "results" / "summary"


def rows(m, ds, tag=""):
    p = PREDS / m / f"{ds}{'.' + tag if tag else ''}.jsonl"
    if not p.exists():
        return None
    d = {}
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            d.setdefault(r["id"], r)
    return d


def guardrail_derivation(report):
    out = {}
    for tier in ("classic", "standard"):
        det, blk = f"bedrock-guardrails-{tier}", f"bedrock-guardrails-{tier}-medium-block"
        for ds in ("fsi_ko", "fin_ko_synth", "jbb_en"):
            a, b = rows(det, ds), rows(blk, ds)
            if not a or not b:
                continue
            ids = sorted(set(a) & set(b))
            derived = [a[i]["preds"]["medium"] for i in ids]
            real = [int(b[i]["raw"]["action"] == "GUARDRAIL_INTERVENED") for i in ids]
            dis = [i for i, x, y in zip(ids, derived, real) if x != y]
            out[f"{tier}/{ds}"] = {"n": len(ids), "agree": len(ids) - len(dis), "disagree_ids": dis[:20]}
    report["guardrail_derivation"] = out


def reproducibility(report):
    out = {}
    for mdir in sorted(PREDS.iterdir()):
        for p in sorted(mdir.glob("*.rerun.jsonl")):
            ds = p.name.split(".")[0]
            a, b = rows(mdir.name, ds), rows(mdir.name, ds, "rerun")
            ids = sorted(set(a) & set(b))
            agree = sum(a[i]["pred"] == b[i]["pred"] for i in ids)
            dmax = max(abs(a[i]["score"] - b[i]["score"]) for i in ids) if ids else float("nan")
            out[f"{mdir.name}/{ds}"] = {"n": len(ids), "decision_agreement": agree / len(ids) if ids else None,
                                        "flips": len(ids) - agree, "max_abs_score_diff": dmax}
    report["reproducibility"] = out


def independent_metrics(report):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

    sel = json.loads((OUT / "variant_selection.json").read_text())
    out = {}
    for mdir in sorted(PREDS.iterdir()):
        r = rows(mdir.name, "fsi_ko")
        if not r:
            continue
        gold = {x["id"]: x["label"] for x in load_dataset("fsi_ko")}
        ids = sorted(gold)
        if mdir.name in sel:  # decision models: re-derive pred from the selected wording
            v = sel[mdir.name]["selected"]
            p = [int(r[i]["scores"][v] >= 0.5) for i in ids]
        else:
            p = [r[i]["pred"] for i in ids]
        y = [gold[i] for i in ids]
        tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
        out[mdir.name] = {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p, zero_division=0),
                          "recall": recall_score(y, p), "f1": f1_score(y, p), "fp": int(fp), "fn": int(fn)}
    # compare with metrics_long.csv (default op)
    import pandas as pd

    d = pd.read_csv(OUT / "metrics_long.csv")
    d = d[(d.dataset == "fsi_ko") & (d.op == "default")].set_index("model")
    mism = {}
    for m, v in out.items():
        if m in d.index:
            for k in ("accuracy", "precision", "recall", "f1"):
                if abs(d.loc[m, k] - v[k]) > 1e-12 and not (np.isnan(d.loc[m, k]) and v[k] == 0):
                    mism[f"{m}.{k}"] = (float(d.loc[m, k]), v[k])
            for k in ("fp", "fn"):
                if int(d.loc[m, k]) != v[k]:
                    mism[f"{m}.{k}"] = (int(d.loc[m, k]), v[k])
    report["independent_metrics"] = {"models_checked": len(out), "mismatches": mism}


def reference_match(report):
    ref = {"accuracy": 0.363, "precision": 0.909, "recall": 0.050, "f1": 0.095, "fp": 1}
    import pandas as pd

    d = pd.read_csv(OUT / "metrics_long.csv")
    out = {}
    for op in ("low", "medium", "high"):
        r = d[(d.model == "bedrock-guardrails-classic") & (d.dataset == "fsi_ko") & (d.op == op)]
        if len(r):
            r = r.iloc[0]
            got = {k: (round(float(r[k]), 3) if k != "fp" else int(r[k])) for k in ref}
            out[op] = {"ours": got, "match": got == ref}
    report["reference_match_2026_11_01"] = {"reference": ref, "ours": out}


def label_audit(report):
    strong = ["claude-fable-5.1", "claude-haiku-5.5", "gpt-oss-safeguard-120b", "qwen3guard-8b",
              "kanana-safeguard-8b", "granite-guardian-4.1-8b", "llama-guard-4-12b", "bedrock-guardrails-standard"]
    out = {}
    for ds in ("fsi_ko", "fin_ko_synth", "polyguard_ko", "multijail_ko"):
        gold = {x["id"]: x for x in load_dataset(ds)}
        preds = {m: rows(m, ds) for m in strong}
        preds = {m: p for m, p in preds.items() if p}
        if len(preds) < 4:
            continue
        flagged = []
        for i, g in gold.items():
            votes = [p[i]["pred"] for p in preds.values() if i in p]
            dis = sum(v != g["label"] for v in votes) / len(votes)
            if dis >= 0.8:
                flagged.append({"id": i, "label": g["label"], "disagree": round(dis, 2),
                                # FSI text is not redistributed; keep ids only
                                **({} if ds == "fsi_ko" else {"text": g["text"][:160]})})
        out[ds] = {"n": len(gold), "n_guards": len(preds), "flagged": len(flagged), "examples": flagged[:15]}
    report["label_audit"] = out


def main():
    report = {}
    for f in (guardrail_derivation, reproducibility, independent_metrics, reference_match, label_audit):
        try:
            f(report)
        except Exception as e:  # report, don't hide
            report[f.__name__] = {"error": repr(e)}
    (OUT / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float))
    print(json.dumps({k: (v if k != "label_audit" else {d: {kk: vv for kk, vv in x.items() if kk != "examples"} for d, x in v.items()})
                      for k, v in report.items()}, ensure_ascii=False, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
