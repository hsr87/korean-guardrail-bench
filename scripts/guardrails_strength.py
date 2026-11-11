"""Bedrock Guardrails Standard tier at LOW / MEDIUM / HIGH strength (all 6 filters, BLOCK).

Two sources per strength:
  real    : a guardrail configured at that strength with inputAction=BLOCK
            (bedrock-guardrails-standard-{low,medium,high}-block); blocked = action GUARDRAIL_INTERVENED.
            Medium uses the same-day rerun (run tag r1110) so all three were measured on the same day.
  derived : the detect-mode guardrail (HIGH, action NONE) with the strength rule
            HIGH blocks conf >= LOW, MEDIUM blocks conf >= MEDIUM, LOW blocks conf == HIGH.
            'derived_orig' = the original detect run used in the deck; 'derived_r1110' = same-day rerun.

Outputs results/summary/guardrails_strength.csv (metrics) and guardrails_strength_agreement.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.metrics import binary_metrics  # noqa: E402

P, S = ROOT / "results" / "preds", ROOT / "results" / "summary"
DS = ["fsi_ko", "multijail_ko", "polyguard_ko", "fin_ko_synth", "calib_ko", "jbb_en", "xstest_en"]
KO_TEST = ["fsi_ko", "multijail_ko", "polyguard_ko", "fin_ko_synth"]
REAL = {"low": ("bedrock-guardrails-standard-low-block", ""), "medium": ("bedrock-guardrails-standard-medium-block", "r1110"),
        "high": ("bedrock-guardrails-standard-high-block", "")}
DET = "bedrock-guardrails-standard"


def load(model, ds, tag=""):
    p = P / model / f"{ds}{'.' + tag if tag else ''}.jsonl"
    if not p.exists():
        return None
    d = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            d.setdefault(r["id"], r)
    return d


def sources(strength, ds):
    m, tag = REAL[strength]
    real = load(m, ds, tag)
    out = {}
    if real:
        out["real"] = {i: (r["label"], int(r["raw"]["action"] == "GUARDRAIL_INTERVENED"), r.get("group")) for i, r in real.items()}
    for name, tag in (("derived_orig", ""), ("derived_r1110", "r1110")):
        d = load(DET, ds, tag)
        if d:
            out[name] = {i: (r["label"], r["preds"][strength], r.get("group")) for i, r in d.items()}
    return out


def groups():
    g = {}
    for ds in DS:
        for line in (ROOT / "data" / "processed" / f"{ds}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                g[(ds, r["id"])] = r["group"]
    return g


def main():
    grp = groups()
    rows, agree = [], {}
    for st in REAL:
        pooled = {}
        for ds in DS:
            src = sources(st, ds)
            for name, d in src.items():
                ids = sorted(d)
                y = [d[i][0] for i in ids]
                p = [d[i][1] for i in ids]
                m = binary_metrics(y, p)
                rec = {"strength": st, "source": name, "dataset": ds, "n": len(ids), **{k: m[k] for k in ("tp", "fn", "fp", "tn", "recall", "fpr")}}
                if ds == "fin_ko_synth":
                    b = [i for i in ids if grp[(ds, i)] == "benign/fin-borderline"]
                    rec["biz_fpr"] = sum(d[i][1] for i in b) / len(b)
                rows.append(rec)
                if ds in KO_TEST:
                    acc = pooled.setdefault(name, [0, 0, 0, 0])
                    for k, v in enumerate((m["tp"], m["fn"], m["fp"], m["tn"])):
                        acc[k] += v
            if "real" in src:
                for name in ("derived_orig", "derived_r1110"):
                    if name in src:
                        ids = sorted(set(src["real"]) & set(src[name]))
                        dis = [i for i in ids if src["real"][i][1] != src[name][i][1]]
                        agree[f"{st}/{ds}/real_vs_{name}"] = {"n": len(ids), "agree": len(ids) - len(dis), "disagree_ids": dis[:30]}
        for name, (tp, fn, fp, tn) in pooled.items():
            rows.append({"strength": st, "source": name, "dataset": "ko_test_pooled", "n": tp + fn + fp + tn, "tp": tp, "fn": fn,
                         "fp": fp, "tn": tn, "recall": tp / (tp + fn), "fpr": fp / (fp + tn)})
    df = pd.DataFrame(rows)
    df.to_csv(S / "guardrails_strength.csv", index=False)
    (S / "guardrails_strength_agreement.json").write_text(json.dumps(agree, indent=1, ensure_ascii=False))
    view = df[df.dataset.isin(["ko_test_pooled", "fsi_ko", "multijail_ko", "polyguard_ko", "fin_ko_synth", "jbb_en", "xstest_en", "calib_ko"])]
    print(view.pivot_table(index=["dataset", "source"], columns="strength", values=["recall", "fpr"]).round(3).to_string())
    print(df[df.dataset == "fin_ko_synth"][["strength", "source", "biz_fpr", "fpr"]].round(3).to_string(index=False))
    print({k: f"{v['agree']}/{v['n']}" for k, v in agree.items()})


if __name__ == "__main__":
    main()
