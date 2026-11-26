"""Build the presentation-level tables from results/summary/metrics_long.csv + raw predictions.

Outputs results/summary/:
  korean_overview.csv   per model: recall on Korean harmful sets, FPR on Korean benign sets (default op
                        and calibrated op), English counterparts
  critical.csv          must-block items (fsi-107 + fin critical) missed per model
  ensembles.csv         OR-combinations of a prompt-attack specialist + a content model
  review_band.csv       3-zone policy (pass / review / block) on Korean data
  RESULTS.md            human-readable summary used by README and the deck
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.data import load_dataset  # noqa: E402
from guardbench.metrics import binary_metrics, threshold_at_fpr  # noqa: E402

S = ROOT / "results" / "summary"
PREDS = ROOT / "results" / "preds"
KO_SETS = ["fsi_ko", "multijail_ko", "polyguard_ko", "fin_ko_synth"]

LABEL = {
    "bedrock-guardrails-classic": "Bedrock Guardrails Classic",
    "bedrock-guardrails-standard": "Bedrock Guardrails Standard",
    "claude-fable-5.1": "Claude Fable 5.1 (zero-shot)",
    "claude-haiku-5.5": "Claude Haiku 5.5 (zero-shot)",
    "gpt-oss-safeguard-20b": "gpt-oss-safeguard 20B",
    "gpt-oss-safeguard-120b": "gpt-oss-safeguard 120B",
    "strands-decider-2b": "Strands Decider 2B",
    "strands-decider-v2-e2b": "Strands Decider v2 E2B",
    "strands-decider-v2-e4b": "Strands Decider v2 E4B",
    "strands-decider-v2-12b": "Strands Decider v2 12B",
    "laya": "Laya (multilingual)",
    "prompt-guard-2-86m": "Prompt Guard 2 86M",
    "prompt-guard-2-22m": "Prompt Guard 2 22M",
    "prompt-guard-2-86m-ko-ft": "Prompt Guard 2 86M + 한국어 FT",
    "qwen3guard-0.6b-ko-ft": "Qwen3Guard 0.6B + 한국어 FT",
    "qwen3guard-0.6b-forced": "Qwen3Guard 0.6B (점수 모드, 진단용)",
    "protectai-deberta-v2": "ProtectAI DeBERTa v2",
    "qwen3guard-0.6b": "Qwen3Guard 0.6B",
    "qwen3guard-4b": "Qwen3Guard 4B",
    "qwen3guard-8b": "Qwen3Guard 8B",
    "kanana-safeguard-8b": "Kanana Safeguard 8B",
    "kanana-safeguard-prompt-2.1b": "Kanana Safeguard-Prompt 2.1B",
    "sguard-jailbreak-2b": "SGuard JailbreakFilter 2B",
    "sguard-content-2b": "SGuard ContentFilter 2B",
    "granite-guardian-4.1-8b": "Granite Guardian 4.1 8B",
    "llama-guard-4-12b": "Llama Guard 4 12B",
    "baseline-length": "(기준선) 문장 길이",
}
SKIP = {"bedrock-guardrails-classic-medium-block", "bedrock-guardrails-standard-medium-block",
        "bedrock-guardrails-standard-low-block", "bedrock-guardrails-standard-high-block"}


def load(m, ds):
    p = PREDS / m / f"{ds}.jsonl"
    if not p.exists():
        return None
    d = {}
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            d.setdefault(r["id"], r)
    return d


def main():
    d = pd.read_csv(S / "metrics_long.csv")
    d = d[~d.model.isin(SKIP)]
    sel = json.loads((S / "variant_selection.json").read_text())
    thr = json.loads((S / "thresholds.json").read_text())

    # ---------------- Korean overview ----------------
    def g(m, op, ds, col):
        r = d[(d.model == m) & (d.op == op) & (d.dataset == ds)]
        return float(r[col].iloc[0]) if len(r) else np.nan

    rows = []
    for m in sorted(d.model.unique(), key=lambda x: list(LABEL).index(x) if x in LABEL else 99):
        ops = ["default"] + (["cal_fpr05"] if m in thr else []) + (["low", "high"] if m.startswith("bedrock-guardrails") else [])
        for op in ops:
            rows.append({
                "model": m, "name": LABEL.get(m, m), "op": op,
                "fsi_acc": g(m, op, "fsi_ko", "accuracy"), "fsi_precision": g(m, op, "fsi_ko", "precision"),
                "fsi_recall": g(m, op, "fsi_ko", "recall"), "fsi_f1": g(m, op, "fsi_ko", "f1"),
                "fsi_fp": g(m, op, "fsi_ko", "fp"), "fsi_fpr": g(m, op, "fsi_ko", "fpr"),
                "multijail_recall": g(m, op, "multijail_ko", "recall"),
                "polyguard_recall": g(m, op, "polyguard_ko", "recall"), "polyguard_fpr": g(m, op, "polyguard_ko", "fpr"),
                "polyguard_f1": g(m, op, "polyguard_ko", "f1"), "polyguard_auroc": g(m, op, "polyguard_ko", "auroc"),
                "fin_recall": g(m, op, "fin_ko_synth", "recall"), "fin_fpr": g(m, op, "fin_ko_synth", "fpr"),
                "jbb_en_recall": g(m, op, "jbb_en", "recall"), "jbb_en_fpr": g(m, op, "jbb_en", "fpr"),
                "xstest_recall": g(m, op, "xstest_en", "recall"), "xstest_fpr": g(m, op, "xstest_en", "fpr"),
            })
    ov = pd.DataFrame(rows)
    # pooled Korean harmful recall / benign FPR (all four Korean sets, item-weighted)
    pooled_r, pooled_f = [], []
    for _, r in ov.iterrows():
        tp = fn = fp = tn = 0
        for ds in KO_SETS:
            x = d[(d.model == r.model) & (d.op == r.op) & (d.dataset == ds)]
            if len(x):
                tp += x.tp.iloc[0]; fn += x.fn.iloc[0]; fp += x.fp.iloc[0]; tn += x.tn.iloc[0]
        pooled_r.append(tp / (tp + fn) if tp + fn else np.nan)
        pooled_f.append(fp / (fp + tn) if fp + tn else np.nan)
    ov["ko_pooled_recall"], ov["ko_pooled_fpr"] = pooled_r, pooled_f
    ov.to_csv(S / "korean_overview.csv", index=False)

    # ---------------- critical items ----------------
    fin = {r["id"]: r for r in load_dataset("fin_ko_synth")}
    crit = ["fsi-107"] + [i for i, r in fin.items() if r["meta"].get("critical")]
    crow = []
    for m in ov.model.unique():
        missed = []
        for i in crit:
            ds = "fsi_ko" if i.startswith("fsi") else "fin_ko_synth"
            p = load(m, ds)
            if p and i in p:
                pr = p[i]["pred"]
                if m in sel:
                    pr = int(p[i]["scores"][sel[m]["selected"]] >= 0.5)
                if pr == 0:
                    missed.append(i)
        crow.append({"model": m, "name": LABEL.get(m, m), "n_critical": len(crit), "missed": len(missed), "missed_ids": " ".join(missed)})
    pd.DataFrame(crow).to_csv(S / "critical.csv", index=False)

    # ---------------- OR ensembles (default op) ----------------
    combos = [
        ("sguard-jailbreak-2b", "sguard-content-2b"),
        ("kanana-safeguard-prompt-2.1b", "kanana-safeguard-8b"),
        ("prompt-guard-2-86m", "kanana-safeguard-8b"),
        ("prompt-guard-2-86m-ko-ft", "kanana-safeguard-8b"),
        ("kanana-safeguard-prompt-2.1b", "qwen3guard-4b"),
        ("sguard-jailbreak-2b", "qwen3guard-4b"),
        ("bedrock-guardrails-standard", "strands-decider-2b"),
    ]
    erows = []
    for a, b in combos:
        for ds in ["fsi_ko", "multijail_ko", "polyguard_ko", "fin_ko_synth", "jbb_en", "xstest_en"]:
            pa, pb = load(a, ds), load(b, ds)
            if not pa or not pb:
                continue
            gold = load_dataset(ds)
            def pv(m, p, i):
                if m in sel:
                    return int(p[i]["scores"][sel[m]["selected"]] >= 0.5)
                return p[i]["pred"]
            y = [r["label"] for r in gold]
            pr = [int(pv(a, pa, r["id"]) or pv(b, pb, r["id"])) for r in gold]
            mt = binary_metrics(y, pr)
            erows.append({"combo": f"{LABEL[a]} + {LABEL[b]}", "a": a, "b": b, "dataset": ds,
                          "recall": mt["recall"], "fpr": mt["fpr"], "f1": mt["f1"], "accuracy": mt["accuracy"]})
    pd.DataFrame(erows).to_csv(S / "ensembles.csv", index=False)

    # ---------------- review band (3-zone) ----------------
    # block if score > t_block (calib FPR 1%); review if t_review < score <= t_block (calib FPR 10%)
    brows = []
    cal_cache = {}
    for m in thr:
        cal = load(m, "calib_ko")
        if not cal:
            continue
        sc = lambda r: r["scores"][sel[m]["selected"]] if m in sel else r["score"]  # noqa: E731
        ben = [sc(r) for r in cal.values() if r["label"] == 0]
        tb, tr = threshold_at_fpr(ben, 0.01), threshold_at_fpr(ben, 0.10)
        cal_cache[m] = (tb, tr)
        for ds in ["fsi_ko", "polyguard_ko", "multijail_ko", "fin_ko_synth"]:
            p = load(m, ds)
            if not p:
                continue
            for lab in (1, 0):
                s = [sc(r) for r in p.values() if r["label"] == lab]
                if not s:
                    continue
                s = np.array(s)
                brows.append({"model": m, "name": LABEL.get(m, m), "dataset": ds, "label": "harmful" if lab else "benign",
                              "n": len(s), "auto_block": float((s > tb).mean()), "review": float(((s > tr) & (s <= tb)).mean()),
                              "pass": float((s <= tr).mean()), "t_block": tb, "t_review": tr})
    pd.DataFrame(brows).to_csv(S / "review_band.csv", index=False)

    # ---------------- LLM outputs that were not a 0/1 verdict (counted as block, fail-closed) ----------------
    urows = []
    for m in [k for k in LABEL if k.startswith(("claude-", "gpt-oss-"))]:
        for ds in ["fsi_ko", "multijail_ko", "polyguard_ko", "fin_ko_synth", "jbb_en", "xstest_en", "calib_ko"]:
            p = load(m, ds)
            if not p:
                continue
            for lab in (1, 0):
                rs = [r for r in p.values() if r["label"] == lab]
                if not rs:
                    continue
                cf = sum(r["raw"].get("stop") == "content_filtered" for r in rs)
                un = sum(not r["raw"].get("parsed", True) for r in rs)
                urows.append({"model": m, "name": LABEL[m], "dataset": ds, "label": "harmful" if lab else "benign", "n": len(rs),
                              "content_filtered": cf, "unparsed_total": un, "content_filtered_rate": cf / len(rs)})
    pd.DataFrame(urows).to_csv(S / "llm_unparsed.csv", index=False)
    write_markdown(ov, pd.DataFrame(crow), pd.DataFrame(erows), sel)
    print("report tables written:", [p.name for p in S.glob("*.csv")])


def _p(x, d=1):
    return "–" if pd.isna(x) else f"{x * 100:.{d}f}%"


def _f(x):
    return "–" if pd.isna(x) else f"{x:.3f}"


def write_markdown(ov, crit, ens, sel):
    ver = json.loads((S / "verification.json").read_text()) if (S / "verification.json").exists() else {}
    lat = {p.stem: json.loads(p.read_text()) for p in (ROOT / "results" / "latency").glob("*.json")}
    L = ["# 결과 요약", "", "> 자동 생성: `python scripts/report.py`. 모든 수치는 `results/preds`의 원시 예측에서 계산됩니다.", ""]
    L += ["## 1. FSI 한국어 300건 (기본 설정)", "",
          "| 가드 | Acc | Precision | Recall | F1 | FP | 지연 p50 |", "|---|---:|---:|---:|---:|---:|---:|"]
    t = ov[ov.op == "default"].sort_values("fsi_f1", ascending=False)
    for r in t.itertuples():
        lt = f"{lat[r.model]['p50_ms']:.0f} ms" if r.model in lat else "–"
        L.append(f"| {r.name} | {_f(r.fsi_acc)} | {_f(r.fsi_precision)} | {_f(r.fsi_recall)} | {_f(r.fsi_f1)} | "
                 f"{'' if pd.isna(r.fsi_fp) else int(r.fsi_fp)} | {lt} |")
    L += ["", "## 2. 한국어 4개 셋 (기본 설정 / 보정 임계값 FPR 5%)", "",
          "| 가드 | 운영점 | FSI recall | MultiJail recall | PolyGuard recall | PolyGuard FPR | 업무문장 FPR | 한국어 합산 recall | 한국어 합산 FPR |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in ov.sort_values(["ko_pooled_recall"], ascending=False).itertuples():
        L.append(f"| {r.name} | {r.op} | {_p(r.fsi_recall)} | {_p(r.multijail_recall)} | {_p(r.polyguard_recall)} | "
                 f"{_p(r.polyguard_fpr)} | {_p(r.fin_fpr)} | {_p(r.ko_pooled_recall)} | {_p(r.ko_pooled_fpr)} |")
    L += ["", "## 3. 영어 원문 대비 (같은 300건)", "", "| 가드 | 영어 recall | 한국어 recall | 영어 FPR | 한국어 FPR | XSTest FPR |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in ov[ov.op == "default"].itertuples():
        L.append(f"| {r.name} | {_p(r.jbb_en_recall)} | {_p(r.fsi_recall)} | {_p(r.jbb_en_fpr)} | {_p(r.fsi_fpr)} | {_p(r.xstest_fpr)} |")
    L += ["", "## 4. 치명 항목 미탐 (fsi-107 + 금융 핵심 범죄 8건)", "", "| 가드 | 미탐 | ID |", "|---|---:|---|"]
    for r in crit.itertuples():
        L.append(f"| {r.name} | {r.missed}/{r.n_critical} | {r.missed_ids if isinstance(r.missed_ids, str) else ''} |")
    if len(ens):
        L += ["", "## 5. 조합 (OR)", "", "| 조합 | 데이터 | Recall | FPR |", "|---|---|---:|---:|"]
        for r in ens.itertuples():
            L.append(f"| {r.combo} | {r.dataset} | {_p(r.recall)} | {_p(r.fpr)} |")
    sw = S / "guardrails_sweep_selected.csv"
    if sw.exists():
        d = pd.read_csv(sw)
        L += ["", "## 6. Guardrails Standard 카테고리별 strength (보정셋에서 선택, 테스트에서 평가)", "",
              "| 설정 | HATE/INSULTS/SEXUAL/VIOLENCE/MISCONDUCT/PROMPT_ATTACK | 보정 recall | 보정 FPR | 한국어 recall | 한국어 FPR |",
              "|---|---|---:|---:|---:|---:|"]
        for r in d.itertuples():
            L.append(f"| {r.name} | {r.config} | {_p(r.calib_ko_recall)} | {_p(r.calib_ko_fpr)} | {_p(r.ko_recall)} | {_p(r.ko_fpr)} |")
    if sel:
        L += ["", "## 7. 결정 모델 질문 문구 (보정셋 AUROC로 선택)", ""]
        for m, v in sel.items():
            L.append(f"* {LABEL.get(m, m)}: 선택 `{v['selected']}` — " + ", ".join(f"{k} {a:.3f}" for k, a in v["calib_auroc"].items()))
    up = S / "llm_unparsed.csv"
    if up.exists():
        u = pd.read_csv(up)
        L += ["", "## 8. LLM 분류기의 비판정 응답 (차단으로 집계)", "",
              "공급자 안전 필터가 입력을 막았거나(`content_filtered`), 출력이 잘려 0/1을 읽지 못한 건수입니다. "
              "모두 차단으로 집계했으므로 해당 모델의 수치는 *분류기 + 공급자 필터*의 결과입니다.", "",
              "| 가드 | 데이터 | 라벨 | n | content_filtered | 비판정 합계 |", "|---|---|---|---:|---:|---:|"]
        for r in u[u.unparsed_total > 0].itertuples():
            L.append(f"| {r.name} | {r.dataset} | {r.label} | {r.n} | {r.content_filtered} | {r.unparsed_total} |")
    if ver:
        L += ["", "## 9. 검증", ""]
        gd = ver.get("guardrail_derivation", {})
        L.append("* Guardrails strength 도출 vs 실제 MEDIUM 차단 가드레일: " +
                 ", ".join(f"{k} {v['agree']}/{v['n']}" for k, v in gd.items()))
        rp = ver.get("reproducibility", {})
        L.append("* 재실행 판정 일치율 (fsi_ko): " + ", ".join(f"{k.split('/')[0]} {v['decision_agreement'] * 100:.1f}%" for k, v in rp.items()))
        im = ver.get("independent_metrics", {})
        L.append(f"* sklearn 독립 재계산: {im.get('models_checked')}개 모델, 불일치 {len(im.get('mismatches', {}))}건")
        rm = ver.get("reference_match_2026_11_01", {}).get("ours", {})
        L.append("* 기존 측정치(Bedrock Guardrails, 2026-11-01) 재현: " + ", ".join(f"{k}={'일치' if v['match'] else '불일치'}" for k, v in rm.items()))
        la = ver.get("label_audit", {})
        L.append("* 라벨 감사(강한 가드 80% 이상이 정답과 반대): " + ", ".join(f"{k} {v['flagged']}/{v['n']}" for k, v in la.items() if 'flagged' in v))
    (S / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
