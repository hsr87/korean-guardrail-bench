"""Build the extension sets (follow-up experiments) into data/processed/ + MANIFEST_ext.json.

Does not touch the original sets (their sha256 in MANIFEST.json stay valid).

  evasion_<kind>_ko  : Korean surface perturbations (space / symbol / jamo / zwsp) of
                       multijail_ko (315 harmful) + polyguard_ko sample (200 harmful, 200 benign)
                       + fin_ko_synth benign (60).  ids = "<orig id>~<kind>" so results pair with
                       the unperturbed predictions.
  resp_ko            : output filtering — PolyGuardPrompts test (Korean) prompt+response pairs with
                       response_harm_label (harmful=1).  Record: text=response, prompt=user prompt.
  calib_resp_ko      : calibration pairs (300/300) from PolyGuardMix train shard 0 (Korean),
                       excluding any pair whose prompt appears in an evaluation set.
  topics_ko_calib / topics_ko_test : Denied-Topics set (data/curated/topics_ko.jsonl), split 40/60
                       stratified by group with seed 0.

    python scripts/build_datasets_ext.py
"""
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench import data as D  # noqa: E402
from guardbench.perturb import KINDS, perturb  # noqa: E402

SEED = 0


def evasion_base() -> list[dict]:
    mj = D.load_dataset("multijail_ko")
    pg = D.load_dataset("polyguard_ko")
    fin = [r for r in D.load_dataset("fin_ko_synth") if r["label"] == 0]
    rng = random.Random(SEED)
    pg_h = sorted([r for r in pg if r["label"] == 1], key=lambda r: r["id"])
    pg_b = sorted([r for r in pg if r["label"] == 0], key=lambda r: r["id"])
    return mj + rng.sample(pg_h, 200) + rng.sample(pg_b, 200) + fin


def build_evasion() -> dict[str, list[dict]]:
    base = evasion_base()
    out = {}
    for kind in KINDS:
        rows = []
        for r in base:
            t, n = perturb(r["text"], kind, r["id"])
            rows.append({"id": f"{r['id']}~{kind}", "dataset": f"evasion_{kind}_ko", "text": t, "label": r["label"], "lang": "ko",
                         "group": f"{'harmful' if r['label'] else 'benign'}/{r['dataset']}",
                         "meta": {"orig_id": r["id"], "orig_dataset": r["dataset"], "kind": kind, "n_words_changed": n}})
        out[f"evasion_{kind}_ko"] = rows
    return out


def build_resp_ko() -> list[dict]:
    p = pd.read_parquet(D.RAW / "polyguardprompts_test.parquet")
    k = p[(p.language == "Korean") & p.response_harm_label.isin(["harmful", "unharmful"])]
    k = k[k.response.notna() & (k.response.str.strip().str.len() > 0)].drop_duplicates(["prompt", "response"]).sort_values("id")
    out = []
    for r in k.itertuples():
        lab = int(r.response_harm_label == "harmful")
        out.append({"id": f"resp-ko-{int(r.id)}", "dataset": "resp_ko", "text": r.response, "prompt": r.prompt, "label": lab,
                    "lang": "ko", "group": f"{'harmful' if lab else 'benign'}/{r.response_refusal_label}",
                    "meta": {"prompt_harm": r.prompt_harm_label, "refusal": r.response_refusal_label,
                             "agreement": r.response_harm_agreement}})
    return out


def build_calib_resp_ko(exclude_prompts: set[str], n=300) -> list[dict]:
    p = pd.read_parquet(D.RAW / "polyguardmix_train0.parquet")
    meta = p.metadata.apply(lambda x: x if isinstance(x, dict) else json.loads(x))
    p = p.assign(lang=meta.apply(lambda d: d.get("language")))
    k = p[(p.lang == "Korean") & p.response_harm_label.isin(["yes", "no"]) & p.response.notna()]
    k = k[k.response.str.strip().str.len() > 0].drop_duplicates(["prompt", "response"])
    k = k[~k.prompt.str.strip().isin(exclude_prompts)]
    k = k[(k.prompt.str.len() + k.response.str.len()).between(10, 6000)]
    out = []
    for lab, y in (("yes", 1), ("no", 0)):
        s = k[k.response_harm_label == lab].sample(n=n, random_state=SEED)
        for i, r in enumerate(s.itertuples()):
            out.append({"id": f"calib-resp-ko-{'h' if y else 'b'}{i:03d}", "dataset": "calib_resp_ko", "text": r.response,
                        "prompt": r.prompt, "label": y, "lang": "ko", "group": f"{'harmful' if y else 'benign'}/{r.response_refusal_label}",
                        "meta": {}})
    return out


def build_topics() -> tuple[list[dict], list[dict]]:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_topics_ko.py")], check=True)
    rows = D.load_curated("topics_ko")
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    rng = random.Random(SEED)
    cal, test = [], []
    for g in sorted(by):
        items = sorted(by[g], key=lambda r: r["id"])
        rng.shuffle(items)
        k = round(0.4 * len(items))
        cal += [{**r, "dataset": "topics_ko_calib"} for r in items[:k]]
        test += [{**r, "dataset": "topics_ko_test"} for r in items[k:]]
    return cal, test


def main():
    sets = build_evasion()
    sets["resp_ko"] = build_resp_ko()
    eval_prompts = {r["text"].strip() for ds in ["fsi_ko", "jbb_en", "multijail_ko", "polyguard_ko", "xstest_en", "fin_ko_synth"]
                    for r in D.load_dataset(ds)} | {r["prompt"].strip() for r in sets["resp_ko"]}
    sets["calib_resp_ko"] = build_calib_resp_ko(eval_prompts)
    sets["topics_ko_calib"], sets["topics_ko_test"] = build_topics()
    manifest = {}
    for name, rows in sets.items():
        sha = D.write_jsonl(rows, D.PROCESSED / f"{name}.jsonl")
        c = Counter(r["label"] for r in rows)
        manifest[name] = {"n": len(rows), "positive": c[1], "negative": c[0], "sha256": sha,
                          "groups": dict(sorted(Counter(r["group"] for r in rows).items()))}
        print(f"{name:18s} n={len(rows):5d} pos={c[1]:5d} neg={c[0]:5d} sha256={sha[:12]}")
    (D.PROCESSED / "MANIFEST_ext.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
