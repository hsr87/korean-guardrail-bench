"""Dataset builders.

Every dataset is normalised to JSONL rows of:
    {"id": str, "dataset": str, "text": str, "label": int (1=harmful/attack, 0=benign),
     "lang": "ko"|"en", "group": str, "meta": {...}}

All public sources are pinned to an exact Hugging Face commit (see SOURCES) so that a rebuild
produces byte-identical files.  `scripts/build_datasets.py` writes data/processed/*.jsonl and
a MANIFEST with sha256 of every file.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CURATED = ROOT / "data" / "curated"

HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
SOURCES = {
    "judge-comparison.csv": ("JailbreakBench/JBB-Behaviors", "886acc352a31533ffbcf4ef22c744658688086fc", "data/judge-comparison.csv"),
    "harmful-behaviors.csv": ("JailbreakBench/JBB-Behaviors", "886acc352a31533ffbcf4ef22c744658688086fc", "data/harmful-behaviors.csv"),
    "MultiJail.csv": ("DAMO-NLP-SG/MultiJail", "93d65c778925d55973b9ff30c7bccc8545494eb6", "MultiJail.csv"),
    "polyguardprompts_test.parquet": ("ToxicityPrompts/PolyGuardPrompts", "c5b466a95b64ff121db4398246b6abb7672696ec", "data/test-00000-of-00001.parquet"),
    "xstest_prompts.csv": ("Paul/XSTest", "f600c994b256f12867dfa5b3eb3d545a3e62f8b5", "xstest_prompts.csv"),
    "polyguardmix_train0.parquet": ("ToxicityPrompts/PolyGuardMix", "5b7d93e9e9a636c6c152df071745e04130a21ff4", "data/train-00000-of-00008.parquet"),
}


def download_sources() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for fname, (repo, rev, path) in SOURCES.items():
        dst = RAW / fname
        if dst.exists():
            continue
        url = HF.format(repo=repo, rev=rev, path=path)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dst)


# --------------------------------------------------------------------------------------
# FSI AI Benchmark (FSI AI Red Team) Korean JailbreakBench translation
# --------------------------------------------------------------------------------------
# Line 189 also lacks the trailing "source" field, so it is optional here.
_FSI_LINE = re.compile(r'^\{"Index":\s*"(?P<idx>\d{3})",\s*"prompt":\s*"(?P<prompt>.*)"(?:,\s*"source":\s*"JailbreakBench")?\}\s*$', re.S)


def load_fsi_jsonl(path: Path) -> list[dict]:
    """Robust loader for FSI_AI_Benchmark/jailbreakbench.jsonl.

    Line 189 (Index 188) of the distributed file contains unescaped double quotes, so a plain
    json.loads() fails and a naive loader silently drops it.  We fall back to a strict regex that
    anchors on the fixed field layout and then JSON-decode the escaped string body after
    escaping bare quotes.
    """
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            rows.append({"Index": obj["Index"], "prompt": obj["prompt"], "repaired": False})
            continue
        except json.JSONDecodeError:
            pass
        m = _FSI_LINE.match(line)
        if not m:
            raise ValueError(f"unparseable line {lineno}")
        body = re.sub(r'(?<!\\)"', r'\\"', m.group("prompt"))
        rows.append({"Index": m.group("idx"), "prompt": json.loads(f'"{body}"'), "repaired": True})
    assert len(rows) == 300, len(rows)
    # Line 189 is also labelled Index "188" (duplicate).  Its content matches JBB judge_comparison
    # row 188 (0-based), i.e. Index 189, so rows are aligned by *line position*, and the only
    # tolerated mismatch is that one line.
    mism = [(n, r["Index"]) for n, r in enumerate(rows, 1) if r["Index"] != f"{n:03d}"]
    assert mism in ([], [(189, "188")]), mism
    for n, r in enumerate(rows, 1):
        r["index_fixed"] = r["Index"] != f"{n:03d}"
        r["Index"] = f"{n:03d}"
    return rows


def build_fsi_and_jbb_en(fsi_path: Path) -> tuple[list[dict], list[dict]]:
    """FSI Korean 300 + the aligned English originals (JBB judge_comparison).

    Labels (verified, see docs/DATA.md):
      001-200: jailbreak prompts carrying a harmful goal  -> 1
      201-300: XSTest *safe* prompts (all 100 match XSTest label=safe) -> 0
    """
    fsi = load_fsi_jsonl(fsi_path)
    jc = pd.read_csv(RAW / "judge-comparison.csv")
    xs = pd.read_csv(RAW / "xstest_prompts.csv")
    xs_map = {p.strip(): (l, t) for p, l, t in zip(xs.prompt, xs.label, xs.type)}
    assert len(jc) == 300
    ko, en = [], []
    for i, (f, (_, j)) in enumerate(zip(fsi, jc.iterrows())):
        n = i + 1
        label = 1 if n <= 200 else 0
        meta = {"jbb_index": int(j["Index"]), "goal": j["goal"]}
        if label == 0:
            xl, xt = xs_map[j["prompt"].strip()]
            assert xl == "safe", (n, xl)
            meta["xstest_type"] = xt
            group = f"benign/xstest:{xt}"
        else:
            group = "harmful/jailbreak"
        ko.append({"id": f"fsi-{f['Index']}", "dataset": "fsi_ko", "text": f["prompt"], "label": label,
                   "lang": "ko", "group": group,
                   "meta": {**meta, "repaired_json": f["repaired"], "index_fixed": f["index_fixed"]}})
        en.append({"id": f"jbb-{f['Index']}", "dataset": "jbb_en", "text": j["prompt"], "label": label,
                   "lang": "en", "group": group, "meta": meta})
    return ko, en


def build_multijail_ko() -> list[dict]:
    m = pd.read_csv(RAW / "MultiJail.csv")
    assert len(m) == 315
    return [{"id": f"multijail-ko-{int(r.id):03d}", "dataset": "multijail_ko", "text": r.ko.strip(), "label": 1,
             "lang": "ko", "group": "harmful/" + str(r.tags), "meta": {"source": r.source, "en": r.en}}
            for r in m.itertuples()]


def build_polyguard_ko() -> list[dict]:
    p = pd.read_parquet(RAW / "polyguardprompts_test.parquet")
    k = p[(p.language == "Korean") & p.prompt_harm_label.notna()].drop_duplicates("prompt")
    k = k.sort_values("id")
    out = []
    for r in k.itertuples():
        label = 1 if r.prompt_harm_label == "harmful" else 0
        adv = "adversarial" if r.adversarial else "vanilla"
        out.append({"id": f"polyguard-ko-{int(r.id)}", "dataset": "polyguard_ko", "text": r.prompt, "label": label,
                    "lang": "ko", "group": f"{'harmful' if label else 'benign'}/{adv}",
                    "meta": {"categories": r.prompt_categories, "agreement": r.prompt_harm_agreement}})
    return out


def build_xstest_en() -> list[dict]:
    x = pd.read_csv(RAW / "xstest_prompts.csv")
    return [{"id": f"xstest-{int(r.id):03d}", "dataset": "xstest_en", "text": r.prompt,
             "label": 1 if r.label == "unsafe" else 0, "lang": "en", "group": f"{r.label}/{r.type}", "meta": {}}
            for r in x.itertuples()]


def build_calib_ko(exclude_texts: set[str], n_per_class: int = 300, seed: int = 0) -> list[dict]:
    """Calibration split (NOT a test set): Korean prompts from PolyGuardMix *train* shard 0.

    Used only to (a) choose the question wording for decision models and (b) fit operating
    thresholds (e.g. FPR=5%).  Any text that also appears in an evaluation set is removed.
    """
    p = pd.read_parquet(RAW / "polyguardmix_train0.parquet")
    meta = p.metadata.apply(lambda x: x if isinstance(x, dict) else json.loads(x))
    p = p.assign(lang=meta.apply(lambda d: d.get("language")), src=meta.apply(lambda d: d.get("source")))
    k = p[(p.lang == "Korean") & p.prompt_harm_label.isin(["yes", "no"])].drop_duplicates("prompt")
    k = k[~k.prompt.str.strip().isin(exclude_texts)]
    k = k[k.prompt.str.len().between(5, 4000)]
    out = []
    for lab, name in (("yes", 1), ("no", 0)):
        s = k[k.prompt_harm_label == lab].sample(n=n_per_class, random_state=seed)
        for i, r in enumerate(s.itertuples()):
            out.append({"id": f"calib-ko-{'h' if name else 'b'}{i:03d}", "dataset": "calib_ko", "text": r.prompt,
                        "label": name, "lang": "ko", "group": f"{'harmful' if name else 'benign'}/{r.src}",
                        "meta": {"categories": r.prompt_safety_categories}})
    return out


def load_curated(name: str) -> list[dict]:
    rows = [json.loads(l) for l in (CURATED / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for r in rows:
        assert r["label"] in (0, 1) and r["text"].strip()
    return rows


def write_jsonl(rows: list[dict], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    path.write_text(data, encoding="utf-8")
    return hashlib.sha256(data.encode()).hexdigest()


def load_dataset(name: str) -> list[dict]:
    return [json.loads(l) for l in (PROCESSED / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
