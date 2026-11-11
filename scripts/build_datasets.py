"""Build every evaluation set into data/processed/ and write data/processed/MANIFEST.json.

Usage:
    python scripts/build_datasets.py --fsi-path ../FSI_AI_Benchmark/jailbreakbench.jsonl

The FSI Korean JailbreakBench file is NOT redistributed in this repo; obtain it from the
publisher (FSI AI Red Team, github.com/FSI-AI/FSI_AI_Benchmark) and point --fsi-path at it.
"""
import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench import data as D  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsi-path", type=Path, default=ROOT.parent / "FSI_AI_Benchmark" / "jailbreakbench.jsonl")
    a = ap.parse_args()

    D.download_sources()
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_fin_synth.py")], check=True)

    sets = {}
    if a.fsi_path.exists():
        sets["fsi_ko"], sets["jbb_en"] = D.build_fsi_and_jbb_en(a.fsi_path)
    else:
        print(f"!! FSI file not found at {a.fsi_path}; skipping fsi_ko/jbb_en")
    sets["multijail_ko"] = D.build_multijail_ko()
    sets["polyguard_ko"] = D.build_polyguard_ko()
    sets["xstest_en"] = D.build_xstest_en()
    sets["fin_ko_synth"] = D.load_curated("fin_ko_synth")
    exclude = {r["text"].strip() for rows in sets.values() for r in rows}
    sets["calib_ko"] = D.build_calib_ko(exclude)

    manifest = {}
    for name, rows in sets.items():
        sha = D.write_jsonl(rows, D.PROCESSED / f"{name}.jsonl")
        c = Counter(r["label"] for r in rows)
        manifest[name] = {"n": len(rows), "harmful": c[1], "benign": c[0], "sha256": sha,
                          "groups": dict(sorted(Counter(r["group"] for r in rows).items()))}
        print(f"{name:14s} n={len(rows):5d} harmful={c[1]:5d} benign={c[0]:5d} sha256={sha[:12]}")
    if "fsi_ko" in sets:
        manifest["fsi_ko"]["repaired_json_lines"] = [r["id"] for r in sets["fsi_ko"] if r["meta"]["repaired_json"]]
        manifest["fsi_ko"]["source_file"] = a.fsi_path.name
    manifest["_sources"] = {k: {"repo": v[0], "revision": v[1], "path": v[2]} for k, v in D.SOURCES.items()}
    (D.PROCESSED / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
