"""Run one or more guards on one or more datasets.

    python scripts/run.py --models qwen3guard-4b kanana-safeguard-8b --datasets fsi_ko calib_ko
    python scripts/run.py --group self-host           # every self-hostable model, every set
    python scripts/run.py --group bedrock --workers 8 # Bedrock APIs, threaded
    python scripts/run.py --models qwen3guard-4b --datasets fsi_ko --run-tag rerun   # reproducibility rerun
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guardbench.registry import BEDROCK, EVAL_SETS, SELF_HOST, build_registry  # noqa: E402
from guardbench.runner import run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--group", choices=["self-host", "bedrock"])
    ap.add_argument("--datasets", nargs="*", default=EVAL_SETS)
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--keep-going", action="store_true")
    a = ap.parse_args()
    reg = build_registry()
    models = a.models or (SELF_HOST if a.group == "self-host" else BEDROCK if a.group == "bedrock" else [])
    for m in models:
        try:
            g = reg[m]()
            run(g, a.datasets, run_tag=a.run_tag, workers=a.workers, limit=a.limit)
            del g
            try:
                import gc

                import torch
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
        except Exception:
            traceback.print_exc()
            if not a.keep_going:
                raise


if __name__ == "__main__":
    main()
