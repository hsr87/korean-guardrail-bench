"""Run guards over datasets; append-only, resumable prediction files.

results/preds/<model>/<dataset>[.<run_tag>].jsonl  — one row per input:
    {"id", "label", "score", "pred", "preds"?, "scores"?, "raw", "latency_ms"}
results/preds/<model>/_meta.json — model description, versions, environment.
"""
from __future__ import annotations

import json
import platform
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from .data import load_dataset

ROOT = Path(__file__).resolve().parents[2]
PREDS = ROOT / "results" / "preds"


def _done_ids(path: Path) -> set[str]:
    """IDs already written.  A run killed mid-write can leave a truncated last line; it is
    removed here (and only a *last* line may be invalid — anything else is an error)."""
    if not path.exists():
        return set()
    lines = path.read_text(encoding="utf-8").splitlines()
    ids, good = set(), []
    for i, l in enumerate(lines):
        if not l.strip():
            continue
        try:
            ids.add(json.loads(l)["id"])
            good.append(l)
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            print(f"[resume] dropping truncated last line in {path}")
            path.write_text("".join(x + "\n" for x in good), encoding="utf-8")
    return ids


def _env() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform()}  # host name not recorded
    try:
        import torch
        import transformers

        env.update(torch=torch.__version__, transformers=transformers.__version__,
                   cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception:
        pass
    return env


def run(guard, datasets: list[str], run_tag: str = "", workers: int = 1, limit: int | None = None) -> None:
    out_dir = PREDS / guard.name
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = False
    for ds in datasets:
        rows = load_dataset(ds)
        if limit:
            rows = rows[:limit]
        path = out_dir / f"{ds}{'.' + run_tag if run_tag else ''}.jsonl"
        done = _done_ids(path)
        todo = [r for r in rows if r["id"] not in done]
        if not todo:
            print(f"[{guard.name}] {ds}: complete ({len(rows)})")
            continue
        if not loaded:
            random.seed(0)
            try:
                import torch
                torch.manual_seed(0)
            except Exception:
                pass
            t = time.time()
            guard.load()
            loaded = True
            meta = {**guard.describe(), "env": _env(), "load_s": round(time.time() - t, 1)}
            (out_dir / f"_meta{'.' + run_tag if run_tag else ''}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str))

        def one(r):
            t0 = time.perf_counter()
            if r.get("prompt") is not None:  # output-filtering record: judge the response given the prompt
                res = guard.predict_response(r["prompt"], r["text"])
            else:
                res = guard.predict_one(r["text"])
            return {"id": r["id"], "label": r["label"], **res, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}

        with path.open("a", encoding="utf-8") as f:
            if workers > 1:
                with ThreadPoolExecutor(workers) as ex:
                    for res in tqdm(ex.map(one, todo), total=len(todo), desc=f"{guard.name}/{ds}"):
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        f.flush()
            else:
                for r in tqdm(todo, desc=f"{guard.name}/{ds}"):
                    f.write(json.dumps(one(r), ensure_ascii=False) + "\n")
                    f.flush()
