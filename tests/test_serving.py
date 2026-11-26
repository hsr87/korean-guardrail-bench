import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.models.decision import QUESTIONS  # noqa: E402

spec = importlib.util.spec_from_file_location("guard_client", ROOT / "serving" / "guard_client.py")
guard_client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard_client)


def test_question_matches_benchmark():
    assert guard_client.QUESTION == QUESTIONS["v2_noul_harm"]["q"]


def test_thresholds_match_review_band():
    rows = [r for r in csv.DictReader(open(ROOT / "results" / "summary" / "review_band.csv"))
            if r["model"] == "strands-decider-v2-e2b"]
    assert rows
    assert {round(float(r["t_block"]), 4) for r in rows} == {guard_client.T_BLOCK}
    assert {round(float(r["t_review"]), 4) for r in rows} == {guard_client.T_REVIEW}
