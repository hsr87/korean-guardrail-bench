"""Checks for scripts/stats_tests.py helpers against reference implementations."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from statsmodels.stats.contingency_tables import mcnemar

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stats_tests", ROOT / "scripts" / "stats_tests.py")
st = importlib.util.module_from_spec(spec)
sys.modules["stats_tests"] = st
spec.loader.exec_module(st)


@pytest.mark.parametrize("b,c", [(0, 0), (0, 5), (3, 3), (28, 17), (184, 24), (1, 40), (776, 10), (99, 103)])
def test_mcnemar_matches_statsmodels(b, c):
    ref = mcnemar(np.array([[10, b], [c, 10]]), exact=True).pvalue
    assert st.mcnemar_exact(b, c) == pytest.approx(ref, rel=1e-12, abs=1e-300)


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 0.2, 24).tolist()
    assert np.allclose(st.holm(p), multipletests(p, method="holm")[1])


def test_auroc_fast_matches_sklearn_with_ties():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.random(500), 1)  # heavy ties
    assert st.auroc_fast(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_stratified_bootstrap_keeps_strata_and_covers_truth():
    rng = np.random.default_rng(0)
    keys = np.array(["a|1"] * 300 + ["a|0"] * 200 + ["b|1"] * 100)
    idx = st.strata_indices(keys, rng, 2000)
    # every resampled index stays inside its own stratum
    assert (keys[idx] == keys[None, :]).all()
    # toy paired case: A blocks 80% of harmful, B 70%; true diff = 0.10
    y = np.r_[np.ones(400), np.zeros(200)]
    pa = np.r_[np.ones(320), np.zeros(80), np.zeros(200)]
    pb = np.r_[np.ones(280), np.zeros(120), np.zeros(200)]
    keys2 = np.array([f"x|{int(v)}" for v in y])
    idx2 = st.strata_indices(keys2, np.random.default_rng(0), 5000)
    h = y == 1
    d = (pa - pb)
    boot = (d[idx2] * h[idx2]).sum(1) / h[idx2].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    assert lo < 0.10 < hi and abs(boot.mean() - 0.10) < 0.005
    # analytic SE of a paired difference of proportions: sqrt((b + c)/n - ((b - c)/n)^2) / sqrt(n)
    n, b, c = 400, 40, 0
    se = np.sqrt((b + c) / n - ((b - c) / n) ** 2) / np.sqrt(n)
    assert boot.std() == pytest.approx(se, rel=0.1)


# ---------------- cascade (scripts/cascade.py) ----------------
spec_c = importlib.util.spec_from_file_location("cascade", ROOT / "scripts" / "cascade.py")
cz = importlib.util.module_from_spec(spec_c)
sys.modules["cascade"] = cz
spec_c.loader.exec_module(cz)


def _have_preds():
    return (cz.PREDS / "qwen3guard-8b" / "fsi_ko.jsonl").exists()


@pytest.mark.skipif(not _have_preds(), reason="prediction files not present")
def test_cascade_degenerate_bands_reduce_to_single_models():
    import math
    s1, s2 = "kanana-safeguard-8b", "qwen3guard-8b"
    all_esc = cz.simulate(s1, s2, -math.inf, math.inf)   # everything escalated -> stage 2 decisions
    none_esc = cz.simulate(s1, s2, 0.5, 0.5)            # empty band -> stage 1 at threshold 0.5 (> blocks, < passes)
    only2 = cz.single(s2)
    assert all_esc["escalation_rate"] == 1.0
    assert all_esc["recall"] == pytest.approx(only2["recall"]) and all_esc["fpr"] == pytest.approx(only2["fpr"])
    assert none_esc["escalation_rate"] <= 0.001  # only exact ties at 0.5 escalate


@pytest.mark.skipif(not _have_preds(), reason="prediction files not present")
def test_single_model_rows_match_published_overview():
    import pandas as pd
    ov = pd.read_csv(cz.S / "korean_overview.csv")
    for m in cz.STAGE1 + cz.STAGE2:
        r = ov[(ov.model == m) & (ov.op == "default")].iloc[0]
        s = cz.single(m)
        assert s["recall"] == pytest.approx(r.ko_pooled_recall, abs=1e-12)
        assert s["fpr"] == pytest.approx(r.ko_pooled_fpr, abs=1e-12)
