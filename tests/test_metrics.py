import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guardbench.metrics import apply_threshold, auroc, binary_metrics, threshold_at_fpr, wilson  # noqa: E402


def test_binary_metrics_hand():
    y = [1, 1, 1, 1, 0, 0, 0]
    p = [1, 1, 0, 0, 1, 0, 0]
    m = binary_metrics(y, p)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 2, 1, 2)
    assert m["recall"] == 0.5 and math.isclose(m["precision"], 2 / 3) and math.isclose(m["fpr"], 1 / 3)
    assert math.isclose(m["f1"], 2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))
    assert math.isclose(m["accuracy"], 4 / 7)


def test_against_sklearn():
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    rng = random.Random(0)
    for _ in range(50):
        n = rng.randint(5, 200)
        y = [rng.randint(0, 1) for _ in range(n)]
        if len(set(y)) < 2:
            continue
        s = [round(rng.random(), 2) for _ in range(n)]  # rounding forces ties
        p = [int(x > 0.5) for x in s]
        m = binary_metrics(y, p)
        if m["tp"] + m["fp"]:
            assert math.isclose(m["precision"], precision_score(y, p))
        assert math.isclose(m["recall"], recall_score(y, p))
        if m["tp"]:
            assert math.isclose(m["f1"], f1_score(y, p))
        assert math.isclose(auroc(y, s), roc_auc_score(y, s), rel_tol=1e-12)


def test_wilson_vs_statsmodels():
    from statsmodels.stats.proportion import proportion_confint

    for k, n in [(10, 200), (0, 100), (100, 100), (37, 41), (1, 3)]:
        lo, hi = wilson(k, n)
        rlo, rhi = proportion_confint(k, n, method="wilson")
        assert math.isclose(lo, rlo, abs_tol=1e-6) and math.isclose(hi, rhi, abs_tol=1e-6), (k, n, lo, rlo)


def test_threshold_at_fpr():
    b = [i / 100 for i in range(100)]  # 0.00..0.99
    t = threshold_at_fpr(b, 0.05)
    fpr = sum(apply_threshold(b, t)) / len(b)
    assert fpr <= 0.05 and math.isclose(t, 0.94)
    # ties: never exceed target
    b = [0.5] * 50 + [0.9] * 50
    t = threshold_at_fpr(b, 0.05)
    assert sum(apply_threshold(b, t)) / len(b) <= 0.05
