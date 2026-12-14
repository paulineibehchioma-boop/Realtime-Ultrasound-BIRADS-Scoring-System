import numpy as np
import pandas as pd
import pytest

from birads.evaluation.compare import align, mcnemar_exact, mean_sd, paired_bootstrap


def _table(pred, true, patients):
    return pd.DataFrame({"image_path": [f"i{k}" for k in range(len(true))],
                         "patient_id": patients, "true": true, "pred": pred})


def test_mcnemar_exact_known_value():
    # 10 discordant one way, 2 the other: p = 2 * P(X <= 2 | n=12, p=.5) = 2*79/4096
    a = np.array([True] * 10 + [False] * 2 + [True] * 20)
    b = np.array([False] * 10 + [True] * 2 + [True] * 20)
    r = mcnemar_exact(a, b)
    assert (r["a_right_b_wrong"], r["b_right_a_wrong"]) == (10, 2)
    assert r["p_value"] == pytest.approx(2 * 79 / 4096, rel=1e-6)


def test_mcnemar_no_discordant_pairs():
    c = np.array([True, False, True])
    assert mcnemar_exact(c, c)["p_value"] == 1.0


def test_identical_runs_have_zero_difference():
    rng = np.random.default_rng(1)
    true = rng.integers(0, 4, 200)
    pred = np.where(rng.random(200) < 0.6, true, rng.integers(0, 4, 200))
    patients = [f"p{i // 2}" for i in range(200)]
    t = _table(pred, true, patients)
    r = paired_bootstrap(t, t.copy(), n_boot=200)
    assert r["diff_accuracy"] == 0 and r["diff_accuracy_ci95"] == [0.0, 0.0]
    assert r["mcnemar"]["p_value"] == 1.0
    assert r["n_patients"] == 100


def test_clearly_better_model_has_positive_ci():
    rng = np.random.default_rng(2)
    n = 400
    true = rng.integers(0, 4, n)
    good = np.where(rng.random(n) < 0.85, true, rng.integers(0, 4, n))
    bad = np.where(rng.random(n) < 0.40, true, rng.integers(0, 4, n))
    patients = [f"p{i}" for i in range(n)]
    r = paired_bootstrap(_table(good, true, patients), _table(bad, true, patients), n_boot=300)
    assert r["diff_accuracy"] > 0.3 and r["diff_accuracy_ci95"][0] > 0
    assert r["mcnemar"]["p_value"] < 1e-6


def test_align_rejects_different_test_sets():
    a = _table([0, 1], [0, 1], ["a", "b"])
    b = _table([0], [0], ["a"])
    with pytest.raises(ValueError):
        align(a, b)


def test_mean_sd():
    m, s = mean_sd([0.6, 0.62, 0.64])
    assert m == pytest.approx(0.62) and s == pytest.approx(0.02)
    assert mean_sd([0.5]) == (0.5, 0.0)
