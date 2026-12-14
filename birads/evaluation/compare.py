"""Compares two sets of predictions (for example mask_only vs full).

With about 300 test images a gap of a few points can easily be luck, so this gives you:
  - a bootstrap confidence interval for the difference (accuracy and kappa)
  - an exact McNemar test on which images each model got right
  - mean and SD over seeds
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score

from birads.evaluation.metrics import quadratic_kappa


def align(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Join the two tables on image_path. They have to cover the same test images."""
    m = a[["image_path", "patient_id", "true", "pred"]].merge(
        b[["image_path", "true", "pred"]], on="image_path", suffixes=("_a", "_b"))
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError(f"Prediction tables do not cover the same images "
                         f"({len(a)} vs {len(b)}, matched {len(m)}).")
    if not (m["true_a"] == m["true_b"]).all():
        raise ValueError("True labels differ between the two runs - different test sets?")
    return m


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar test. Only the images where one model is right and the other wrong matter."""
    only_a = int((correct_a & ~correct_b).sum())     # A right, B wrong
    only_b = int((~correct_a & correct_b).sum())     # B right, A wrong
    n = only_a + only_b
    p = 1.0 if n == 0 else float(binomtest(min(only_a, only_b), n, 0.5).pvalue)
    return {"a_right_b_wrong": only_a, "b_right_a_wrong": only_b, "p_value": p}


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                     cluster_col: str = "patient_id") -> dict:
    """Difference A minus B with a 95% interval.
    We resample patients and not images, because images of the same patient are not independent.
    """
    m = align(a, b)
    y, pa, pb = m["true_a"].values, m["pred_a"].values, m["pred_b"].values
    groups = m.groupby(cluster_col).indices
    patients = np.array(list(groups.keys()))
    rng = np.random.default_rng(seed)

    d_acc, d_qwk = [], []
    for _ in range(n_boot):
        chosen = rng.choice(len(patients), size=len(patients), replace=True)
        idx = np.concatenate([groups[patients[i]] for i in chosen])
        d_acc.append(accuracy_score(y[idx], pa[idx]) - accuracy_score(y[idx], pb[idx]))
        d_qwk.append(quadratic_kappa(y[idx], pa[idx]) - quadratic_kappa(y[idx], pb[idx]))

    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    return {
        "n_images": int(len(m)), "n_patients": int(len(patients)),
        "accuracy_a": float(accuracy_score(y, pa)), "accuracy_b": float(accuracy_score(y, pb)),
        "kappa_a": quadratic_kappa(y, pa), "kappa_b": quadratic_kappa(y, pb),
        "diff_accuracy": float(accuracy_score(y, pa) - accuracy_score(y, pb)),
        "diff_accuracy_ci95": ci(d_acc),
        "diff_kappa": float(quadratic_kappa(y, pa) - quadratic_kappa(y, pb)),
        "diff_kappa_ci95": ci(d_qwk),
        "mcnemar": mcnemar_exact(pa == y, pb == y),
    }


def mean_sd(values) -> tuple[float, float]:
    """Mean and sample standard deviation (SD is 0 when there is only one value)."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
