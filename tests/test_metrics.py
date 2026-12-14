import numpy as np
import pandas as pd

from birads.evaluation.metrics import binary_breakdown, evaluate_predictions, one_vs_rest_table, stage_aucs
from sklearn.metrics import confusion_matrix


def _preds():
    # reproduces the confusion matrix of the original VGG16 mask-only run (N = 323)
    cm = np.array([[59, 23, 8, 0], [13, 43, 19, 0], [0, 20, 95, 10], [0, 0, 22, 11]])
    true, pred = [], []
    for t in range(4):
        for p in range(4):
            true += [t] * cm[t, p]
            pred += [p] * cm[t, p]
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"true": true, "pred": pred})
    df["p_malignant"] = np.clip(0.5 * (df["true"] >= 2) + rng.normal(0.25, 0.2, len(df)), 0, 1)
    df["p_birads3"] = rng.random(len(df))
    df["p_birads5"] = rng.random(len(df))
    return df, cm


def test_matches_original_notebook_numbers():
    df, cm = _preds()
    m = evaluate_predictions(df)
    assert m["n_images"] == 323
    assert abs(m["accuracy"] - 0.6440) < 1e-3            # 64.4 % in the notebook
    assert abs(m["quadratic_kappa"] - 0.7586) < 1e-3     # kappa 0.7586 in the notebook
    b = m["binary"]
    assert (b["TP"], b["TN"], b["FP"], b["FN"]) == (138, 138, 27, 20)
    rows = one_vs_rest_table(np.array(m["confusion_matrix"]))
    assert (rows[0]["TP"], rows[0]["FP"], rows[0]["TN"], rows[0]["FN"]) == (59, 13, 220, 31)
    assert (rows[3]["TP"], rows[3]["FP"], rows[3]["TN"], rows[3]["FN"]) == (11, 10, 280, 22)


def test_binary_breakdown_simple():
    b = binary_breakdown([0, 1, 2, 3], [0, 2, 2, 1])
    assert (b["TP"], b["TN"], b["FP"], b["FN"]) == (1, 1, 1, 1)


def test_stage_aucs_runs():
    df, _ = _preds()
    a = stage_aucs(df)
    assert 0.5 < a["stage1_benign_vs_malignant"] <= 1.0
    assert set(a) == {"stage1_benign_vs_malignant", "stage2a_birads2_vs_3", "stage2b_birads4_vs_5"}
