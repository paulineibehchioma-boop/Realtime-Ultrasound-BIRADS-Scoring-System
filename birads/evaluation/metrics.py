"""Metrics for the 4-class cascade output (no torch needed).

Expects a table with these columns:
  true         0..3 (BI-RADS 2..5)
  pred         0..3, what the cascade predicted
  p_malignant  stage 1 probability of malignant
  p_birads3    stage 2a probability of BI-RADS 3
  p_birads5    stage 2b probability of BI-RADS 5
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, roc_auc_score)

from birads.config import BIRADS_NAMES

LABELS = [0, 1, 2, 3]


def quadratic_kappa(y_true, y_pred) -> float:
    """Cohen's kappa with quadratic weights: a BI-RADS 2 predicted as 5 costs more than 4 predicted as 5."""
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=LABELS))


def one_vs_rest_table(cm: np.ndarray) -> list[dict]:
    """For each BI-RADS class: TP, FP, TN, FN, sensitivity, specificity, PPV and NPV (that class against the rest)."""
    n = cm.sum()
    rows = []
    for i, name in enumerate(BIRADS_NAMES):
        tp = int(cm[i, i]); fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp); tn = int(n - tp - fn - fp)
        rows.append({
            "class": name, "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "ppv": tp / (tp + fp) if tp + fp else 0.0,
            "npv": tn / (tn + fn) if tn + fn else 0.0,
        })
    return rows


def binary_breakdown(y_true, y_pred) -> dict:
    """Benign (BI-RADS 2/3) vs malignant (4/5), malignant is the positive class."""
    t = np.asarray(y_true) >= 2
    p = np.asarray(y_pred) >= 2
    tp = int((t & p).sum()); tn = int((~t & ~p).sum())
    fp = int((~t & p).sum()); fn = int((t & ~p).sum())
    div = lambda a, b: a / b if b else 0.0
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
            "ppv": div(tp, tp + fp), "npv": div(tn, tn + fn)}


def _safe_auc(y, score):
    y = np.asarray(y)
    return float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None


def stage_aucs(df: pd.DataFrame) -> dict:
    """AUC of each stage, using its own softmax probability.

    Stage 2a and 2b are only scored on the cases the cascade really sent to them (and whose
    true side matches), like in the old notebooks.
    """
    y, pred = df["true"].values, df["pred"].values
    out = {"stage1_benign_vs_malignant": _safe_auc(y >= 2, df["p_malignant"].values)}
    m = (pred < 2) & (y < 2)
    out["stage2a_birads2_vs_3"] = _safe_auc(y[m] == 1, df["p_birads3"].values[m]) if m.any() else None
    m = (pred >= 2) & (y >= 2)
    out["stage2b_birads4_vs_5"] = _safe_auc(y[m] == 3, df["p_birads5"].values[m]) if m.any() else None
    return out


def evaluate_predictions(df: pd.DataFrame) -> dict:
    """All the test metrics for one prediction table, as one dict (this is what test_metrics.json holds)."""
    y, p = df["true"].values, df["pred"].values
    cm = confusion_matrix(y, p, labels=LABELS)
    return {
        "n_images": int(len(df)),
        "accuracy": float(accuracy_score(y, p)),
        "quadratic_kappa": quadratic_kappa(y, p),
        "confusion_matrix": cm.tolist(),
        "per_class_report": classification_report(
            y, p, labels=LABELS, target_names=BIRADS_NAMES, output_dict=True, zero_division=0),
        "one_vs_rest": one_vs_rest_table(cm),
        "binary": binary_breakdown(y, p),
        "auc": stage_aucs(df),
    }


def format_report(m: dict, title: str = "") -> str:
    """The metrics dict as text that is easy to read in a console or a notebook."""
    lines = ["=" * 64, f"  {title}" if title else "  RESULTS", "=" * 64,
             f"4-class accuracy : {m['accuracy']:.4f} ({m['accuracy'] * 100:.1f}%)",
             f"Quadratic kappa  : {m['quadratic_kappa']:.4f}",
             f"N test images    : {m['n_images']}", "", "Confusion matrix (rows = true, cols = predicted)",
             "      " + "".join(f"{n[-1]:>6}" for n in BIRADS_NAMES)]
    for name, row in zip(BIRADS_NAMES, m["confusion_matrix"]):
        lines.append(f"{name:<9}" + "".join(f"{v:>6}" for v in row))
    b = m["binary"]
    lines += ["", "Benign vs malignant:",
              f"  sensitivity {b['sensitivity']:.3f} | specificity {b['specificity']:.3f} | "
              f"PPV {b['ppv']:.3f} | NPV {b['npv']:.3f}   (FN = {b['FN']} malignant missed)",
              "", "Stage AUCs:"]
    for k, v in m["auc"].items():
        lines.append(f"  {k:<30}: {'n/a' if v is None else f'{v:.3f}'}")
    return "\n".join(lines)
