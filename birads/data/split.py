"""Patient-level split, and the labels for the cascade."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def patient_level_split(manifest: pd.DataFrame, seed: int = 42,
                        val_size: float = 0.15, test_size: float = 0.15):
    """Split by patient, never by image, so nobody ends up in two splits.
    Stratified on BI-RADS, 70/15/15 by default.
    """
    patient_df = (manifest.drop_duplicates("patient_id")[["patient_id", "birads"]]
                  .reset_index(drop=True))

    holdout = round(val_size + test_size, 10)
    train_pats, temp_pats = train_test_split(
        patient_df["patient_id"], test_size=holdout,
        stratify=patient_df["birads"], random_state=seed)

    temp_df = patient_df[patient_df["patient_id"].isin(temp_pats)]
    val_pats, test_pats = train_test_split(
        temp_df["patient_id"], test_size=test_size / holdout,
        stratify=temp_df["birads"], random_state=seed)

    train_df = manifest[manifest["patient_id"].isin(train_pats)].reset_index(drop=True)
    val_df = manifest[manifest["patient_id"].isin(val_pats)].reset_index(drop=True)
    test_df = manifest[manifest["patient_id"].isin(test_pats)].reset_index(drop=True)

    # if one of these fails the split is broken, so stop here
    assert not (set(train_pats) & set(val_pats)), "LEAK: train/val share patients"
    assert not (set(train_pats) & set(test_pats)), "LEAK: train/test share patients"
    assert not (set(val_pats) & set(test_pats)), "LEAK: val/test share patients"
    return train_df, val_df, test_df


def build_cascade_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Make the two cascade targets.

    binary_label: 0 = benign (BI-RADS 2/3), 1 = malignant (4/5)
    sub_label:    decides inside each side.
                  benign:    0 = BI-RADS 2, 1 = BI-RADS 3
                  malignant: 0 = BI-RADS 4, 1 = BI-RADS 5
    """
    df = df.copy()
    df["binary_label"] = (df["label"] >= 2).astype(int)
    df["sub_label"] = df["label"].map({0: 0, 1: 1, 2: 0, 3: 1})
    return df


def save_splits(train_df, val_df, test_df, out_dir) -> None:
    """Save the three splits as train.csv, val.csv and test.csv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)


def load_splits(in_dir):
    """Read the three split files back. Stops with a clear message if script 01 was not run yet."""
    in_dir = Path(in_dir)
    missing = [n for n in ("train.csv", "val.csv", "test.csv") if not (in_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"{missing} not found in {in_dir}. Run scripts/01_build_manifest.py first.")
    return tuple(pd.read_csv(in_dir / n) for n in ("train.csv", "val.csv", "test.csv"))
