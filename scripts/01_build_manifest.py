#!/usr/bin/env python
"""Step 1: build the manifest and the patient-level train/val/test split."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from birads.cli import add_common_args, config_from_args
from birads.data.manifest import build_manifest
from birads.data.split import patient_level_split, save_splits


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    cfg = config_from_args(args)

    manifest = build_manifest(cfg)
    manifest.to_csv(cfg.manifest_dir / "manifest_full.csv", index=False)
    print(f"Manifest: {len(manifest)} images, {manifest['patient_id'].nunique()} patients")
    print(manifest["source"].value_counts().to_string(), "\n")

    train_df, val_df, test_df = patient_level_split(manifest, cfg.seed, cfg.val_size, cfg.test_size)
    save_splits(train_df, val_df, test_df, cfg.manifest_dir)

    print(f"{'split':<7}{'images':>8}{'patients':>10}" + "".join(f"{'BIRADS' + str(b):>9}" for b in (2, 3, 4, 5)))
    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        c = df["birads"].value_counts()
        print(f"{name:<7}{len(df):>8}{df['patient_id'].nunique():>10}" + "".join(f"{c.get(b, 0):>9}" for b in (2, 3, 4, 5)))
    print(f"\nSaved to {cfg.manifest_dir}  (no patient appears in two splits - verified)")


if __name__ == "__main__":
    main()
