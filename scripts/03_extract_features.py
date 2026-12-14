#!/usr/bin/env python
"""Step 3: run the U-Net on every image, compute the 8 features from the predicted masks,
and fill the mask cache that mask_only mode uses.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from birads.cli import add_common_args, config_from_args
from birads.config import HAND_FEAT_COLS
from birads.data.mask_cache import PredictedMaskCache, precompute_masks
from birads.data.split import load_splits
from birads.features.morphology import extract_features_for_df
from birads.models.unet import load_unet
from birads.utils import get_device


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--no-cache-masks", action="store_true", help="skip pre-computing the mask cache")
    args = p.parse_args()
    cfg = config_from_args(args)

    device = get_device()
    model = load_unet(cfg.unet_ckpt, device)
    splits = dict(zip(("train", "val", "test"), load_splits(cfg.manifest_dir)))

    for name, df in splits.items():
        feats = extract_features_for_df(df, model, cfg, device, desc=f"features [{name}]")
        feats.to_csv(cfg.manifest_dir / f"features_{name}.csv", index=False)
        n_nan = int(feats[HAND_FEAT_COLS].isna().any(axis=1).sum())
        print(f"  {name}: {len(feats)} rows, {n_nan} with NaN features (empty predicted mask)")

    if not args.no_cache_masks:
        cache = PredictedMaskCache.for_config(cfg, model, device)
        for name, df in splits.items():
            precompute_masks(df, cache, cfg, desc=f"mask cache [{name}]")
        print(f"Mask cache: {cache.cache_dir}")


if __name__ == "__main__":
    main()
