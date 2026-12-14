"""Puts together everything a cascade run needs, using the files from scripts 01-03."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from torch.utils.data import DataLoader

from birads.config import Config
from birads.data.datasets import CascadeDataset
from birads.data.mask_cache import PredictedMaskCache, precompute_masks
from birads.data.split import build_cascade_labels, load_splits
from birads.data.transforms import build_transforms
from birads.features.morphology import compute_norm_stats
from birads.models.unet import load_unet
from birads.training.train_cascade import CascadeData


@dataclass
class Prepared:
    data: CascadeData
    test_df: pd.DataFrame
    feat_test: pd.DataFrame


def load_feature_tables(cfg: Config):
    """Read the three feature tables that script 03 saved (train, val, test)."""
    names = ("features_train.csv", "features_val.csv", "features_test.csv")
    missing = [n for n in names if not (cfg.manifest_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"{missing} not found in {cfg.manifest_dir}. "
                                "Run scripts/03_extract_features.py first.")
    return tuple(pd.read_csv(cfg.manifest_dir / n) for n in names)


def _smoke_subset(df: pd.DataFrame, per_class: int) -> pd.DataFrame:
    """A few images per class, only for the quick smoke test."""
    return df.groupby("label", group_keys=False).head(per_class).reset_index(drop=True)


def prepare(cfg: Config, input_mode: str, device, smoke: bool = False) -> Prepared:
    """Load the split + features, make the cascade labels and the normalisation stats.
    For mask_only we also make sure the mask cache is filled. `full` mode doesn't need the U-Net at all.
    """
    train_df, val_df, test_df = load_splits(cfg.manifest_dir)
    feat_train, feat_val, feat_test = load_feature_tables(cfg)
    feat_means, feat_stds = compute_norm_stats(feat_train)      # train split only

    if smoke:                                                    # tiny stratified subset
        train_df, val_df = _smoke_subset(train_df, 8), _smoke_subset(val_df, 4)
        test_df = _smoke_subset(test_df, 4)

    mask_cache = None
    if input_mode == "mask_only":
        seg_model = load_unet(cfg.unet_ckpt, device) if cfg.unet_ckpt.exists() else None
        mask_cache = PredictedMaskCache.for_config(cfg, seg_model, device)
        if seg_model is not None:                                # one-off: fills any missing masks
            for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
                precompute_masks(df, mask_cache, cfg, desc=f"mask cache [{name}]")

    data = CascadeData(
        train_df=build_cascade_labels(train_df), val_df=build_cascade_labels(val_df),
        feat_train=feat_train, feat_val=feat_val,
        feat_means=feat_means, feat_stds=feat_stds,
        transforms=build_transforms(cfg.img_size),
        input_mode=input_mode, mask_cache=mask_cache)
    return Prepared(data, build_cascade_labels(test_df), feat_test)


def make_test_loader(prep: Prepared, cfg: Config) -> DataLoader:
    """Test loader with no augmentation and no shuffling (the evaluation code needs the original order)."""
    d = prep.data
    ds = CascadeDataset(prep.test_df, prep.feat_test, cfg, d.input_mode, d.feat_means, d.feat_stds,
                        standard_transform=d.transforms["eval"], is_training=False,
                        mask_cache=d.mask_cache)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
