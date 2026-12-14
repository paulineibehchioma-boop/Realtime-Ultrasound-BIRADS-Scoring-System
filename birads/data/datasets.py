"""Datasets: one for the U-Net, one for the cascade classifier (with the full / mask_only switch)."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from birads.config import BIRADS_MAP, HAND_FEAT_COLS, INPUT_MODES, Config
from birads.data.imaging import apply_clahe, load_cropped_rgb, zero_background
from birads.data.mask_cache import PredictedMaskCache
from birads.data.split import build_cascade_labels
from birads.features.morphology import normalise_features


class SegmentationDataset(Dataset):
    """Image + ground-truth mask pairs for the U-Net. Rows without a mask file are dropped."""

    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df[df["mask_path"].notna()].reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.cvtColor(apply_clahe(cv2.imread(row["image_path"])), cv2.COLOR_BGR2RGB)
        mask = (cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)
        if self.transform:
            out = self.transform(image=img, mask=mask)      # transform image+mask together
            img, mask = out["image"], out["mask"].unsqueeze(0)
        return img, mask


class CascadeDataset(Dataset):
    """Input for all three cascade stages.

    input_mode:
      "mask_only" -> keep the lesion pixels, zero the background (using the U-Net mask)
      "full"      -> same pipeline, but the background stays

    Everything else is identical for both (CLAHE, crop, features, augmentation, labels),
    so the masking is the only thing that differs between the two modes.
    Returns (image, features, 4-class label, binary label, sub label).
    """

    def __init__(self, df: pd.DataFrame, feat_df: pd.DataFrame, cfg: Config,
                 input_mode: str, feat_means: pd.Series, feat_stds: pd.Series,
                 standard_transform=None, birads5_transform=None,
                 is_training: bool = False,
                 mask_cache: PredictedMaskCache | None = None):
        if input_mode not in INPUT_MODES:
            raise ValueError(f"input_mode must be one of {INPUT_MODES}, got {input_mode!r}")
        if input_mode == "mask_only" and mask_cache is None:
            raise ValueError("mask_only mode needs a PredictedMaskCache")

        df = build_cascade_labels(df.reset_index(drop=True)) if "binary_label" not in df else df.reset_index(drop=True)
        self.df = df.merge(feat_df[["image_path"] + HAND_FEAT_COLS],
                           on="image_path", how="left").reset_index(drop=True)
        self.features = normalise_features(self.df[HAND_FEAT_COLS], feat_means, feat_stds)

        self.cfg = cfg
        self.input_mode = input_mode
        self.standard_transform = standard_transform
        self.birads5_transform = birads5_transform
        self.is_training = is_training
        self.mask_cache = mask_cache

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        label = int(row["label"])

        img = load_cropped_rgb(row, self.cfg.use_bbox_crop, self.cfg.crop_margin)

        # this if is the whole difference between the two experiments
        if self.input_mode == "mask_only":
            mask = self.mask_cache.get(row["image_path"], img)
            img = zero_background(img, mask, self.cfg.mask_dilate_kernel)

        # BI-RADS 5 is the rarest class, so in training it gets the heavier augmentation
        use_b5 = (self.is_training and label == BIRADS_MAP[5]
                  and self.birads5_transform is not None)
        transform = self.birads5_transform if use_b5 else self.standard_transform
        if transform is not None:
            img = transform(image=img)["image"]

        return (img,
                torch.from_numpy(self.features[idx]),
                label,
                int(row["binary_label"]),
                int(row["sub_label"]))
