"""The 8 hand-made features we compute from the lesion mask.

They try to copy what a radiologist looks at (the BI-RADS words):
  width_height_ratio   orientation, "taller than wide" (< 1) looks suspicious
  circularity          shape, 4*pi*area / perimeter^2, a perfect circle is 1.0
  solidity             margin, area / convex hull area
  margin_roughness     margin, how much the distance from centre to edge varies
  compactness          shape, perimeter^2 / area
  echo_mean, echo_std  brightness inside the lesion, and how uneven it is
  lesion_area_ratio    how much of the image the lesion takes up
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from birads.config import HAND_FEAT_COLS, Config
from birads.data.imaging import apply_clahe


def extract_features_from_mask(image_bgr: np.ndarray, mask_binary: np.ndarray) -> dict:
    """mask_binary is a uint8 mask with only 0 and 255 in it."""
    nan_result = {k: np.nan for k in HAND_FEAT_COLS}

    contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return nan_result

    cnt = max(contours, key=cv2.contourArea)      # largest blob = main lesion
    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, closed=True)
    if area < 10 or peri < 1:
        return nan_result

    feats = {}
    _, _, w, h = cv2.boundingRect(cnt)
    feats["width_height_ratio"] = w / h if h > 0 else np.nan
    feats["circularity"] = (4 * np.pi * area) / (peri ** 2)

    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    feats["solidity"] = area / hull_area if hull_area > 0 else np.nan
    feats["compactness"] = (peri ** 2) / area

    M = cv2.moments(cnt)
    if M["m00"] > 0:
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        pts = cnt[:, 0, :].astype(float)
        radii = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
        feats["margin_roughness"] = np.std(radii) / (np.mean(radii) + 1e-6)
    else:
        feats["margin_roughness"] = np.nan

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lesion = gray[mask_binary > 127]
    feats["echo_mean"] = float(lesion.mean()) if len(lesion) else np.nan
    feats["echo_std"] = float(lesion.std()) if len(lesion) else np.nan

    H, W = mask_binary.shape[:2]
    feats["lesion_area_ratio"] = area / (H * W)
    return feats


def extract_features_for_df(df: pd.DataFrame, seg_model, cfg: Config, device,
                            desc: str = "Extracting") -> pd.DataFrame:
    """Run the U-Net on each full image and take the features from the predicted mask.
    We use predicted masks on purpose and not the real ones, because in real use there is no real mask.
    """
    import albumentations as A
    import torch
    from albumentations.pytorch import ToTensorV2
    from tqdm import tqdm

    from birads.config import IMAGENET_MEAN, IMAGENET_STD

    tf = A.Compose([A.Resize(cfg.img_size, cfg.img_size),
                    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])
    seg_model.eval()
    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        img_bgr = cv2.imread(row["image_path"])
        if img_bgr is None:
            continue
        rgb = cv2.cvtColor(apply_clahe(img_bgr), cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            x = tf(image=rgb)["image"].unsqueeze(0).to(device)
            pred = torch.sigmoid(seg_model(x)).squeeze().cpu().numpy()
        h0, w0 = img_bgr.shape[:2]
        pred_bin = (cv2.resize(pred, (w0, h0)) > cfg.seg_threshold).astype(np.uint8) * 255

        feats = extract_features_from_mask(img_bgr, pred_bin)
        feats.update({k: row[k] for k in ("image_path", "label", "birads", "source", "patient_id")})
        records.append(feats)
    return pd.DataFrame(records)


def compute_norm_stats(feat_train_df: pd.DataFrame):
    """Mean and std from the training split only, so nothing from val/test leaks in."""
    means = feat_train_df[HAND_FEAT_COLS].mean()
    stds = feat_train_df[HAND_FEAT_COLS].std().replace(0, 1.0)
    return means, stds


def normalise_features(raw: pd.DataFrame, means: pd.Series, stds: pd.Series) -> np.ndarray:
    """z-score the features.

    Careful, this is a leftover from the old notebooks and we kept it so the old results can be
    reproduced: NaNs (empty predicted masks) are set to 0 on the raw scale BEFORE the z-score,
    instead of being replaced by the mean.
    """
    arr = np.nan_to_num(raw[HAND_FEAT_COLS].values.astype(np.float32), nan=0.0)
    return ((arr - means.values) / stds.values).astype(np.float32)
