"""Image helpers that only need OpenCV and numpy (no torch)."""
from __future__ import annotations

import ast

import cv2
import numpy as np
import pandas as pd


def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    """CLAHE on the L channel of the LAB image, so contrast improves but the colours don't shift."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def crop_to_bbox(img: np.ndarray, bbox_str, margin: float = 0.25) -> np.ndarray:
    """Crop around the lesion box (x, y, w, h) with a bit of margin.
    If the box is missing or broken we just return the whole image.
    """
    try:
        x, y, w, h = ast.literal_eval(bbox_str)
        H, W = img.shape[:2]
        m = int(max(w, h) * margin)
        x1, y1 = max(0, x - m), max(0, y - m)
        x2, y2 = min(W, x + w + m), min(H, y + h + m)
        crop = img[y1:y2, x1:x2]
        if crop.shape[0] > 10 and crop.shape[1] > 10:
            return crop
    except Exception:
        pass
    return img


def load_cropped_rgb(row: pd.Series, use_bbox_crop: bool = True,
                     crop_margin: float = 0.25) -> np.ndarray:
    """What the classifier sees before any masking: CLAHE, RGB, and the bbox crop for BUS-BRA."""
    img = cv2.imread(row["image_path"])
    if img is None:
        raise FileNotFoundError(f"Could not read image: {row['image_path']}")
    img = cv2.cvtColor(apply_clahe(img), cv2.COLOR_BGR2RGB)
    if use_bbox_crop and row["source"] == "busbra" and pd.notna(row.get("bbox")):
        img = crop_to_bbox(img, row["bbox"], crop_margin)
    return img


def zero_background(img_rgb: np.ndarray, mask_bin: np.ndarray, dilate_kernel: int = 9) -> np.ndarray:
    """Keep the lesion (mask grown a little so the edge isn't cut off) and black out the rest."""
    kernel = np.ones((dilate_kernel, dilate_kernel), np.uint8)
    mask = cv2.dilate(mask_bin.astype(np.uint8), kernel, iterations=1)
    out = img_rgb.copy()
    out[mask == 0] = 0
    return out
