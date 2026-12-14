"""Saves the U-Net's predicted lesion masks, so the U-Net only runs once per image.

In the old notebooks the U-Net ran again inside __getitem__ for every image, every
epoch and every stage. The prediction never changes (eval mode, nothing random before
it), so now we compute it once and keep a small png per image.

The cache folder name has a fingerprint of the U-Net checkpoint and the crop settings
in it. A different U-Net or crop setting can't pick up old masks by mistake.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from birads.config import IMAGENET_MEAN, IMAGENET_STD, Config
from birads.data.imaging import load_cropped_rgb


def file_fingerprint(path: Path, n_chars: int = 10) -> str:
    """Short hash of a file. It goes into the cache folder name, so a new U-Net gets a new cache."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n_chars]


class PredictedMaskCache:
    def __init__(self, cache_dir: Path, seg_model=None, device=None,
                 img_size: int = 256, threshold: float = 0.5):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.seg_model = seg_model
        self.device = device
        self.img_size = img_size
        self.threshold = threshold
        self._tf = None

    @classmethod
    def for_config(cls, cfg: Config, seg_model=None, device=None) -> "PredictedMaskCache":
        if not cfg.unet_ckpt.exists():
            raise FileNotFoundError(f"U-Net checkpoint not found: {cfg.unet_ckpt}. "
                                    "Run scripts/02_train_unet.py first.")
        tag = (f"unet-{file_fingerprint(cfg.unet_ckpt)}_crop-{int(cfg.use_bbox_crop)}"
               f"-{cfg.crop_margin}_size-{cfg.img_size}_thr-{cfg.seg_threshold}")
        return cls(cfg.cache_dir / tag, seg_model, device, cfg.img_size, cfg.seg_threshold)

    def _file(self, image_path: str) -> Path:
        return self.cache_dir / (hashlib.md5(str(image_path).encode()).hexdigest()[:20] + ".png")

    def _predict(self, crop_rgb: np.ndarray) -> np.ndarray:
        import albumentations as A
        import torch
        from albumentations.pytorch import ToTensorV2

        if self.seg_model is None:
            raise FileNotFoundError(
                "Predicted mask not in cache and no U-Net loaded. "
                "Run scripts/03_extract_features.py (it fills the cache) first.")
        if self._tf is None:
            self._tf = A.Compose([A.Resize(self.img_size, self.img_size),
                                  A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                                  ToTensorV2()])
        self.seg_model.eval()
        with torch.no_grad():
            x = self._tf(image=crop_rgb)["image"].unsqueeze(0).to(self.device)
            prob = torch.sigmoid(self.seg_model(x)).squeeze().cpu().numpy()
        return ((prob > self.threshold).astype(np.uint8)) * 255

    def get(self, image_path: str, crop_rgb: np.ndarray) -> np.ndarray:
        """Returns the mask as 0/1, resized (nearest) to the size of the crop."""
        f = self._file(image_path)
        if f.exists():
            small = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        else:
            small = self._predict(crop_rgb)
            cv2.imwrite(str(f), small)
        small_bin = (small > 127).astype(np.uint8)
        h, w = crop_rgb.shape[:2]
        return cv2.resize(small_bin, (w, h), interpolation=cv2.INTER_NEAREST)


def precompute_masks(df: pd.DataFrame, cache: PredictedMaskCache, cfg: Config,
                     desc: str = "Caching masks") -> None:
    """Fills the cache for every image in df. Images that are already cached are skipped."""
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        if cache._file(row["image_path"]).exists():
            continue
        crop = load_cropped_rgb(row, cfg.use_bbox_crop, cfg.crop_margin)
        cache.get(row["image_path"], crop)
