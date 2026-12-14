"""Augmentation pipelines (albumentations).

Rules we followed for ultrasound: horizontal flip is fine, vertical flip never (the skin
is always at the top), only small rotations, and noise is ok because it looks like speckle.
"""
from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2

from birads.config import IMAGENET_MEAN, IMAGENET_STD


def build_transforms(img_size: int = 256) -> dict:
    norm = [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]

    train_standard = A.Compose([              # BI-RADS 2, 3, 4
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.ElasticTransform(alpha=1, sigma=50, p=0.3),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.2),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.GaussNoise(p=0.3),
        *norm,
    ])

    train_birads5 = A.Compose([               # heavier, minority class only
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=20, p=0.7),
        A.ElasticTransform(alpha=1, sigma=50, p=0.5),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.4),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.6),
        A.GaussNoise(p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.3),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.4),
        *norm,
    ])

    evaluation = A.Compose([                  # validation / test: no augmentation
        A.Resize(img_size, img_size),
        *norm,
    ])

    return {"train_standard": train_standard,
            "train_birads5": train_birads5,
            "eval": evaluation}
