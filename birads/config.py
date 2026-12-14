"""All the settings in one place (they used to be spread over notebook cells).

Paths come from environment variables, so the same code runs on a laptop or on
Kaggle without editing anything:
    BIRADS_BREAST_DIR    BrEaST folder (images + masks)
    BIRADS_BREAST_XLSX   BrEaST clinical spreadsheet
    BIRADS_BUSBRA_ROOT   BUS-BRA folder (Images/, Masks/, bus_data.csv)
    BIRADS_WORK_DIR      where everything we create gets saved
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

# labels: BI-RADS 2..5 become classes 0..3 because pytorch wants 0-indexed classes
BIRADS_MAP = {2: 0, 3: 1, 4: 2, 5: 3}          # BI-RADS category -> class index
BIRADS_NAMES = ["BIRADS 2", "BIRADS 3", "BIRADS 4", "BIRADS 5"]
NUM_CLASSES = 4

# every backbone starts from ImageNet weights, so we use the ImageNet mean/std
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# the 8 hand-made features that go into every classifier next to the image
HAND_FEAT_COLS = [
    "width_height_ratio", "circularity", "solidity",
    "margin_roughness", "compactness",
    "echo_mean", "echo_std", "lesion_area_ratio",
]

# the main experiment switch:
#   mask_only = keep the lesion, black out everything else (using the U-Net mask)
#   full      = the same image, background left as it is
INPUT_MODES = ("mask_only", "full")

STAGES = ("stage1", "stage2a", "stage2b")
STAGE_DESCRIPTIONS = {
    "stage1": "benign (BIRADS 2/3) vs malignant (BIRADS 4/5)",
    "stage2a": "BIRADS 2 vs 3   (trained on benign cases only)",
    "stage2b": "BIRADS 4 vs 5   (trained on malignant cases only)",
}


def _path_from_env(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default))


@dataclass
class Config:
    # paths
    breast_dir: Path = field(default_factory=lambda: _path_from_env(
        "BIRADS_BREAST_DIR", "data/BrEaST-Lesions_USG-images_and_masks"))
    breast_xlsx: Path = field(default_factory=lambda: _path_from_env(
        "BIRADS_BREAST_XLSX", "data/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx"))
    busbra_root: Path = field(default_factory=lambda: _path_from_env(
        "BIRADS_BUSBRA_ROOT", "data/BUSBRA"))
    work_dir: Path = field(default_factory=lambda: _path_from_env(
        "BIRADS_WORK_DIR", "outputs"))

    # data
    seed: int = 42
    val_size: float = 0.15
    test_size: float = 0.15
    img_size: int = 256
    use_bbox_crop: bool = True       # crop BUS-BRA images to the lesion bbox (+ margin)
    crop_margin: float = 0.25        # margin around the bbox, as a fraction of max(w, h)
    mask_dilate_kernel: int = 9      # dilation applied to the U-Net mask in mask_only mode
    seg_threshold: float = 0.5
    num_workers: int = 0             # 0 = safest; raise it once masks are cached
    runs_subdir: str = "runs"        # experiment outputs (smoke tests use a separate folder)

    # U-Net training
    seg_epochs: int = 50
    seg_unfreeze_epoch: int = 10
    seg_lr: float = 1e-4
    seg_weight_decay: float = 1e-5

    # cascade classifier training
    batch_size: int = 16
    cls_epochs: int = 60
    cls_unfreeze_epoch: int = 15     # backbone frozen for the first N epochs
    backbone_lr: float = 1e-5
    head_lr: float = 1e-3
    cls_weight_decay: float = 1e-4
    grad_clip: float = 1.0
    save_every: int = 5              # save a resume file every N epochs (lose at most this many if killed)

    # folders we create
    @property
    def manifest_dir(self) -> Path:
        return self.work_dir / "manifests"

    @property
    def ckpt_dir(self) -> Path:
        return self.work_dir / "checkpoints"

    @property
    def runs_dir(self) -> Path:
        return self.work_dir / self.runs_subdir

    @property
    def cache_dir(self) -> Path:
        return self.work_dir / "mask_cache"

    @property
    def results_dir(self) -> Path:
        return self.work_dir / "results"

    @property
    def unet_ckpt(self) -> Path:
        return self.ckpt_dir / "best_unet.pth"

    def make_dirs(self) -> None:
        for d in (self.manifest_dir, self.ckpt_dir, self.runs_dir,
                  self.cache_dir, self.results_dir):
            d.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}
