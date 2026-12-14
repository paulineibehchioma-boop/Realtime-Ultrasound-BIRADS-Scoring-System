"""Small helpers the scripts share (common arguments, building the Config)."""
from __future__ import annotations

import argparse

from birads.config import Config


def add_common_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--work-dir", default=None, help="Output folder (default: $BIRADS_WORK_DIR or ./outputs)")
    p.add_argument("--no-bbox-crop", action="store_true",
                   help="Do not crop BUS-BRA images to the lesion bbox (use the whole frame)")
    p.add_argument("--batch-size", type=int, default=None)
    return p


def config_from_args(args) -> Config:
    cfg = Config()
    if getattr(args, "work_dir", None):
        from pathlib import Path
        cfg.work_dir = Path(args.work_dir)
    if getattr(args, "no_bbox_crop", False):
        cfg.use_bbox_crop = False
    if getattr(args, "batch_size", None):
        cfg.batch_size = args.batch_size
    if getattr(args, "seed", None) is not None and not isinstance(args.seed, list):
        cfg.seed = args.seed
    cfg.make_dirs()
    return cfg
