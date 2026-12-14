#!/usr/bin/env python
"""Step 2: train the U-Net and print its Dice / IoU on the test split."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from birads.cli import add_common_args, config_from_args
from birads.data.split import load_splits
from birads.training.train_unet import evaluate_unet, train_unet
from birads.utils import get_device, save_json


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--overwrite", action="store_true", help="retrain even if a checkpoint exists")
    args = p.parse_args()
    cfg = config_from_args(args)
    if args.epochs:
        cfg.seg_epochs = args.epochs

    device = get_device()
    train_df, val_df, test_df = load_splits(cfg.manifest_dir)
    model = train_unet(cfg, train_df, val_df, device, overwrite=args.overwrite)

    res = evaluate_unet(cfg, model, test_df, device)
    print(f"Test split - Dice {res['dice']:.4f} | IoU {res['iou']:.4f} | {res['n_images']} images")
    save_json(res, cfg.results_dir / "unet_test_metrics.json")


if __name__ == "__main__":
    main()
