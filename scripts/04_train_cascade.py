#!/usr/bin/env python
"""Step 4: train the 3-stage cascade.

The main experiment (everything the same except the input):

    python scripts/04_train_cascade.py --backbone vgg16 --input-mode both --seeds 42 43 44

  mask_only : only the lesion, background zeroed with the U-Net mask
  full      : the same cropped, contrast-enhanced image with the background kept
  both      : trains one after the other, same seed and same settings
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from birads import deadline
from birads.cli import add_common_args, config_from_args
from birads.config import INPUT_MODES
from birads.models.cascade import BACKBONES
from birads.pipeline import prepare
from birads.training.train_cascade import train_cascade
from birads.utils import get_device


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--backbone", default="vgg16", choices=BACKBONES)
    p.add_argument("--input-mode", default="both", choices=(*INPUT_MODES, "both"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--epochs", type=int, default=None, help="override cls_epochs (default 60)")
    p.add_argument("--overwrite", action="store_true", help="retrain even if a complete run exists")
    p.add_argument("--smoke-test", action="store_true",
                   help="2 epochs on a tiny subset - checks the code runs end-to-end (~1-2 min)")
    args = p.parse_args()
    cfg = config_from_args(args)
    if args.epochs:
        cfg.cls_epochs = args.epochs
    if args.smoke_test:
        cfg.cls_epochs, cfg.cls_unfreeze_epoch = 2, 1
        cfg.runs_subdir = "runs_smoke_test"                  # never mixes with real runs
        cfg.make_dirs()
        print("SMOKE TEST: results are meaningless; outputs go to", cfg.runs_dir)

    device = get_device()
    modes = INPUT_MODES if args.input_mode == "both" else (args.input_mode,)
    for mode in modes:
        prep = prepare(cfg, mode, device, smoke=args.smoke_test)
        for seed in args.seeds:
            try:
                train_cascade(cfg, prep.data, args.backbone, seed, device, overwrite=args.overwrite)
            except deadline.OutOfTime as e:
                print(f"\nSTOPPED (time limit): {e}. Finished stages are saved, run again with --resume.")
                sys.exit(deadline.STOP_CODE)


if __name__ == "__main__":
    main()
