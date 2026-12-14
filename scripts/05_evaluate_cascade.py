#!/usr/bin/env python
"""Step 5: evaluate trained cascades on the TEST split.

Runs made by step 4:
    python scripts/05_evaluate_cascade.py --backbone vgg16 --input-mode both --seeds 42 43 44

Checkpoints saved by the OLD notebooks (for example your VGG16 mask-only run):
    python scripts/05_evaluate_cascade.py --backbone vgg16 --input-mode mask_only \\
        --ckpt-stage1  outputs/checkpoints/vgg_cascade_stage1.pth \\
        --ckpt-stage2a outputs/checkpoints/vgg_cascade_stage2a.pth \\
        --ckpt-stage2b outputs/checkpoints/vgg_cascade_stage2b.pth \\
        --out-dir outputs/runs/vgg16_mask_only_legacy

Each run folder gets test_predictions.csv (one row per image) and test_metrics.json.
Only do this after you are done choosing the model on the validation data.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from birads.cli import add_common_args, config_from_args
from birads.config import INPUT_MODES, STAGES
from birads.evaluation.cascade_eval import evaluate_run
from birads.models.cascade import BACKBONES
from birads.pipeline import make_test_loader, prepare
from birads.training.train_cascade import run_dir_for
from birads.utils import get_device


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--backbone", default="vgg16", choices=BACKBONES)
    p.add_argument("--input-mode", default="both", choices=(*INPUT_MODES, "both"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--ckpt-stage1", default=None)
    p.add_argument("--ckpt-stage2a", default=None)
    p.add_argument("--ckpt-stage2b", default=None)
    p.add_argument("--out-dir", default=None, help="needed with --ckpt-* (explicit checkpoints)")
    args = p.parse_args()
    cfg = config_from_args(args)
    device = get_device()

    explicit = [args.ckpt_stage1, args.ckpt_stage2a, args.ckpt_stage2b]
    if any(explicit):
        if not all(explicit) or not args.out_dir or args.input_mode == "both":
            p.error("explicit checkpoints need all three --ckpt-stage*, --out-dir and a single --input-mode")
        prep = prepare(cfg, args.input_mode, device)
        evaluate_run(args.backbone, dict(zip(STAGES, explicit)), make_test_loader(prep, cfg), device,
                     Path(args.out_dir), f"{args.backbone} | {args.input_mode} | explicit checkpoints")
        return

    modes = INPUT_MODES if args.input_mode == "both" else (args.input_mode,)
    for mode in modes:
        prep = prepare(cfg, mode, device)
        loader = make_test_loader(prep, cfg)
        for seed in args.seeds:
            run_dir = run_dir_for(cfg, args.backbone, mode, seed)
            ckpts = {s: run_dir / f"{s}.pth" for s in STAGES}
            missing = [str(c) for c in ckpts.values() if not c.exists()]
            if missing:
                print(f"SKIP {run_dir.name}: missing {missing}")
                continue
            evaluate_run(args.backbone, ckpts, loader, device, run_dir,
                         f"{args.backbone} | {mode} | seed {seed} - TEST")


if __name__ == "__main__":
    main()
