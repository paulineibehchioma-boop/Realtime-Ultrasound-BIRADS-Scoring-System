#!/usr/bin/env python
"""Runs the WHOLE pipeline, start to finish, with one command.

    python scripts/run_all.py --backbones vgg16 --seeds 42 43 44
    python scripts/run_all.py --backbones group_a_efficientnet --seeds 42
    python scripts/run_all.py --backbones resnet18 convnext_tiny --dry-run    # only prints the steps

Steps: 1 manifest + split, 2 U-Net, 3 features + mask cache, then for every backbone
4 train (both input modes), 5 test evaluation, 6 comparison, and at the end 7 one summary table.
The backbone list is in birads/backbones.py (keywords: core, extra, all, all_except_vgg16, group_a_...).

Everything is retrained from scratch unless you pass --resume. --from-step N starts at step N
(for example --from-step 4 keeps the U-Net and the features you already have).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from birads import deadline  # noqa: E402
from birads.backbones import MEDICAL_BACKBONES, find_medical_weights, missing_weights_message  # noqa: E402
from birads.backbones import ALL_BACKBONES, ALL_EXCEPT_VGG16, CORE_BACKBONES, EXTRA_BACKBONES, GROUPS  # noqa: E402

HERE = Path(__file__).resolve().parent


def common_args(a):
    out = []
    if a.work_dir:
        out += ["--work-dir", a.work_dir]
    return out


def build_steps(a):
    py, common = sys.executable, []
    if a.work_dir:
        common += ["--work-dir", a.work_dir]
    if a.no_bbox_crop:
        common += ["--no-bbox-crop"]
    ow = [] if a.resume else ["--overwrite"]
    seeds = [str(s) for s in a.seeds]
    steps = [
        (1, "Build manifest + patient-level split", [py, HERE / "01_build_manifest.py", *common]),
        (2, "Train U-Net segmentation", [py, HERE / "02_train_unet.py", *common, *ow]),
        (3, "Extract features + cache masks", [py, HERE / "03_extract_features.py", *common]),
    ]
    if not a.skip_smoke:
        steps.append((4, f"Smoke test ({a.backbones[0]}, 2 epochs, tiny subset)",
                      [py, HERE / "04_train_cascade.py", *common, "--backbone", a.backbones[0],
                       "--input-mode", "both", "--smoke-test"]))
    for bb in a.backbones:
        cas = ["--backbone", bb, "--input-mode", "both"]
        steps += [
            (4, f"[{bb}] Train cascades: mask_only + full, seeds {' '.join(seeds)}",
             [py, HERE / "04_train_cascade.py", *common, *cas, "--seeds", *seeds, *ow]),
            (5, f"[{bb}] Evaluate on the test split",
             [py, HERE / "05_evaluate_cascade.py", *common, *cas, "--seeds", *seeds]),
            (6, f"[{bb}] Compare mask_only vs full (with statistics)",
             [py, HERE / "06_compare_input_modes.py", *common, "--backbone", bb]),
        ]
    steps.append((7, "Summary table across all backbones",
                  [py, HERE / "07_summary_all_backbones.py", *common, "--backbones", *a.backbones]))
    return [s for s in steps if s[0] >= a.from_step]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbones", nargs="+", default=CORE_BACKBONES,
                   help="names, or keywords: core | extra | all | all_except_vgg16 | group_a_... (see birads/backbones.py)")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--work-dir", default=None)
    p.add_argument("--no-bbox-crop", action="store_true")
    p.add_argument("--from-step", type=int, default=1, choices=range(1, 8))
    p.add_argument("--resume", action="store_true", help="reuse finished checkpoints instead of retraining")
    p.add_argument("--skip-smoke", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-hours", type=float, default=None,
                   help="stop cleanly before this many hours (Kaggle: use 10.5 for the 12 hour limit)")
    a = p.parse_args()
    kw = {"core": CORE_BACKBONES, "extra": EXTRA_BACKBONES, "all": ALL_BACKBONES,
          "all_except_vgg16": ALL_EXCEPT_VGG16, **GROUPS}
    a.backbones = [b for name in a.backbones for b in kw.get(name, [name])]
    bad = [b for b in a.backbones if b not in ALL_BACKBONES]
    if bad:
        p.error(f"unknown backbone(s) {bad}; choose from {ALL_BACKBONES}")

    if not a.dry_run:      # check the medical weights BEFORE spending hours on the other steps
        for bb in a.backbones:
            if bb in MEDICAL_BACKBONES and find_medical_weights(bb) is None:
                sys.exit("\n" + missing_weights_message(bb))
    steps = build_steps(a)
    if a.max_hours and not a.dry_run:
        deadline.set_deadline(a.max_hours)
    stopped = False
    t0 = time.time()
    for n, title, cmd in steps:
        print(f"\n{'#' * 70}\n# STEP {n}: {title}\n{'#' * 70}", flush=True)
        print("$", " ".join(str(c) for c in cmd), flush=True)
        if a.dry_run:
            continue
        code = subprocess.run([str(c) for c in cmd]).returncode
        if code == deadline.STOP_CODE:       # out of time: not an error, just stop here
            stopped = True
            break
        if code != 0:
            sys.exit(f"\nStep {n} failed. Fix the error, then continue with: "
                     f"python scripts/run_all.py --from-step {n} --resume")
    if stopped:
        print("\nSTOPPED because of the time limit. Nothing is lost: finished stages are saved.")
        print("Summary of the backbones that are completely done:")
        subprocess.run([sys.executable, str(HERE / "07_summary_all_backbones.py"), *common_args(a),
                        "--backbones", *a.backbones])
        print("\nNEXT SESSION: start a new session with this output as an input, copy it into the work")
        print("folder and run the same command again with --from-step 4 --resume. It carries on from here.")
        return
    if not a.dry_run:
        print(f"\nAll steps finished in {(time.time() - t0) / 3600:.1f} h. See outputs/results/")


if __name__ == "__main__":
    main()
