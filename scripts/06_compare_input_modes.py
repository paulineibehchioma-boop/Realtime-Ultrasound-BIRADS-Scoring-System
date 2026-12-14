#!/usr/bin/env python
"""Step 6: compare mask_only and full for one backbone, with statistics.

    python scripts/06_compare_input_modes.py --backbone vgg16

It looks in runs/ for <backbone>_mask_only_seed* and <backbone>_full_seed* folders that have
a test_predictions.csv (made by step 5). For each seed (same seed = paired) you get the accuracy
and quadratic kappa of both modes, the difference with a 95% bootstrap interval over patients,
and a McNemar p-value. With several seeds you also get mean and SD.
The tables are saved in results/ as comparison_<backbone>.json and .md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import pandas as pd

from birads.cli import add_common_args, config_from_args
from birads.evaluation.compare import mean_sd, paired_bootstrap
from birads.utils import load_json, save_json


def _find_runs(runs_dir: Path, backbone: str, mode: str, extra: list[str]) -> dict:
    """seed -> predictions table. Extra folders you pass in are named by their folder name."""
    found = {}
    for d in sorted(runs_dir.glob(f"{backbone}_{mode}_seed*")):
        if (d / "test_predictions.csv").exists():
            found[load_json(d / "run_config.json")["seed"]] = pd.read_csv(d / "test_predictions.csv")
    for e in extra:
        d = Path(e)
        found[d.name] = pd.read_csv(d / "test_predictions.csv")
    return found


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--backbone", default="vgg16")
    p.add_argument("--mask-only-extra", nargs="*", default=[], help="extra mask_only run folders (e.g. a legacy run)")
    p.add_argument("--full-extra", nargs="*", default=[], help="extra full run folders")
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args()
    cfg = config_from_args(args)

    mask = _find_runs(cfg.runs_dir, args.backbone, "mask_only", args.mask_only_extra)
    full = _find_runs(cfg.runs_dir, args.backbone, "full", args.full_extra)
    if not mask or not full:
        sys.exit(f"Need predictions for BOTH modes. Found mask_only={list(mask)}, full={list(full)}. "
                 "Run steps 4 and 5 first.")

    if set(mask) & set(full):
        pairs = [(s, mask[s], full[s]) for s in sorted(set(mask) & set(full), key=str)]
    else:  # no shared seeds (e.g. a legacy mask-only run vs new full runs): pair every combination
        pairs = [(f"{a}-vs-{b}", mask[a], full[b]) for a in mask for b in full]

    results, lines = [], [f"# {args.backbone}: mask_only vs full\n",
                          "| seed | mask_only acc | full acc | diff (95% CI) | mask_only QWK | full QWK | "
                          "diff QWK (95% CI) | McNemar p |", "|---|---|---|---|---|---|---|---|"]
    for seed, a, b in pairs:
        r = paired_bootstrap(a, b, n_boot=args.n_boot)
        r["seed"] = str(seed)
        results.append(r)
        lo, hi = r["diff_accuracy_ci95"]; klo, khi = r["diff_kappa_ci95"]
        lines.append(f"| {seed} | {r['accuracy_a']:.3f} | {r['accuracy_b']:.3f} | "
                     f"{r['diff_accuracy']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {r['kappa_a']:.3f} | {r['kappa_b']:.3f} | "
                     f"{r['diff_kappa']:+.3f} [{klo:+.3f}, {khi:+.3f}] | {r['mcnemar']['p_value']:.3f} |")

    summary = {}
    if len(results) > 1:
        for key, label in (("accuracy", "accuracy"), ("kappa", "QWK")):
            ma, sa = mean_sd([r[f"{key}_a"] for r in results])
            mb, sb = mean_sd([r[f"{key}_b"] for r in results])
            summary[key] = {"mask_only": [ma, sa], "full": [mb, sb]}
            lines.append(f"\n**{label}, mean ± SD over {len(results)} seeds:** "
                         f"mask_only {ma:.3f} ± {sa:.3f} | full {mb:.3f} ± {sb:.3f}")
    lines.append("\nDifference = mask_only − full (positive favours mask_only). CI: patient-level bootstrap.")

    text = "\n".join(lines)
    print(text)
    save_json({"per_seed": results, "summary": summary}, cfg.results_dir / f"comparison_{args.backbone}.json")
    (cfg.results_dir / f"comparison_{args.backbone}.md").write_text(text)
    print(f"\nSaved to {cfg.results_dir}")


if __name__ == "__main__":
    main()
