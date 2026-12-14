#!/usr/bin/env python
"""Step 7: one table for ALL backbones, mask_only vs full (mean and SD over seeds).

Reads results/comparison_<backbone>.json from step 6, plus the validation accuracies from
the training histories. Use --also-from to pull in results from the other notebooks.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from birads.cli import add_common_args, config_from_args
from birads.backbones import ALL_BACKBONES
from birads.evaluation.compare import mean_sd
from birads.utils import load_json


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--backbones", nargs="+", default=ALL_BACKBONES)
    p.add_argument("--also-from", nargs="*", default=[],
                   help="other work dirs (e.g. outputs of the other notebooks) to pull results from")
    args = p.parse_args()
    cfg = config_from_args(args)

    side = ["| Backbone | Mask-only accuracy | Mask-only kappa | Full accuracy | Full kappa |", "|---|---|---|---|---|"]
    lines = ["Choose the model by the VALIDATION column; the test columns are for reporting only.\n",
             "| Backbone | Input | Val acc (mean of 3 stages) | Test accuracy (mean ± SD) | Test QWK (mean ± SD) | "
             "mask_only − full accuracy | McNemar p (per seed) |", "|---|---|---|---|---|---|---|"]
    roots = [cfg.work_dir] + [Path(x) for x in args.also_from]
    for bb in args.backbones:
        root = next((r for r in roots if (r / "results" / f"comparison_{bb}.json").exists()), roots[0])
        f = root / "results" / f"comparison_{bb}.json"
        if not f.exists():
            print(f"skip {bb}: {f.name} not found (run steps 4-6 for it)")
            continue
        rs = load_json(f)["per_seed"]
        n = len(rs)
        diff = mean_sd([r["diff_accuracy"] for r in rs])
        pv = ", ".join(f"{r['mcnemar']['p_value']:.2f}" for r in rs)
        ak = {m: (mean_sd([r[f"accuracy_{k}"] for r in rs])[0], mean_sd([r[f"kappa_{k}"] for r in rs])[0])
              for m, k in (("mask_only", "a"), ("full", "b"))}
        side.append(f"| {bb} | {ak['mask_only'][0]:.3f} | {ak['mask_only'][1]:.3f} | {ak['full'][0]:.3f} | {ak['full'][1]:.3f} |")
        for mode, k in (("mask_only", "a"), ("full", "b")):
            acc = mean_sd([r[f"accuracy_{k}"] for r in rs])
            qwk = mean_sd([r[f"kappa_{k}"] for r in rs])
            vals = []
            for d in sorted((root / cfg.runs_subdir).glob(f"{bb}_{mode}_seed*")):
                h = [load_json(d / f"{st}_history.json").get("best_val_acc") for st in ("stage1", "stage2a", "stage2b")
                     if (d / f"{st}_history.json").exists()]
                if h and None not in h:
                    vals.append(sum(h) / len(h))
            val = f"{sum(vals) / len(vals):.3f}" if vals else "n/a"
            extra = f"{diff[0]:+.3f} ± {diff[1]:.3f} (n={n})" if mode == "mask_only" else ""
            lines.append(f"| {bb} | {mode} | {val} | {acc[0]:.3f} ± {acc[1]:.3f} | {qwk[0]:.3f} ± {qwk[1]:.3f} | "
                         f"{extra} | {pv if mode == 'mask_only' else ''} |")
    text = "\n".join(side) + "\n\n(single table of the mean over seeds; details below)\n\n" + "\n".join(lines)
    print(text)
    (cfg.results_dir / "summary_all_backbones.md").write_text(text)
    print(f"\nSaved to {cfg.results_dir / 'summary_all_backbones.md'}")


if __name__ == "__main__":
    main()
