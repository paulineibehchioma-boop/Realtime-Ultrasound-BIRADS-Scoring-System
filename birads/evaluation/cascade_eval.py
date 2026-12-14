"""Runs the trained cascade on a split and saves one prediction row per image."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from birads.config import HAND_FEAT_COLS
from birads.evaluation.metrics import evaluate_predictions, format_report
from birads.models.cascade import load_cascade_stage
from birads.utils import save_json


def load_cascade(backbone: str, ckpts: dict, device):
    """ckpts is a dict with the paths for "stage1", "stage2a" and "stage2b"."""
    return tuple(load_cascade_stage(ckpts[s], backbone, len(HAND_FEAT_COLS), device)
                 for s in ("stage1", "stage2a", "stage2b"))


@torch.no_grad()
def predict_cascade(stage1, stage2a, stage2b, loader, device) -> pd.DataFrame:
    """Stage 1 decides benign or malignant, then the matching stage 2 picks the BI-RADS class. The loader must not shuffle."""
    for m in (stage1, stage2a, stage2b):
        m.eval()
    ds = loader.dataset                       # loader must have shuffle=False
    cols = {"true": [], "pred": [], "p_malignant": [], "p_birads3": [], "p_birads5": []}

    for imgs, feats, labels, _, _ in tqdm(loader, desc="cascade inference"):
        imgs, feats = imgs.to(device), feats.to(device)
        p1 = F.softmax(stage1(imgs, feats), dim=1)
        p2a = F.softmax(stage2a(imgs, feats), dim=1)
        p2b = F.softmax(stage2b(imgs, feats), dim=1)

        # routing: stage 1 says malignant -> use stage 2b (+2 turns 0/1 into BI-RADS 4/5)
        malignant = p1.argmax(1) == 1
        pred = torch.where(malignant, p2b.argmax(1) + 2, p2a.argmax(1))

        cols["true"] += labels.tolist()
        cols["pred"] += pred.cpu().tolist()
        cols["p_malignant"] += p1[:, 1].cpu().tolist()
        cols["p_birads3"] += p2a[:, 1].cpu().tolist()
        cols["p_birads5"] += p2b[:, 1].cpu().tolist()

    out = ds.df[["image_path", "patient_id", "source"]].copy().reset_index(drop=True)
    for k, v in cols.items():
        out[k] = np.asarray(v)
    return out


def evaluate_run(backbone: str, ckpts: dict, loader, device, out_dir: Path, title: str) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = load_cascade(backbone, ckpts, device)
    preds = predict_cascade(*stages, loader, device)
    metrics = evaluate_predictions(preds)
    preds.to_csv(out_dir / "test_predictions.csv", index=False)
    save_json(metrics, out_dir / "test_metrics.json")
    print(format_report(metrics, title))
    return metrics
