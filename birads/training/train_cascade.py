"""Trains the 3-stage cascade for one experiment (backbone + input mode + seed).

stage1  : benign vs malignant     (all training cases)
stage2a : BI-RADS 2 vs 3          (benign cases only)
stage2b : BI-RADS 4 vs 5          (malignant cases only)

The recipe is the one from the old notebook (train_mo_stage): backbone frozen for the first
15 epochs, lr 1e-5 for the backbone and 1e-3 for the rest, Adam with a cosine schedule,
gradient clipping, plain cross-entropy, balanced sampling for stages 1 and 2b, and we keep
the epoch with the best validation accuracy.

full and mask_only both go through this same function, so the input is the only thing that
changes between them.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from birads import deadline
from birads.config import HAND_FEAT_COLS, STAGE_DESCRIPTIONS, STAGES, Config
from birads.data.datasets import CascadeDataset
from birads.data.mask_cache import PredictedMaskCache
from birads.models.cascade import CascadeClassifier
from birads.utils import load_json, save_json, seed_everything

# what each stage uses: which cases, which target, and whether it gets
# class-balanced sampling + the heavy augmentation for BI-RADS 5
STAGE_SPEC = {
    "stage1":  dict(only_binary=None, target="binary_label", balanced=True,  heavy_aug=True),
    "stage2a": dict(only_binary=0,    target="sub_label",    balanced=False, heavy_aug=False),
    "stage2b": dict(only_binary=1,    target="sub_label",    balanced=True,  heavy_aug=True),
}


@dataclass
class CascadeData:
    """All the data a cascade run needs, bundled up."""
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    feat_train: pd.DataFrame
    feat_val: pd.DataFrame
    feat_means: pd.Series
    feat_stds: pd.Series
    transforms: dict
    input_mode: str
    mask_cache: PredictedMaskCache | None = None


def _loader(ds, cfg: Config, train: bool, sampler=None) -> DataLoader:
    # the feature branch has a BatchNorm1d, which breaks on a batch of 1, so drop that last tiny batch
    drop_last = train and (len(ds) % cfg.batch_size == 1)
    return DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler,
                      shuffle=(train and sampler is None), drop_last=drop_last,
                      num_workers=cfg.num_workers)


def build_stage_loaders(stage: str, data: CascadeData, cfg: Config):
    """Train and validation loaders for one stage, plus the name of the target column it learns.
    Stage 2a only sees benign cases and stage 2b only malignant ones (see STAGE_SPEC).
    """
    spec = STAGE_SPEC[stage]
    tr, va = data.train_df, data.val_df
    if spec["only_binary"] is not None:
        tr = tr[tr["binary_label"] == spec["only_binary"]]
        va = va[va["binary_label"] == spec["only_binary"]]
    tr, va = tr.reset_index(drop=True), va.reset_index(drop=True)

    common = dict(cfg=cfg, input_mode=data.input_mode, feat_means=data.feat_means,
                  feat_stds=data.feat_stds, mask_cache=data.mask_cache)
    train_ds = CascadeDataset(
        tr, data.feat_train, standard_transform=data.transforms["train_standard"],
        birads5_transform=data.transforms["train_birads5"] if spec["heavy_aug"] else None,
        is_training=spec["heavy_aug"], **common)
    val_ds = CascadeDataset(va, data.feat_val, standard_transform=data.transforms["eval"],
                            is_training=False, **common)

    sampler = None
    if spec["balanced"]:
        target = tr[spec["target"]]
        weights = 1.0 / target.map(target.value_counts())          # inverse class frequency
        sampler = WeightedRandomSampler(torch.as_tensor(weights.values, dtype=torch.float),
                                        num_samples=len(tr), replacement=True)
    return _loader(train_ds, cfg, True, sampler), _loader(val_ds, cfg, False), spec["target"]


def _is_complete(hist_path: Path, ckpt_path: Path, epochs: int) -> bool:
    """True if this stage already ran all its epochs, so a re-run can skip it."""
    if not (hist_path.exists() and ckpt_path.exists()):
        return False
    return len(load_json(hist_path)["train_loss"]) >= epochs


def train_stage(stage: str, model: CascadeClassifier, train_loader, val_loader, target_col: str,
                cfg: Config, device, ckpt_path: Path, hist_path: Path, last_path: Path, seed: int) -> float:
    """Train one stage and return its best validation accuracy.
    ckpt_path keeps the best epoch, last_path is the small file we resume from if the session is cut off.
    """
    seed_everything(seed)       # same starting point for every stage and every input mode
    label_pos = {"binary_label": 3, "sub_label": 4}[target_col]   # position in dataset tuple

    # start with the backbone frozen so the new layers can settle first
    for p in model.backbone.parameters():
        p.requires_grad = False
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam([
        {"params": model.backbone.parameters(), "lr": cfg.backbone_lr},
        {"params": list(model.feat_branch.parameters()) + list(model.head.parameters()),
         "lr": cfg.head_lr},
    ], weight_decay=cfg.cls_weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.cls_epochs, eta_min=1e-6)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc, best_epoch = 0.0, 0
    start_epoch = 1

    # if an earlier run was cut off in the middle of this stage, carry on from the saved epoch
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best_acc, best_epoch = state["history"], state["best_acc"], state["best_epoch"]
        start_epoch = state["epoch"] + 1
        print(f"  [{stage}] resuming after epoch {state['epoch']} (best val acc so far {best_acc:.4f})")
        if start_epoch > cfg.cls_unfreeze_epoch:      # the backbone was already unfrozen back then
            for p in model.backbone.parameters():
                p.requires_grad = True

    def save_resume_file(epoch):
        tmp = last_path.with_suffix(".tmp")           # write to a temp file first, so a kill can't leave a half file
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "history": history,
                    "best_acc": best_acc, "best_epoch": best_epoch, "epoch": epoch}, tmp)
        os.replace(tmp, last_path)

    for epoch in range(start_epoch, cfg.cls_epochs + 1):
        epoch_start = time.time()
        if epoch == cfg.cls_unfreeze_epoch + 1:
            for p in model.backbone.parameters():
                p.requires_grad = True

        model.train()
        losses = []
        for batch in tqdm(train_loader, desc=f"{stage} {epoch:02d}/{cfg.cls_epochs}", leave=False):
            imgs, feats = batch[0].to(device), batch[1].to(device)
            target = batch[label_pos].to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs, feats), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        v_losses, correct, total = [], 0, 0
        with torch.no_grad():
            for batch in val_loader:
                imgs, feats = batch[0].to(device), batch[1].to(device)
                target = batch[label_pos].to(device)
                logits = model(imgs, feats)
                v_losses.append(criterion(logits, target).item())
                correct += (logits.argmax(1) == target).sum().item()
                total += target.size(0)

        acc = correct / total
        history["train_loss"].append(float(np.mean(losses)))
        history["val_loss"].append(float(np.mean(v_losses)))
        history["val_acc"].append(acc)
        scheduler.step()

        # keep the best epoch by validation accuracy (never look at the test set here)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
            torch.save(model.state_dict(), ckpt_path)
        save_json(history, hist_path)           # saved every epoch

        if epoch % 10 == 0 or epoch == 1:
            print(f"  [{stage}] epoch {epoch:02d} | val acc {acc:.4f}")

        if epoch % cfg.save_every == 0:
            save_resume_file(epoch)

        # close to the time limit: save where we are and stop, the next session continues from here
        left = deadline.time_left()
        if left is not None and epoch < cfg.cls_epochs and left < 2 * (time.time() - epoch_start) + 120:
            save_resume_file(epoch)
            raise deadline.OutOfTime(f"{stage} stopped after epoch {epoch}/{cfg.cls_epochs}, progress saved")

    history["best_val_acc"], history["best_epoch"] = best_acc, best_epoch
    save_json(history, hist_path)
    if last_path.exists():
        os.remove(last_path)                  # finished, the resume file is not needed any more
    print(f"  [{stage}] done - best val acc {best_acc:.4f} (epoch {best_epoch})")
    return best_acc


def run_dir_for(cfg: Config, backbone: str, input_mode: str, seed: int) -> Path:
    return cfg.runs_dir / f"{backbone}_{input_mode}_seed{seed}"


def train_cascade(cfg: Config, data: CascadeData, backbone: str, seed: int, device,
                  overwrite: bool = False) -> Path:
    """Trains the three stages of one experiment and returns the run folder."""
    run_dir = run_dir_for(cfg, backbone, data.input_mode, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json({"backbone": backbone, "input_mode": data.input_mode, "seed": seed,
               "n_train": len(data.train_df), "n_val": len(data.val_df),
               "config": cfg.to_dict()}, run_dir / "run_config.json")

    print(f"\n{'=' * 64}\n  {backbone} | input_mode={data.input_mode} | seed={seed}\n{'=' * 64}")
    for stage in STAGES:
        ckpt, hist = run_dir / f"{stage}.pth", run_dir / f"{stage}_history.json"
        last = run_dir / f"{stage}_last.pt"
        if overwrite:
            for f in (ckpt, hist, last):
                if f.exists():
                    os.remove(f)
        elif _is_complete(hist, ckpt, cfg.cls_epochs):
            print(f"  [{stage}] already complete - skipping (use --overwrite to retrain)")
            continue

        deadline.check(300, stage)      # not even 5 minutes left: don't start
        print(f"\n--- {stage}: {STAGE_DESCRIPTIONS[stage]}")
        train_loader, val_loader, target = build_stage_loaders(stage, data, cfg)
        model = CascadeClassifier(backbone, num_hand_feats=len(HAND_FEAT_COLS)).to(device)
        train_stage(stage, model, train_loader, val_loader, target, cfg, device, ckpt, hist, last, seed)
    return run_dir
