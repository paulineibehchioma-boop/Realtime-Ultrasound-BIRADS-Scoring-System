"""Training and evaluation of the U-Net."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from birads.config import Config
from birads.data.datasets import SegmentationDataset
from birads.data.transforms import build_transforms
from birads.models.losses import DiceBCELoss, dice_score, iou_score
from birads.models.unet import build_unet, load_unet
from birads.utils import load_json, save_json, seed_everything


def train_unet(cfg: Config, train_df, val_df, device, overwrite: bool = False):
    ckpt, hist_path = cfg.unet_ckpt, cfg.ckpt_dir / "seg_history.json"
    if ckpt.exists() and hist_path.exists() and not overwrite:
        hist = load_json(hist_path)
        print(f"U-Net checkpoint exists - skipping training. Best val Dice: {max(hist['val_dice']):.4f}")
        return load_unet(ckpt, device)

    seed_everything(cfg.seed)
    tfs = build_transforms(cfg.img_size)
    loader_kw = dict(batch_size=cfg.batch_size, num_workers=2, pin_memory=device.type == "cuda")
    train_loader = DataLoader(SegmentationDataset(train_df, tfs["train_standard"]), shuffle=True, **loader_kw)
    val_loader = DataLoader(SegmentationDataset(val_df, tfs["eval"]), shuffle=False, **loader_kw)

    model = build_unet(pretrained=True).to(device)
    criterion = DiceBCELoss()
    optimizer = Adam(model.parameters(), lr=cfg.seg_lr, weight_decay=cfg.seg_weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.seg_epochs, eta_min=1e-6)

    history = {"train_loss": [], "val_loss": [], "val_dice": [], "val_iou": []}
    best_dice = 0.0

    for epoch in range(1, cfg.seg_epochs + 1):
        # first only the decoder learns, then we unfreeze the encoder too
        if epoch == 1:
            for p in model.encoder.parameters():
                p.requires_grad = False
        elif epoch == cfg.seg_unfreeze_epoch + 1:
            for p in model.encoder.parameters():
                p.requires_grad = True
            print(f"  epoch {epoch}: encoder unfrozen")

        model.train()
        losses = []
        for imgs, masks in tqdm(train_loader, desc=f"U-Net {epoch:02d}/{cfg.seg_epochs}", leave=False):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), masks)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        v_loss, v_dice, v_iou = [], [], []
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                v_loss.append(criterion(logits, masks).item())
                v_dice.append(dice_score(logits, masks))
                v_iou.append(iou_score(logits, masks))

        history["train_loss"].append(float(np.mean(losses)))
        history["val_loss"].append(float(np.mean(v_loss)))
        history["val_dice"].append(float(np.mean(v_dice)))
        history["val_iou"].append(float(np.mean(v_iou)))
        scheduler.step()

        if history["val_dice"][-1] > best_dice:
            best_dice = history["val_dice"][-1]
            torch.save(model.state_dict(), ckpt)
        save_json(history, hist_path)           # saved every epoch: survives crashes

        if epoch % 5 == 0 or epoch == 1:
            print(f"  epoch {epoch:02d} | train {history['train_loss'][-1]:.4f} | "
                  f"val {history['val_loss'][-1]:.4f} | dice {history['val_dice'][-1]:.4f} | "
                  f"iou {history['val_iou'][-1]:.4f}")

    print(f"U-Net done. Best val Dice: {best_dice:.4f}")
    return load_unet(ckpt, device)


@torch.no_grad()
def evaluate_unet(cfg: Config, model, df, device) -> dict:
    """Mean Dice and IoU on a split, measured against the real masks."""
    tfs = build_transforms(cfg.img_size)
    loader = DataLoader(SegmentationDataset(df, tfs["eval"]), batch_size=cfg.batch_size, shuffle=False)
    model.eval()
    dices, ious = [], []
    for imgs, masks in loader:
        logits = model(imgs.to(device))
        masks = masks.to(device)
        dices.append(dice_score(logits, masks))
        ious.append(iou_score(logits, masks))
    return {"dice": float(np.mean(dices)), "iou": float(np.mean(ious)), "n_images": len(loader.dataset)}
