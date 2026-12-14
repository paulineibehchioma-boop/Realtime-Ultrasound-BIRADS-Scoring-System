"""Loss and metrics for the segmentation."""
from __future__ import annotations

import torch
import torch.nn as nn


class DiceBCELoss(nn.Module):
    """BCE keeps the start of training stable, Dice copes with the lesion being a tiny part of the image. We just add the two."""

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()      # sigmoid + BCE: feed raw logits

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(2, 3))
        dice = 1 - (2 * inter + self.smooth) / (
            probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + self.smooth)
        return self.bce(logits, targets) + dice.mean()


def dice_score(pred_logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-6) -> float:
    """Mean Dice over the batch, after thresholding the sigmoid at 0.5."""
    preds = (torch.sigmoid(pred_logits) > 0.5).float()
    inter = (preds * targets).sum(dim=(2, 3))
    dice = (2 * inter + smooth) / (preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + smooth)
    return dice.mean().item()


def iou_score(pred_logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-6) -> float:
    """Mean IoU over the batch, after thresholding the sigmoid at 0.5."""
    preds = (torch.sigmoid(pred_logits) > 0.5).float()
    inter = (preds * targets).sum(dim=(2, 3))
    union = preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) - inter
    return ((inter + smooth) / (union + smooth)).mean().item()
