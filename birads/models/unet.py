"""U-Net with a ResNet34 encoder (segmentation_models_pytorch)."""
from __future__ import annotations

import torch
import segmentation_models_pytorch as smp


def build_unet(pretrained: bool = True):
    """pretrained=False skips the ImageNet download, handy when we load our own checkpoint anyway."""
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=1,
        activation=None,          # raw logits, the sigmoid comes later
    )


def load_unet(ckpt_path, device):
    model = build_unet(pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model.eval()
