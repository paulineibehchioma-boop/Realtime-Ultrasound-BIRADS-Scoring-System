"""The cascade classifier.

A CNN looks at the image, a small MLP looks at the 8 hand-made features, and the two
are glued together before the last 2-way layer. The same class is used for all three
stages (stage1, stage2a, stage2b), they only differ in what they get trained on.

Heads up: the attribute names (feature_extractor, backbone.features, feat_branch, head)
are the same as in the old notebook classes on purpose. Checkpoints saved from the
notebooks then load without renaming any keys.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as tv

from birads.backbones import (ALL_BACKBONES, MEDICAL_ARCH, find_medical_weights,
                              medical_weights_dir, missing_weights_message)  # noqa: F401

# which torchvision ImageNet weights each backbone starts from
_WEIGHTS = {
    # from the old notebooks
    "vgg16": "IMAGENET1K_V1", "vgg19": "IMAGENET1K_V1",
    "efficientnet_b0": "IMAGENET1K_V1", "efficientnet_b3": "IMAGENET1K_V1",
    "densenet201": "IMAGENET1K_V1", "resnet50": "IMAGENET1K_V2",
    # added later
    "vgg16_bn": "IMAGENET1K_V1", "vgg19_bn": "IMAGENET1K_V1",
    "efficientnet_b1": "IMAGENET1K_V1", "efficientnet_b2": "IMAGENET1K_V1",
    "efficientnet_b4": "IMAGENET1K_V1", "efficientnet_v2_s": "IMAGENET1K_V1",
    "resnet18": "IMAGENET1K_V1", "resnet34": "IMAGENET1K_V1",
    "resnet101": "IMAGENET1K_V2", "resnext50_32x4d": "IMAGENET1K_V2",
    "densenet121": "IMAGENET1K_V1", "convnext_tiny": "IMAGENET1K_V1",
    "regnet_y_800mf": "IMAGENET1K_V1", "mobilenet_v3_large": "IMAGENET1K_V1",
}

_MEDICAL = MEDICAL_ARCH      # backbone -> (torchvision architecture, default weights file name)

assert set(_WEIGHTS) | set(_MEDICAL) == set(ALL_BACKBONES), "birads/backbones.py and cascade.py don't match"
BACKBONES = tuple(ALL_BACKBONES)

# these have .features + we do our own global average pool (same layout as the old classes)
_FEATURES_STYLE = {"vgg16", "vgg19", "vgg16_bn", "vgg19_bn", "efficientnet_b0", "efficientnet_b1",
                   "efficientnet_b2", "efficientnet_b4", "efficientnet_v2_s", "densenet201",
                   "densenet121", "convnext_tiny", "mobilenet_v3_large"}
# these already end with avgpool + flatten + .fc in torchvision
_FC_STYLE = {"resnet50", "resnet18", "resnet34", "resnet101", "resnext50_32x4d", "regnet_y_800mf"}
# efficientnet_b3 keeps the layout of the old notebook (whole model, classifier = Identity)
assert set(_WEIGHTS) == _FEATURES_STYLE | _FC_STYLE | {"efficientnet_b3"}, "a backbone has no layout"


def load_medical_weights(net: nn.Module, path) -> None:
    """Load a medical-pretrained checkpoint into a plain torchvision model.

    Checkpoints from different places name their keys a bit differently ("module.",
    "backbone." prefixes, old DenseNet names...), so we clean those up first. Then we
    check how many layers actually matched. If it is too few we stop with an error,
    because training on top of random weights without knowing it would be a bad surprise.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Medical weights not found: {path}\n"
            f"Download them and put them there, or set BIRADS_MEDICAL_WEIGHTS_DIR (see README).")

    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, nn.Module):
        obj = obj.state_dict()
    for key in ("state_dict", "model", "model_state_dict"):
        if isinstance(obj, dict) and isinstance(obj.get(key), dict):
            obj = obj[key]
            break

    cleaned = {}
    for k, v in obj.items():
        stripped = True
        while stripped:                                  # "module.backbone.conv1..." -> "conv1..."
            stripped = False
            for prefix in ("module.", "backbone.", "model."):
                if k.startswith(prefix):
                    k, stripped = k[len(prefix):], True
        k = re.sub(r"(denselayer\d+\.(?:norm|relu|conv))\.(\d+)", r"\1\2", k)   # old DenseNet naming
        cleaned[k] = v

    own = net.state_dict()
    matched = {k: v for k, v in cleaned.items() if k in own and own[k].shape == v.shape}
    body = [k for k in own if not k.startswith(("fc.", "classifier."))]   # the ImageNet head doesn't count
    frac = sum(k in matched for k in body) / len(body)
    if frac < 0.9:
        raise RuntimeError(
            f"Only {frac:.0%} of the layers in {path.name} matched the {type(net).__name__} architecture. "
            f"Wrong file? Example keys in the file: {list(cleaned)[:3]}")
    net.load_state_dict(matched, strict=False)
    print(f"  loaded medical weights from {path.name} ({frac:.0%} of backbone layers matched)")


class CascadeClassifier(nn.Module):
    """One stage of the cascade: CNN embedding + hand-made features -> 2 classes."""

    def __init__(self, backbone: str = "vgg16", num_hand_feats: int = 8, pretrained: bool = True):
        super().__init__()
        if backbone not in ALL_BACKBONES:
            raise ValueError(f"Unknown backbone {backbone!r}. Choose from {BACKBONES}")
        self.backbone_name = backbone

        arch = _MEDICAL[backbone][0] if backbone in _MEDICAL else backbone
        self._features_style = arch in _FEATURES_STYLE

        if backbone in _MEDICAL:
            net = getattr(tv, arch)(weights=None)
            if pretrained:            # pretrained=False is used when we load our own checkpoint
                path = find_medical_weights(backbone)
                if path is None:
                    raise FileNotFoundError(missing_weights_message(backbone))
                load_medical_weights(net, path)
        else:
            net = getattr(tv, arch)(weights=_WEIGHTS[arch] if pretrained else None)

        if self._features_style:
            if arch in ("vgg16", "vgg19"):
                in_feats = 512
            elif arch == "efficientnet_b0":
                in_feats = net.classifier[1].in_features
            elif arch == "densenet201":
                in_feats = net.classifier.in_features
            else:
                # the newer ones: just push a dummy image through and look at the channels
                net.features.eval()
                with torch.no_grad():
                    in_feats = net.features(torch.zeros(1, 3, 64, 64)).shape[1]
            self.feature_extractor = net.features
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.flatten = nn.Flatten()
            self.backbone = nn.Module()
            self.backbone.features = self.feature_extractor     # alias, used for freezing and Grad-CAM
        elif arch == "efficientnet_b3":
            in_feats = net.classifier[1].in_features
            net.classifier = nn.Identity()
            self.backbone = net
        else:                                                   # resnet / resnext / regnet
            in_feats = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
            self.backbone.features = nn.Sequential(*list(net.children())[:-1])

        self.feat_branch = nn.Sequential(
            nn.BatchNorm1d(num_hand_feats),
            nn.Linear(num_hand_feats, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        self.head = nn.Sequential(
            nn.Linear(in_feats + 32, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, 2),
        )

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        """The CNN part only: one vector per image."""
        if self._features_style:
            return self.flatten(self.pool(self.feature_extractor(images)))
        return self.backbone(images)

    def forward(self, images: torch.Tensor, hand_feats: torch.Tensor) -> torch.Tensor:
        """Glue the image vector and the feature vector together and classify."""
        fused = torch.cat([self.embed(images), self.feat_branch(hand_feats)], dim=1)
        return self.head(fused)


def load_cascade_stage(ckpt_path, backbone: str, num_hand_feats: int, device) -> CascadeClassifier:
    """Build the model without downloading pretrained weights, then load our own checkpoint."""
    model = CascadeClassifier(backbone, num_hand_feats, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model.eval()
