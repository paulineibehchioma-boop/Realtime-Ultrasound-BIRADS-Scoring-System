"""Names of all the backbones, and how they are split into groups of 5.

No torch import here on purpose, so scripts and notebooks can read it anywhere.
"""
import os
from pathlib import Path

# the ones from the old notebooks
CORE_BACKBONES = ["vgg16", "vgg19", "efficientnet_b0", "efficientnet_b3", "resnet50", "densenet201"]

# extra ImageNet backbones, added to see if any of them scores higher
EXTRA_BACKBONES = [
    "vgg16_bn", "vgg19_bn",
    "efficientnet_b1", "efficientnet_b2", "efficientnet_b4", "efficientnet_v2_s",
    "resnet18", "resnet34", "resnet101", "resnext50_32x4d",
    "densenet121",
    "convnext_tiny",
    "regnet_y_800mf", "mobilenet_v3_large",
]

# pretrained on medical images (RadImageNet: CT, MRI and ultrasound) instead of ImageNet.
# You have to download the weight files yourself, see README.
MEDICAL_BACKBONES = ["radimagenet_resnet50", "radimagenet_densenet121"]

ALL_BACKBONES = CORE_BACKBONES + EXTRA_BACKBONES + MEDICAL_BACKBONES

# VGG16 has its own notebook, everything else is split into groups so that one
# notebook fits inside a Kaggle GPU session.
GROUPS = {
    "group_a_efficientnet": ["efficientnet_b0", "efficientnet_b1", "efficientnet_b2",
                             "efficientnet_b3", "efficientnet_b4"],
    "group_b_resnet": ["resnet18", "resnet34", "resnet50", "resnet101", "resnext50_32x4d"],
    "group_c_densenet_convnext_regnet": ["densenet121", "densenet201", "convnext_tiny",
                                         "efficientnet_v2_s", "regnet_y_800mf"],
    "group_d_vgg_variants_mobilenet": ["vgg19", "vgg16_bn", "vgg19_bn", "mobilenet_v3_large"],
    "group_e_medical_radimagenet": ["radimagenet_resnet50", "radimagenet_densenet121"],
}

ALL_EXCEPT_VGG16 = [b for b in ALL_BACKBONES if b != "vgg16"]


# ---- medical weights (RadImageNet). We can't ship these, you download them yourself ----
# backbone -> (torchvision architecture, default file name)
MEDICAL_ARCH = {
    "radimagenet_resnet50": ("resnet50", "ResNet50.pt"),
    "radimagenet_densenet121": ("densenet121", "DenseNet121.pt"),
}
_WEIGHT_SUFFIXES = (".pt", ".pth", ".pkl", ".bin")


def medical_weights_dir() -> Path:
    return Path(os.environ.get("BIRADS_MEDICAL_WEIGHTS_DIR", "weights"))


def find_medical_weights(backbone: str):
    """Path of the weights file, or None. We try the default name first, then look in the
    folder (and subfolders) for any .pt/.pth file with the architecture in its name."""
    arch, default = MEDICAL_ARCH[backbone]
    d = medical_weights_dir()
    if (d / default).exists():
        return d / default
    if d.exists():
        found = sorted(p for p in d.rglob("*")
                       if p.is_file() and p.suffix.lower() in _WEIGHT_SUFFIXES and arch in p.name.lower())
        if found:
            return found[0]
    return None


def missing_weights_message(backbone: str) -> str:
    arch, default = MEDICAL_ARCH[backbone]
    d = medical_weights_dir()
    seen = [str(p.relative_to(d)) for p in list(d.rglob("*"))[:15] if p.is_file()] if d.exists() else []
    return (f"No medical weights found for {backbone}.\n"
            f"  looked in: {d}  (exists: {d.exists()})\n"
            f"  files there: {seen if seen else 'none'}\n"
            f"  We need a PyTorch file (.pt/.pth) of a {arch} with '{arch}' in its name, e.g. {default}.\n"
            f"  Keras .h5 files don't work. Set BIRADS_MEDICAL_WEIGHTS_DIR to the folder that has it,\n"
            f"  or skip the medical backbones (see README).")
