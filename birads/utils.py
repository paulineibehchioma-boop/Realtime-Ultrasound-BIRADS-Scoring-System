"""Small helpers: seeding, picking the device, reading/writing json."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np


def seed_everything(seed: int) -> None:
    """Fix every random seed we can. cudnn is made deterministic too (a bit slower)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # no torch installed, that's fine for the tests
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """GPU if there is one, otherwise CPU (with a warning, because training on CPU is very slow)."""
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: no GPU found. Training will be very slow.")
    return device


def save_json(obj, path) -> None:
    """Write obj as json, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path):
    """Read a json file written by save_json."""
    with open(path, "r") as f:
        return json.load(f)
