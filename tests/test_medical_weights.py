import os
import tempfile
from pathlib import Path

from birads import backbones


def _with_dir(files):
    d = tempfile.mkdtemp()
    for f in files:
        p = Path(d) / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    os.environ["BIRADS_MEDICAL_WEIGHTS_DIR"] = d
    return d


def test_finds_default_name():
    d = _with_dir(["ResNet50.pt"])
    assert backbones.find_medical_weights("radimagenet_resnet50") == Path(d) / "ResNet50.pt"


def test_finds_other_name_in_subfolder():
    d = _with_dir(["sub/radimagenet_DenseNet121_weights.pth"])
    assert backbones.find_medical_weights("radimagenet_densenet121").name == "radimagenet_DenseNet121_weights.pth"


def test_missing_gives_none_and_helpful_message():
    _with_dir(["something_else.h5"])
    assert backbones.find_medical_weights("radimagenet_resnet50") is None
    assert "something_else.h5" in backbones.missing_weights_message("radimagenet_resnet50")
    os.environ.pop("BIRADS_MEDICAL_WEIGHTS_DIR")
