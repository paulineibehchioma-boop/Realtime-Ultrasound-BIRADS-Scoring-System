"""These need torch and torchvision, so they are skipped if it is not installed. Run them on Kaggle or Colab."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from birads.config import HAND_FEAT_COLS
from birads.models.cascade import BACKBONES, CascadeClassifier


@pytest.mark.parametrize("backbone", BACKBONES)
def test_forward_shape_and_state_dict_roundtrip(backbone):
    m = CascadeClassifier(backbone, len(HAND_FEAT_COLS), pretrained=False).eval()
    x, f = torch.randn(2, 3, 256, 256), torch.randn(2, len(HAND_FEAT_COLS))
    with torch.no_grad():
        out = m(x, f)
    assert out.shape == (2, 2)
    m2 = CascadeClassifier(backbone, len(HAND_FEAT_COLS), pretrained=False)
    m2.load_state_dict(m.state_dict())          # keys must match save/load


def test_vgg16_keeps_original_notebook_state_dict_keys():
    keys = CascadeClassifier("vgg16", 8, pretrained=False).state_dict().keys()
    assert any(k.startswith("feature_extractor.") for k in keys)
    assert any(k.startswith("backbone.features.") for k in keys)
    assert any(k.startswith("feat_branch.") for k in keys) and any(k.startswith("head.") for k in keys)


def test_freezing_backbone_leaves_head_trainable():
    m = CascadeClassifier("vgg16", 8, pretrained=False)
    for p in m.backbone.parameters():
        p.requires_grad = False
    assert all(p.requires_grad for p in m.head.parameters())
    assert all(p.requires_grad for p in m.feat_branch.parameters())
