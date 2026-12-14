import cv2
import numpy as np
import pandas as pd

from birads.config import HAND_FEAT_COLS
from birads.data.imaging import apply_clahe, crop_to_bbox, zero_background
from birads.features.morphology import compute_norm_stats, extract_features_from_mask, normalise_features


def _disc_mask(h=200, w=300, r=40, center=(150, 100)):
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, center, r, 255, -1)
    return m


def test_circle_features_look_like_a_circle():
    mask = _disc_mask()
    img = np.full((200, 300, 3), 120, np.uint8)
    f = extract_features_from_mask(img, mask)
    assert set(f) == set(HAND_FEAT_COLS)
    assert 0.9 < f["width_height_ratio"] < 1.1
    assert f["circularity"] > 0.85
    assert f["solidity"] > 0.98
    assert f["margin_roughness"] < 0.05
    assert abs(f["echo_mean"] - 120) < 1
    assert 0.07 < f["lesion_area_ratio"] < 0.09          # pi*40^2 / (200*300) = 0.084


def test_empty_mask_gives_nan_features():
    f = extract_features_from_mask(np.zeros((50, 50, 3), np.uint8), np.zeros((50, 50), np.uint8))
    assert all(np.isnan(v) for v in f.values())


def test_crop_to_bbox_margin_and_fallbacks():
    img = np.zeros((100, 200, 3), np.uint8)
    crop = crop_to_bbox(img, "(50, 40, 20, 20)", margin=0.25)     # margin = 5 px
    assert crop.shape[:2] == (30, 30)
    assert crop_to_bbox(img, "not a bbox").shape == img.shape     # invalid -> whole image
    assert crop_to_bbox(img, "(0, 0, 4, 4)", margin=0.0).shape == img.shape   # too small -> whole image


def test_zero_background_keeps_only_dilated_lesion():
    img = np.full((60, 60, 3), 200, np.uint8)
    mask = np.zeros((60, 60), np.uint8)
    mask[25:35, 25:35] = 1
    out = zero_background(img, mask, dilate_kernel=9)
    assert out[30, 30].tolist() == [200, 200, 200]      # inside lesion: kept
    assert out[22, 30].tolist() == [200, 200, 200]      # inside the dilation margin: kept
    assert out[5, 5].tolist() == [0, 0, 0]              # far background: zeroed
    assert (img == 200).all()                           # input not modified in place


def test_clahe_preserves_shape_and_dtype():
    img = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    out = apply_clahe(img)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_normalisation_uses_train_stats_and_zero_fills_nan_on_raw_scale():
    train = pd.DataFrame(np.random.default_rng(0).normal(5, 2, (100, 8)), columns=HAND_FEAT_COLS)
    means, stds = compute_norm_stats(train)
    z = normalise_features(train, means, stds)
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.1
    nan_row = train.iloc[[0]].copy()
    nan_row.iloc[0, 0] = np.nan
    z2 = normalise_features(nan_row, means, stds)
    assert z2[0, 0] == np.float32((0.0 - means.iloc[0]) / stds.iloc[0])   # legacy behaviour
