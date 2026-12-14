import numpy as np
import pandas as pd

from birads.data.split import build_cascade_labels, patient_level_split


def _fake_manifest(n_patients=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_patients):
        birads = int(rng.choice([2, 3, 4, 5], p=[0.25, 0.25, 0.4, 0.1]))
        for k in range(int(rng.integers(1, 4))):           # several images per patient
            rows.append({"image_path": f"img_{i}_{k}.png", "patient_id": f"p{i}",
                         "birads": birads, "label": {2: 0, 3: 1, 4: 2, 5: 3}[birads]})
    return pd.DataFrame(rows)


def test_no_patient_leakage_and_all_images_kept():
    m = _fake_manifest()
    tr, va, te = patient_level_split(m, seed=42)
    sets = [set(d["patient_id"]) for d in (tr, va, te)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(tr) + len(va) + len(te) == len(m)


def test_split_is_roughly_70_15_15_and_deterministic():
    m = _fake_manifest()
    tr, va, te = patient_level_split(m, seed=42)
    n_pat = m["patient_id"].nunique()
    assert abs(tr["patient_id"].nunique() / n_pat - 0.70) < 0.03
    assert abs(va["patient_id"].nunique() / n_pat - 0.15) < 0.03
    tr2, va2, te2 = patient_level_split(m, seed=42)
    assert tr["image_path"].tolist() == tr2["image_path"].tolist()
    assert te["image_path"].tolist() == te2["image_path"].tolist()


def test_cascade_labels():
    df = pd.DataFrame({"label": [0, 1, 2, 3]})           # BI-RADS 2,3,4,5
    out = build_cascade_labels(df)
    assert out["binary_label"].tolist() == [0, 0, 1, 1]  # benign, benign, malignant, malignant
    assert out["sub_label"].tolist() == [0, 1, 0, 1]
