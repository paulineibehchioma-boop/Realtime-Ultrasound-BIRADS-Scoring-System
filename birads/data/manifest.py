"""Builds one table (a row per image) out of BrEaST and BUS-BRA."""
from __future__ import annotations

import pandas as pd

from birads.config import BIRADS_MAP, Config


def build_breast_manifest(cfg: Config) -> pd.DataFrame:
    """BrEaST: images and masks sit in one folder, the labels are in an Excel file."""
    if not cfg.breast_xlsx.exists():
        raise FileNotFoundError(f"BrEaST spreadsheet not found: {cfg.breast_xlsx}")

    df = pd.read_excel(cfg.breast_xlsx)
    # 4a, 4b and 4c are all just BI-RADS 4 for us
    df["BIRADS_str"] = df["BIRADS"].astype(str).str.strip()
    df["BIRADS_4"] = df["BIRADS_str"].replace({"4a": "4", "4b": "4", "4c": "4"})
    # keep BI-RADS 2 to 5, drop 1 (normal) and anything not applicable
    df = df[df["BIRADS_4"].isin(["2", "3", "4", "5"])].copy()

    rows = []
    for _, row in df.iterrows():
        img_path = cfg.breast_dir / row["Image_filename"]
        mask_path = cfg.breast_dir / row["Mask_tumor_filename"]
        if not img_path.exists():
            continue
        rows.append({
            "image_path": str(img_path),
            "mask_path": str(mask_path) if mask_path.exists() else None,
            "birads": int(row["BIRADS_4"]),
            "label": BIRADS_MAP[int(row["BIRADS_4"])],
            "pathology": str(row["Classification"]).lower().strip(),
            "patient_id": f"breast_{row['CaseID']}",
            "source": "breast",
            "bbox": None,                      # BrEaST has no bounding boxes
        })
    return pd.DataFrame(rows)


def build_busbra_manifest(cfg: Config) -> pd.DataFrame:
    """BUS-BRA: Images/, Masks/ and bus_data.csv, which also has the lesion bounding boxes."""
    images = cfg.busbra_root / "Images"
    masks = cfg.busbra_root / "Masks"
    csv = cfg.busbra_root / "bus_data.csv"
    if not csv.exists():
        raise FileNotFoundError(f"BUS-BRA csv not found: {csv}")

    df = pd.read_csv(csv)
    rows = []
    for _, row in df.iterrows():
        birads = int(row["BIRADS"])
        if birads not in BIRADS_MAP:
            continue
        img_id = row["ID"]                                  # e.g. bus_0001-l
        img_path = images / f"{img_id}.png"
        mask_path = masks / f"{img_id.replace('bus_', 'mask_')}.png"
        if not img_path.exists():
            continue
        rows.append({
            "image_path": str(img_path),
            "mask_path": str(mask_path) if mask_path.exists() else None,
            "birads": birads,
            "label": BIRADS_MAP[birads],
            "pathology": str(row["Pathology"]).lower().strip(),
            # one patient can have a left and a right image, so we split by Case and not by image
            "patient_id": f"busbra_{row['Case']}",
            "source": "busbra",
            "bbox": row["BBOX"],
        })
    return pd.DataFrame(rows)


def build_manifest(cfg: Config) -> pd.DataFrame:
    manifest = pd.concat(
        [build_breast_manifest(cfg), build_busbra_manifest(cfg)], ignore_index=True
    )
    if manifest.empty:
        raise RuntimeError("Manifest is empty - check the dataset paths in Config / env vars.")
    return manifest
