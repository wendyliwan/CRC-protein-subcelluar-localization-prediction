# -*- coding: utf-8 -*-
"""Protein-level metadata reader and multi-label image Dataset."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# IMPORTANT: Assumed SEVEN BROAD categories, NOT an official labeling scheme.
# Change this mapping if your original seven biological categories are different.
CLASS_NAMES = [
    "Cytoplasm", "Endoplasmic reticulum", "Golgi apparatus",
    "Mitochondria", "Plasma membrane", "Nucleus", "Vesicle"
]
# Approximate coarse-graining; not every listed structure is literally a vesicle
# or cytoplasm subtype. Document biological limitations in research reporting.
LOCATION_TO_CLASS = {
    "Cytosol": 0, "Cytoplasmic bodies": 0,
    "Actin filaments": 0, "Intermediate filaments": 0,
    "Microtubules": 0, "Centrosome": 0, "Centriolar satellite": 0,
    "Midbody": 0, "Cytokinetic bridge": 0,
    "Mid piece": 0, "Principal piece": 0,"Mitotic spindle": 0,
    "Endoplasmic reticulum": 1,
    "Golgi apparatus": 2,
    "Mitochondria": 3,
    "Plasma membrane": 4, "Cell Junctions": 4, "Focal adhesion sites": 0,
    "Nucleoplasm": 5, "Nucleoli": 5, "Nucleoli rim": 5,
    "Nucleoli fibrillar center": 5, "Nuclear bodies": 5,
    "Nuclear speckles": 5, "Nuclear membrane": 5, "Mitotic chromosome": 5,
    "Vesicles": 6, "Endosomes": 6, "Lysosomes": 6,
    "Peroxisomes": 6, "Lipid droplets": 6
}
LOCATION_MAP = LOCATION_TO_CLASS

def load_locations(filename):
    records = {}
    with open(filename, "r", encoding="utf-8-sig") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                raise ValueError(f"location.txt line {ln}: expected 'protein<TAB>location(s)'")
            protein, raw = parts
            names = [s.strip() for s in raw.split(";") if s.strip()]
            unknown = sorted(set(names) - LOCATION_TO_CLASS.keys())
            if unknown:
                raise ValueError(
                    f"Location labels not mapped at line {ln}, protein={protein}: {unknown}. "
                    "Add explicit mapping in dataset0702.py before running."
                )
            if protein in records:
                raise ValueError(f"Duplicate location record for protein {protein}")
            vector = np.zeros(len(CLASS_NAMES), dtype=np.float32)
            for item in names:
                vector[LOCATION_TO_CLASS[item]] = 1.0
            records[protein] = {"location_names": raw, "targets": vector}
    return records

def load_protein_counts(filename):
    counts = {}
    with open(filename, "r", encoding="utf-8-sig") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            parts = re.split(r"\s+", line)
            if len(parts) != 3:
                raise ValueError(f"protein.txt line {ln}: expected protein normal_count cancer_count")
            protein, norm, cancer = parts
            if protein in counts:
                raise ValueError(f"Duplicate count record for {protein}")
            counts[protein] = (int(norm), int(cancer))
    return counts

def index_data(normal_root, cancer_root, location_file, protein_file,
               min_count=3, strict_counts=True):
    """Filter each protein with metadata normal>=3 AND cancer>=3.
    Also require actual readable-format file COUNTS >=3 per side.
    Image integrity is checked when the image is opened in __getitem__.
    """
    locations = load_locations(location_file)
    counts = load_protein_counts(protein_file)
    rows, audit = [], []
    roots = {"normal": Path(normal_root), "cancer": Path(cancer_root)}
    for root in roots.values():
        if not root.is_dir():
            raise FileNotFoundError(f"Image folder not found: {root}")
    for protein, (meta_normal, meta_cancer) in counts.items():
        listed = {}
        for condition, root in roots.items():
            folder = root / protein
            listed[condition] = sorted(
                str(p) for p in folder.rglob("*")
                if p.is_file() and p.suffix.lower() in SUFFIXES
            ) if folder.exists() else []
        actual_normal = len(listed["normal"])
        actual_cancer = len(listed["cancer"])
        status = "included"
        if protein not in locations:
            status = "missing_location"
        elif meta_normal < min_count or meta_cancer < min_count:
            status = "count_below_minimum"
        elif actual_normal < min_count or actual_cancer < min_count:
            status = "actual_images_below_minimum"
        elif strict_counts and (actual_normal != meta_normal or actual_cancer != meta_cancer):
            status = "metadata_file_count_mismatch"
        audit.append(dict(protein=protein, normal_count_metadata=meta_normal,
                          cancer_count_metadata=meta_cancer,
                          normal_files_found=actual_normal,
                          cancer_files_found=actual_cancer, status=status))
        if status != "included":
            continue
        location = locations[protein]
        for condition in ("normal", "cancer"):
            for path in listed[condition]:
                rows.append(dict(
                    path=path, protein=protein, condition=condition,
                    raw_locations=location["location_names"],
                    **{f"y{i}": int(v) for i, v in enumerate(location["targets"])}
                ))
    df = pd.DataFrame(rows)
    audit_df = pd.DataFrame(audit)
    if df.empty:
        raise ValueError(
            "No eligible images after filtering. Check metadata/image paths and "
            "whether strict_counts should be False."
        )
    return df, audit_df

def index_normal_data(normal_root, location_file, min_count=3):
    """Index NORMAL images exclusively, with a protein-level label.
    Returns image rows and a protein audit. Does not inspect cancer images.
    """
    locations = load_locations(location_file)
    root = Path(normal_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Normal tissue root missing: {root}")

    rows, audit = [], []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        protein = folder.name
        files = sorted(
            str(p) for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in SUFFIXES
        )
        if protein not in locations:
            status = "missing_location"
        elif len(files) < min_count:
            status = "normal_images_below_minimum"
        else:
            status = "included"
        audit.append({
            "protein": protein, "normal_files_found": len(files),
            "status": status
        })
        if status != "included":
            continue
        label = locations[protein]
        for path in files:
            rows.append({
                "path": path, "protein": protein, "condition": "normal",
                "raw_locations": label["location_names"],
                **{f"y{i}": int(v) for i, v in enumerate(label["targets"])}
            })
    if not rows:
        raise ValueError("No eligible NORMAL images: check paths and location labels")
    return pd.DataFrame(rows), pd.DataFrame(audit)


class CustomDataset(Dataset):
    """Compatible class name; now accepts a DataFrame (records) instead of label_dir."""
    def __init__(self, records, transform=None):
        self.records = records.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records.iloc[index]
        with Image.open(row["path"]) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        targets = torch.tensor([float(row[f"y{k}"]) for k in range(7)],
                               dtype=torch.float32)
        return image, targets
