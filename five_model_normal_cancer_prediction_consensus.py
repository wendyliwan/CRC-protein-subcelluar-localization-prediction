# -*- coding: utf-8 -*-
"""
Five-model Normal-versus-Cancer SwinV2 localization screening.

Changes from the CR_location version:
- No CR_location.txt and no external Normal localization labels.
- Each of five checkpoints predicts BOTH the Normal and Cancer folders.
- For each model, compare its own protein-level Normal/Cancer probabilities,
  applying the same model-specific validated class thresholds to both conditions.
- Save localization gains, losses, distances, and strict five-model consensus.
- Recompute exploratory cross-protein random-distance comparisons from these new
  model predictions (never reuse distances from an earlier run).
IMPORTANT: Random cross-protein comparisons are NOT a valid no-relocalization
null hypothesis. Their FDR is exploratory, not proof of significant relocalization.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import Swinv2ForImageClassification
from statsmodels.stats.multitest import multipletests

# ======================== USER SETTINGS ========================
NORMAL_DIR = Path(r"E:\normal")
CANCER_DIR = Path(r"E:\cancer")
MODEL_ROOT = Path(
    r"D:\PythonProject学长\swinv2_feature_dimensions_adaptive_threshold_search"
    r"\feature_dim_512"
)
LOCAL_MODEL_DIR = Path(r"D:\PythonProject学长\swinv2-tiny-patch4-window8-256")
OUTPUT_DIR = MODEL_ROOT / "five_model_normal_cancer_prediction_consensus"

MODEL_SPECS = [
    {"name": "fold_1_micro_f1", "selection": "protein_f1_micro",
     "path": MODEL_ROOT / "fold_1" / "best_protein_f1_micro1.pth"},
    {"name": "fold_2_micro_f1", "selection": "protein_f1_micro",
     "path": MODEL_ROOT / "fold_2" / "best_protein_f1_micro2.pth"},
    {"name": "fold_3_micro_f1", "selection": "protein_f1_micro",
     "path": MODEL_ROOT / "fold_3" / "best_protein_f1_micro3.pth"},
    {"name": "fold_4_micro_f1", "selection": "protein_f1_micro",
     "path": MODEL_ROOT / "fold_4" / "best_protein_f1_micro4.pth"},
    {"name": "final_macro_f1", "selection": "protein_f1_macro",
     "path": MODEL_ROOT / "final_best_protein_f1_macro_model.pth"},
]
# Optional OOF threshold sources; checkpoint class_thresholds take precedence.
OOF_THRESHOLD_FILES = {
    "protein_f1_micro": MODEL_ROOT / "validation_threshold_search"
    / "protein_f1_micro" / "selected_thresholds.csv",
    "protein_f1_macro": MODEL_ROOT / "validation_threshold_search"
    / "protein_f1_macro" / "selected_thresholds.csv",
}
CLASS_NAMES = [
    "Cytoplasm", "Endoplasmic reticulum", "Golgi apparatus",
    "Mitochondria", "Plasma membrane", "Nucleus", "Vesicle",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

# At least 3 valid images per condition for each included protein.
MIN_IMAGES_PER_CONDITION = 3
BATCH_SIZE = 4                   # conservative for RTX 4060 Ti 8 GB at 512 px
NUM_WORKERS = 0                  # robust Windows default
USE_AMP = True
PIN_MEMORY = True
REQUIRE_ALL_FIVE_MODELS = True
# Not silently guessing class thresholds: explicitly opt in if needed.
ALLOW_FALLBACK_THRESHOLD = False
FALLBACK_THRESHOLD = 0.5
RANDOM_PERMUTATIONS = 5000
RANDOM_SEED = 2026
RANDOM_FDR_ALPHA = 0.05
# Choose "greater" for observed distance above cross-protein random distance,
# or "two-sided" for unusual in either direction. These are exploratory only.
DISTANCE_SIGNIFICANCE_MODE = "greater"
SAVE_IMAGE_LEVEL_PREDICTIONS = True
# =================================================================

ImageFile.LOAD_TRUNCATED_IMAGES = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def protein_key(value: Any) -> str:
    return str(value).strip().upper()


def to_jsonable(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def load_checkpoint(path: Path) -> dict:
    # Only load checkpoint files you trained or otherwise trust.
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # Old torch versions without weights_only support.
        obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict):
        raise TypeError(f"Unexpected checkpoint type: {path}")
    return obj


def extract_state_dict(checkpoint: dict):
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    if not isinstance(state, dict):
        raise TypeError("Checkpoint does not contain a state_dict.")
    return {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}


def read_threshold_csv(path: Path, names: list[str]):
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    low = {str(c).lower(): c for c in df.columns}
    ccol = next((low[c] for c in ("class", "class_name", "label", "category")
                 if c in low), None)
    tcol = next((low[c] for c in ("selected_threshold", "threshold",
                  "best_threshold", "optimal_threshold", "chosen_threshold")
                 if c in low), None)
    if not ccol or not tcol:
        return None
    lookup = {str(row[ccol]).lower().strip(): float(row[tcol])
              for _, row in df.iterrows() if pd.notna(row[tcol])}
    if all(c.lower() in lookup for c in names):
        return np.array([lookup[c.lower()] for c in names], dtype=float)
    return None


def class_thresholds(checkpoint: dict, ck_classes: list[str],
                     selection: str, model_name: str):
    # Keep native checkpoint class order here, reorder only during inference.
    def convert(val):
        if isinstance(val, dict):
            m = {str(k).strip().lower(): float(v) for k, v in val.items()}
            if all(x.lower() in m for x in ck_classes):
                return np.array([m[x.lower()] for x in ck_classes])
            if all(str(i) in val for i in range(7)):
                return np.array([float(val[str(i)]) for i in range(7)])
            return None
        a = np.asarray(val, dtype=float).reshape(-1)
        return a if len(a) == 7 else None

    for key in ("class_thresholds", "class_thresholds_val"):
        if checkpoint.get(key) is not None:
            a = convert(checkpoint[key])
            if a is not None:
                return validate_thresholds(a, model_name), f"checkpoint.{key}"
    csv_path = OOF_THRESHOLD_FILES.get(selection)
    if csv_path is not None:
        a = read_threshold_csv(csv_path, ck_classes)
        if a is not None:
            return validate_thresholds(a, model_name), str(csv_path)
    if not ALLOW_FALLBACK_THRESHOLD:
        raise RuntimeError(
            f"{model_name}: no usable 7-class thresholds. "
            "Set ALLOW_FALLBACK_THRESHOLD=True to explicitly permit scalar fallback."
        )
    scalar = float(checkpoint.get("threshold", FALLBACK_THRESHOLD))
    warnings.warn(f"{model_name}: scalar threshold fallback {scalar}")
    return validate_thresholds(np.full(7, scalar), model_name), "explicit_scalar_fallback"


def validate_thresholds(thresholds, model_name):
    arr = np.asarray(thresholds, dtype=float)
    if arr.shape != (7,) or not np.isfinite(arr).all() or (arr < 0).any() or (arr > 1).any():
        raise ValueError(f"{model_name}: invalid class thresholds: {arr}")
    return arr


def read_model_config(ckpt: dict, model_name: str):
    for required in ("image_size", "feature_dim", "mean", "std", "classes"):
        if required not in ckpt:
            raise KeyError(f"{model_name} checkpoint lacks {required}")
    classes = [str(c) for c in ckpt["classes"]]
    if len(classes) != 7 or set(x.lower() for x in classes) != set(x.lower() for x in CLASS_NAMES):
        raise ValueError(f"{model_name} class labels incompatible with {CLASS_NAMES}: {classes}")
    params = ckpt.get("params", {}) or {}
    cfg = {
        "classes": classes,
        "image_size": int(ckpt["image_size"]),
        "feature_dim": int(ckpt["feature_dim"]),
        "mean": tuple(map(float, ckpt["mean"])),
        "std": tuple(map(float, ckpt["std"])),
        "dropout": float(params.get("dropout", ckpt.get("dropout", 0.3))),
        "protein_agg": str(ckpt.get("protein_agg", params.get("protein_agg", "mix"))).lower(),
        "pool_w": float(ckpt.get("pool_w", params.get("pool_w", 0.5))),
    }
    if cfg["feature_dim"] != 512:
        raise ValueError(f"{model_name}: expected feature_dim=512, got {cfg['feature_dim']}")
    if cfg["image_size"] <= 0 or len(cfg["mean"]) != 3 or len(cfg["std"]) != 3:
        raise ValueError(f"{model_name}: invalid image preprocessing metadata")
    if any(x <= 0 for x in cfg["std"]):
        raise ValueError(f"{model_name}: invalid std")
    if cfg["protein_agg"] not in ("mean", "max", "top2", "mix"):
        raise ValueError(f"{model_name}: invalid protein pooling")
    if not 0 <= cfg["pool_w"] <= 1:
        raise ValueError(f"{model_name}: invalid pooling weight")
    return cfg


def make_model(ckpt: dict, cfg: dict, model_name: str):
    if not (LOCAL_MODEL_DIR / "config.json").is_file():
        raise FileNotFoundError(f"SwinV2 local config not found: {LOCAL_MODEL_DIR}")
    model = Swinv2ForImageClassification.from_pretrained(
        str(LOCAL_MODEL_DIR), local_files_only=True,
        num_labels=7, problem_type="multi_label_classification",
        ignore_mismatched_sizes=True,
        id2label={i: c for i, c in enumerate(cfg["classes"])},
        label2id={c: i for i, c in enumerate(cfg["classes"])},
    )
    din = model.classifier.in_features
    d = cfg["feature_dim"]
    model.classifier = nn.Sequential(
        nn.Linear(din, d), nn.LayerNorm(d), nn.GELU(),
        nn.Dropout(cfg["dropout"]), nn.Linear(d, 7)
    )
    model.config.feature_dim = d
    try:
        model.load_state_dict(extract_state_dict(ckpt), strict=True)
    except RuntimeError as exc:
        raise RuntimeError(f"{model_name} checkpoint does not match classifier structure: {exc}") from exc
    model.to(DEVICE).eval()
    return model


def scan_dir(root: Path, condition: str):
    if not root.is_dir():
        raise FileNotFoundError(f"{condition} root missing: {root}")
    mapping, invalid = {}, []
    for folder in sorted(root.iterdir(), key=lambda x: x.name.lower()):
        if not folder.is_dir():
            continue
        prot = protein_key(folder.name)
        if prot in mapping:
            raise ValueError(f"Duplicate {condition} protein after case normalization: {prot}")
        valid_paths = []
        for path in sorted(folder.rglob("*"), key=lambda x: str(x).lower()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
                valid_paths.append(path)
            except Exception as exc:
                invalid.append({"protein": prot, "condition": condition,
                                "image_path": str(path), "error": str(exc)})
        mapping[prot] = valid_paths
    return mapping, invalid


def build_paired_records():
    normal, invalid_n = scan_dir(NORMAL_DIR, "Normal")
    cancer, invalid_c = scan_dir(CANCER_DIR, "Cancer")
    invalid_df = pd.DataFrame(invalid_n + invalid_c,
                              columns=["protein","condition","image_path","error"])
    invalid_df.to_csv(OUTPUT_DIR / "invalid_image_audit.csv",
                      index=False, encoding="utf-8-sig")

    eligible, audit = [], []
    for prot in sorted(set(normal) | set(cancer)):
        nn, nc = len(normal.get(prot, [])), len(cancer.get(prot, []))
        use = nn >= MIN_IMAGES_PER_CONDITION and nc >= MIN_IMAGES_PER_CONDITION
        if use:
            eligible.append(prot)
        status = ("included" if use else
                  "missing_normal" if nn == 0 else
                  "missing_cancer" if nc == 0 else
                  "insufficient_images")
        audit.append({"protein": prot, "n_normal_images": nn,
                      "n_cancer_images": nc, "included": use, "status": status})
    pd.DataFrame(audit).to_csv(OUTPUT_DIR / "normal_cancer_image_pairing_audit.csv",
                               index=False, encoding="utf-8-sig")
    if not eligible:
        raise RuntimeError(
            f"No proteins have >= {MIN_IMAGES_PER_CONDITION} readable images in both directories."
        )
    records = []
    for protein in eligible:
        for condition, source in (("Normal", normal), ("Cancer", cancer)):
            for path in source[protein]:
                records.append({"protein": protein, "condition": condition,
                                "image_path": path})
    n = sum(r["condition"] == "Normal" for r in records)
    print(f"Eligible paired proteins: {len(eligible)} | Normal images: {n}"
          f" | Cancer images: {len(records)-n}")
    return records, eligible


class ImageDataset(Dataset):
    def __init__(self, records, image_size, mean, std):
        self.records = records
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    def __len__(self):
        return len(self.records)
    def __getitem__(self, index):
        row = self.records[index]
        with Image.open(row["image_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, row["protein"], row["condition"], str(row["image_path"])


def aggregate_probs(arr: np.ndarray, method: str, weight: float):
    if method == "mean":
        return arr.mean(axis=0)
    if method == "max":
        return arr.max(axis=0)
    if method == "top2":
        return np.sort(arr, axis=0)[-min(2,len(arr)):].mean(axis=0)
    return weight * arr.mean(axis=0) + (1-weight) * arr.max(axis=0)


def infer_model(spec: dict, records: list[dict]):
    name = spec["name"]
    path = Path(spec["path"])
    if not path.is_file():
        raise FileNotFoundError(f"{name} checkpoint not found: {path}")
    print(f"\n{'='*72}\n{name} | {path}\n{'='*72}")
    ckpt = load_checkpoint(path)
    cfg = read_model_config(ckpt, name)
    thresholds_native, th_source = class_thresholds(
        ckpt, cfg["classes"], spec["selection"], name
    )
    class_map = {x.lower(): i for i,x in enumerate(cfg["classes"])}
    reorder = [class_map[x.lower()] for x in CLASS_NAMES]
    thresholds = thresholds_native[reorder]
    model = make_model(ckpt, cfg, name)
    ds = ImageDataset(records, cfg["image_size"], cfg["mean"], cfg["std"])
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS,
                        pin_memory=(PIN_MEMORY and DEVICE.type=="cuda"))
    image_rows = []
    with torch.inference_mode():
        for images, proteins, conditions, paths in tqdm(loader, desc=f"Inference {name}"):
            images = images.to(DEVICE, non_blocking=(DEVICE.type=="cuda"))
            if USE_AMP and DEVICE.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(pixel_values=images).logits
            else:
                logits = model(pixel_values=images).logits
            probs = torch.sigmoid(logits.float()).cpu().numpy()[:,reorder]
            for protein, condition, path, vector in zip(proteins, conditions, paths, probs):
                row = {"model": name, "protein": protein_key(protein),
                       "condition": condition, "image_path": path}
                for j in range(7):
                    row[f"prob_{j}"] = float(vector[j])
                image_rows.append(row)
    del model, loader, ds, ckpt
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    image_df = pd.DataFrame(image_rows)
    per_model = OUTPUT_DIR / "per_model" / name
    per_model.mkdir(parents=True, exist_ok=True)
    if SAVE_IMAGE_LEVEL_PREDICTIONS:
        image_df.to_csv(per_model / "normal_cancer_image_level_probabilities.csv",
                        index=False, encoding="utf-8-sig")
    group_rows = []
    for (protein, condition), group in image_df.groupby(["protein","condition"], sort=True):
        arr = group[[f"prob_{i}" for i in range(7)]].to_numpy(dtype=float)
        vector = aggregate_probs(arr, cfg["protein_agg"], cfg["pool_w"])
        row = {"model":name, "protein":protein,"condition":condition,
               "n_images":len(group)}
        for i,c in enumerate(CLASS_NAMES):
            row[f"prob_{i}_{c}"] = float(vector[i])
            row[f"pred_{i}_{c}"] = int(vector[i]>=thresholds[i])
        group_rows.append(row)
    proteins_df = pd.DataFrame(group_rows)
    proteins_df.to_csv(per_model / "normal_cancer_protein_level_predictions.csv",
                       index=False, encoding="utf-8-sig")

    by = {(r["protein"],r["condition"]): r for _,r in proteins_df.iterrows()}
    compared = []
    for protein in sorted(set(proteins_df["protein"])):
        nrow = by.get((protein,"Normal"))
        crow = by.get((protein,"Cancer"))
        if nrow is None or crow is None:
            raise RuntimeError(f"{name}: missing Normal/Cancer prediction for {protein}")
        pn = np.array([nrow[f"prob_{i}_{c}"] for i,c in enumerate(CLASS_NAMES)],float)
        pc = np.array([crow[f"prob_{i}_{c}"] for i,c in enumerate(CLASS_NAMES)],float)
        bn,bc = pn>=thresholds,pc>=thresholds
        gain = (~bn)&bc
        loss = bn&(~bc)
        diff = bn!=bc
        row = {"model":name,"protein":protein,
               "n_images_Normal":int(nrow["n_images"]),
               "n_images_Cancer":int(crow["n_images"]),
               "normal_cancer_euclidean_distance":float(np.linalg.norm(pc-pn)),
               "changed_any_class":bool(diff.any()),
               "n_changed_classes":int(diff.sum()),
               "changed_classes":";".join(c for i,c in enumerate(CLASS_NAMES) if diff[i]),
               "gained_classes":";".join(c for i,c in enumerate(CLASS_NAMES) if gain[i]),
               "lost_classes":";".join(c for i,c in enumerate(CLASS_NAMES) if loss[i])}
        for i,c in enumerate(CLASS_NAMES):
            row[f"Normal_prob_{c}"]=float(pn[i])
            row[f"Cancer_prob_{c}"]=float(pc[i])
            row[f"threshold_{c}"]=float(thresholds[i])
            row[f"Normal_pred_{c}"]=int(bn[i])
            row[f"Cancer_pred_{c}"]=int(bc[i])
            row[f"changed_{c}"]=int(diff[i])
            row[f"gain_{c}"]=int(gain[i])
            row[f"loss_{c}"]=int(loss[i])
        compared.append(row)
    change_df=pd.DataFrame(compared)
    change_df.to_csv(per_model / "protein_localization_changes_normal_vs_cancer.csv",
                     index=False, encoding="utf-8-sig")
    pd.DataFrame({"class_name":CLASS_NAMES, "threshold":thresholds,
                  "threshold_source":th_source}).to_csv(
                      per_model / "applied_class_thresholds.csv",
                      index=False,encoding="utf-8-sig")
    meta={"name":name,"checkpoint":str(path),"normal_dir":str(NORMAL_DIR),
          "cancer_dir":str(CANCER_DIR),"image_size":cfg["image_size"],
          "feature_dim":cfg["feature_dim"],"mean":cfg["mean"],"std":cfg["std"],
          "pooling":cfg["protein_agg"],"pool_w":cfg["pool_w"],
          "threshold_source":th_source,
          "class_thresholds":dict(zip(CLASS_NAMES, map(float,thresholds))),
          "n_proteins_compared":len(change_df),
          "n_changed_proteins":int(change_df.changed_any_class.sum())}
    (per_model / "model_run_config.json").write_text(
        json.dumps(meta,indent=2,ensure_ascii=False,default=to_jsonable),encoding="utf-8")
    print(f"{name}: {len(change_df)} paired proteins, "
          f"{int(change_df.changed_any_class.sum())} changed")
    return change_df, meta


def five_model_consensus(model_data: list[tuple[dict,pd.DataFrame]]):
    models = [spec["name"] for spec,df in model_data]
    by_model = {spec["name"]:df.set_index("protein") for spec,df in model_data}
    proteins = sorted(set.intersection(*[set(df.index) for df in by_model.values()]))
    if not proteins:
        raise RuntimeError("No proteins common to all model prediction results")
    rows=[]
    for protein in proteins:
        records = {m:by_model[m].loc[protein] for m in models}
        all_changed = all(bool(rec["changed_any_class"]) for rec in records.values())
        common_change = [c for c in CLASS_NAMES
                         if all(int(rec[f"changed_{c}"])==1 for rec in records.values())]
        common_gain = [c for c in CLASS_NAMES
                       if all(int(rec[f"gain_{c}"])==1 for rec in records.values())]
        common_loss = [c for c in CLASS_NAMES
                       if all(int(rec[f"loss_{c}"])==1 for rec in records.values())]
        distances = [float(records[m]["normal_cancer_euclidean_distance"]) for m in models]
        row={"protein":protein,
             "changed_in_all_5_models":all_changed,
             "has_common_changed_class_all5":bool(common_change),
             "has_common_directional_shift_all5":bool(common_gain or common_loss),
             "classes_changed_in_all_5_models":";".join(common_change),
             "classes_gained_in_all_5_models":";".join(common_gain),
             "classes_lost_in_all_5_models":";".join(common_loss),
             "mean_model_distance":float(np.mean(distances)),
             "sd_model_distance":float(np.std(distances,ddof=1))}
        for m in models:
            row[f"changed_{m}"]=bool(records[m]["changed_any_class"])
            row[f"distance_{m}"]=float(records[m]["normal_cancer_euclidean_distance"])
            row[f"gains_{m}"]=records[m]["gained_classes"]
            row[f"losses_{m}"]=records[m]["lost_classes"]
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR/"five_model_change_membership_all_proteins.csv",
              index=False,encoding="utf-8-sig")
    robust=df[df["has_common_directional_shift_all5"]].copy()
    robust.to_csv(OUTPUT_DIR/"model_robust_changed_proteins_all5.csv",
                  index=False,encoding="utf-8-sig")
    pd.DataFrame(
        [{"model":spec["name"],"n_paired_proteins":len(d),
          "n_changed_proteins":int(d.changed_any_class.sum())}
         for spec,d in model_data]+[
             {"model":"strict_common_directional_5",
              "n_paired_proteins":len(proteins),"n_changed_proteins":len(robust)}
         ]).to_csv(OUTPUT_DIR/"five_model_set_counts.csv",
                   index=False,encoding="utf-8-sig")
    return df, robust


def paired_ensemble_probabilities(model_data):
    # Average per-protein continuous probabilities across five models, never
    # mix Normal reference labels with Cancer predictions.
    model_tables=[]
    for spec,df in model_data:
        rows=[]
        for _,r in df.iterrows():
            for cond in ("Normal","Cancer"):
                row={"protein":r["protein"],"condition":cond,"model":spec["name"]}
                for c in CLASS_NAMES:
                    row[c]=float(r[f"{cond}_prob_{c}"])
                rows.append(row)
        model_tables.append(pd.DataFrame(rows))
    combined=pd.concat(model_tables,ignore_index=True)
    expected=len(model_data)
    groups=combined.groupby(["protein","condition"])
    if not (groups.size()==expected).all():
        raise RuntimeError("Some protein-condition groups do not have all models")
    averaged=groups[CLASS_NAMES].mean().reset_index()
    averaged.to_csv(OUTPUT_DIR/"five_model_ensemble_condition_probabilities.csv",
                    index=False,encoding="utf-8-sig")
    normal=averaged[averaged.condition=="Normal"].set_index("protein")
    cancer=averaged[averaged.condition=="Cancer"].set_index("protein")
    names=sorted(set(normal.index)&set(cancer.index))
    n=normal.loc[names,CLASS_NAMES].to_numpy(dtype=float)
    c=cancer.loc[names,CLASS_NAMES].to_numpy(dtype=float)
    return names,n,c


def exploratory_random_distances(names, normal, cancer):
    """
    Cross-protein random pairing measures how protein identity affects distances.
    This distribution does NOT represent the no-condition-effect null hypothesis.
    Do not claim cancer-specific statistical differential localization from p/FDR.
    """
    n=len(names)
    if n<3:
        raise ValueError("Need >=3 proteins for random comparisons")
    obs=np.linalg.norm(cancer-normal,axis=1)
    rng=np.random.default_rng(RANDOM_SEED)
    null=np.empty((RANDOM_PERMUTATIONS,n),dtype=np.float32)
    base=np.arange(n)
    for j in tqdm(range(RANDOM_PERMUTATIONS),desc="Exploratory random pairing"):
        for _ in range(10000):
            ix=rng.permutation(n)
            if np.all(ix!=base):
                break
        else:
            raise RuntimeError("Cannot find derangement")
        null[j]=np.linalg.norm(normal-cancer[ix],axis=1)
    med=np.median(null,axis=0)
    deviation=np.abs(obs-med)
    p2=(1+(np.abs(null-med[None,:])>=deviation).sum(axis=0))/(RANDOM_PERMUTATIONS+1)
    pg=(1+(null>=obs[None,:]).sum(axis=0))/(RANDOM_PERMUTATIONS+1)
    pl=(1+(null<=obs[None,:]).sum(axis=0))/(RANDOM_PERMUTATIONS+1)
    fdr2=multipletests(p2,method="fdr_bh")[1]
    fdrg=multipletests(pg,method="fdr_bh")[1]
    fdrl=multipletests(pl,method="fdr_bh")[1]
    mode=DISTANCE_SIGNIFICANCE_MODE
    if mode not in ("two-sided","greater"):
        raise ValueError("DISTANCE_SIGNIFICANCE_MODE must be two-sided or greater")
    selected_fdr=fdrg if mode=="greater" else fdr2
    selected_p=pg if mode=="greater" else p2
    out=pd.DataFrame({
        "protein":names,"observed_distance":obs,
        "random_null_median":med,"random_null_mean":null.mean(0),
        "random_null_q025":np.quantile(null,.025,axis=0),
        "random_null_q975":np.quantile(null,.975,axis=0),
        "difference_from_null_median":obs-med,
        "direction":np.where(obs>med,"above_random_median",
                     np.where(obs<med,"below_random_median","equal_to_random_median")),
        "permutation_p_two_sided":p2,"permutation_fdr_two_sided":fdr2,
        "permutation_p_greater":pg,"permutation_fdr_greater":fdrg,
        "permutation_p_less":pl,"permutation_fdr_less":fdrl,
        "distance_significance_p":selected_p,
        "distance_significance_fdr":selected_fdr,
        "distance_significant_exploratory":selected_fdr<RANDOM_FDR_ALPHA,
        "n_random_permutations":RANDOM_PERMUTATIONS,
        "warning":"Cross-protein pairing is not a no-relocalization null.",
    })
    out.to_csv(OUTPUT_DIR/"random_distance_permutation_results.csv",
               index=False,encoding="utf-8-sig")
    out[out.distance_significant_exploratory].to_csv(
        OUTPUT_DIR/"random_significant_proteins_EXPLORATORY.csv",
        index=False,encoding="utf-8-sig")
    return out


def main():
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    print("Device:", DEVICE)
    print("Normal:",NORMAL_DIR,"Cancer:",CANCER_DIR)
    print("No CR_location.txt reference labels are used.")
    if len(MODEL_SPECS)!=5:
        raise ValueError("Exactly five checkpoints required")
    records, eligible = build_paired_records()
    results=[]
    for spec in MODEL_SPECS:
        change_df,meta=infer_model(spec,records)
        results.append((spec,change_df))
    membership, robust = five_model_consensus(results)
    names,normal,cancer=paired_ensemble_probabilities(results)
    random_df=exploratory_random_distances(names,normal,cancer)
    summary=membership.merge(random_df,on="protein",how="left")
    summary["in_strict_consensus"]=summary["has_common_directional_shift_all5"]
    summary["in_exploratory_random_set"]=summary["distance_significant_exploratory"].fillna(False)
    summary["in_final_exploratory_intersection"]=(
        summary["in_strict_consensus"]&summary["in_exploratory_random_set"]
    )
    summary.to_csv(OUTPUT_DIR/"five_model_consensus_with_distance_statistics.csv",
                   index=False,encoding="utf-8-sig")
    final=summary[summary.in_final_exploratory_intersection].copy()
    final.sort_values(["distance_significance_fdr","observed_distance"],
                      ascending=[True,False],inplace=True)
    final.to_csv(OUTPUT_DIR/"FINAL_candidate_proteins_intersection_EXPLORATORY.csv",
                 index=False,encoding="utf-8-sig")
    metadata={
        "normal_dir":str(NORMAL_DIR),"cancer_dir":str(CANCER_DIR),
        "no_cr_location_used":True,"normal_and_cancer_both_inferred":True,
        "n_paired_proteins":len(eligible),"n_images_total":len(records),
        "n_normal_images":sum(r["condition"]=="Normal" for r in records),
        "n_cancer_images":sum(r["condition"]=="Cancer" for r in records),
        "n_five_model_strict_directional_consensus":len(robust),
        "n_exploratory_random_significant":int(random_df.distance_significant_exploratory.sum()),
        "n_final_exploratory_intersection":len(final),
        "distance_null_warning":"Cross-protein random pairs are not a valid no-relocalization null; this is exploratory.",
        "models":[{"name":spec["name"],"checkpoint":str(spec["path"])}
                  for spec in MODEL_SPECS],
        "random_permutations":RANDOM_PERMUTATIONS,
        "distance_significance_mode":DISTANCE_SIGNIFICANCE_MODE,
        "model_aggregation":"each checkpoint's saved pooling applied independently to both conditions",
        "ensemble_distance":"Euclidean distance between mean-of-five Normal vs Cancer probability vectors",
        "five_model_consensus":"same gain or loss class shared by all five models"
    }
    (OUTPUT_DIR/"analysis_summary.json").write_text(
        json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    print("\n======= FINISHED =======")
    print("Paired proteins:",len(eligible))
    print("Strict five-model directional consensus:",len(robust))
    print("Exploratory random significant:",int(random_df.distance_significant_exploratory.sum()))
    print("Exploratory intersection:",len(final))
    print("Output:",OUTPUT_DIR)


if __name__=="__main__":
    main()
