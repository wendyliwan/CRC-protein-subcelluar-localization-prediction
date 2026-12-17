        # -*- coding: utf-8 -*-
"""
Seven-class (MULTI-LABEL) protein localization from NORMAL images only.
The class mapping is explicitly defined in dataset0702.py; edit it if needed.
Read README_使用说明.txt before training.

Run from the directory containing main.py, dataset0702.py, FLOSS.py.
"""
import json
import time
from contextlib import nullcontext
import random
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, multilabel_confusion_matrix, roc_curve
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import Swinv2ForImageClassification, get_cosine_schedule_with_warmup

from dataset0702 import (CustomDataset, CLASS_NAMES, LOCATION_TO_CLASS,
                         index_normal_data)
from FLOSS import MultiLabelFocalLoss
from metrics_extra import (summary_metrics, per_class_metrics,
                           aggregate_proteins, bootstrap_cluster_ci)
from threshold_search import (
    make_threshold_grid,
    search_class_thresholds,
    save_threshold_sweep,
    threshold_vector_from_table,
)

# ==================== CHANGE PATHS IF NEEDED ====================
NORMAL_ROOT = Path(r"E:\normal")
META_DIR = Path(r"D:\PythonProject学长")  # location.txt, protein.txt
LOCATION_FILE = META_DIR / "CR_location.txt"
LOCAL_MODEL_DIR = Path(r"D:\PythonProject学长\swinv2-tiny-patch4-window8-256")
OUTPUT_DIR = Path(r"D:\PythonProject学长\swinv2_four_metric_selection_results")
# Optional previously saved fold assignment for the newly generated NORMAL-only train split.
SOURCE_FOLD_CSV = None
VERIFY_IMAGE_FILES = True
BOOTSTRAP_REPS = 300
BOOTSTRAP_SEED = 2026

# Set to "AARS2" to process this single protein only (NOT suitable for CV).
# None = use ALL NORMAL proteins with at least 3 actual images.
ONLY_PROTEIN = None

MIN_IMAGES_PER_PROTEIN = 2

SEED = 42
TEST_FRACTION = 0.20
N_FOLDS = 5
IMAGE_SIZE = 256  # Fixed for all experiments
FEATURE_DIM = 256  # Feature projection width: 128 / 256 / 512
BATCH_SIZE = 16               # Physical microbatch size
ACCUMULATION_STEPS = 1        # Effective batch size = BATCH_SIZE * ACCUMULATION_STEPS
NUM_WORKERS = 2              # Windows: use 0 if multiprocessing fails
USE_AMP = True
REQUIRE_CUDA = True
USE_TF32 = True
MAX_EPOCHS = 60
# Early Stopping is DISABLED: every fold runs all MAX_EPOCHS epochs.
WARMUP_RATIO = 0.10
PRED_THRESHOLD = 0.5  # Default / fallback; final predictions use per-class CV thresholds
THRESHOLD_MIN = 0.30
THRESHOLD_MAX = 0.80
THRESHOLD_STEP = 0.1
THRESHOLD_REQUIRE_SPECIFICITY = True  # Also require specificity > 0, when feasible
# One fixed hyperparameter set; no search.
# Exactly five independent trainings, one per GroupKFold split.
ADAMW_LR = 2e-5
ADAMW_WEIGHT_DECAY = 0.01
ADAMW_BETAS = (0.9, 0.999)
DROPOUT = 0.30
FOCAL_GAMMA = 2.0
MAX_POS_WEIGHT = 5.0
# Anti-overfitting settings; keep identical across folds.
USE_AUGMENT = True
USE_PROTEIN_EARLY_STOP = True
FIXED_PARAMS = dict(lr=ADAMW_LR, weight_decay=ADAMW_WEIGHT_DECAY,
                    dropout=DROPOUT, gamma=FOCAL_GAMMA)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def paths_ok():
    if not (LOCAL_MODEL_DIR / "config.json").is_file():
        raise FileNotFoundError("Local model missing config.json: " + str(LOCAL_MODEL_DIR))
    if not any((LOCAL_MODEL_DIR / n).exists() for n in (
        "model.safetensors", "pytorch_model.bin",
        "model.safetensors.index.json", "pytorch_model.bin.index.json"
    )):
        raise FileNotFoundError("Missing local SwinV2 weights: " + str(LOCAL_MODEL_DIR))
    if not LOCATION_FILE.is_file():
        raise FileNotFoundError(f"Missing input file location.txt: {LOCATION_FILE}")
    if not NORMAL_ROOT.is_dir():
        raise FileNotFoundError(f"NORMAL_ROOT does not exist: {NORMAL_ROOT}")


def load_normal_splits():
    """Build the dataset directly from NORMAL_ROOT and split by protein.

    Only proteins having at least MIN_IMAGES_PER_PROTEIN actual normal images are
    eligible.  GroupShuffleSplit keeps every image from a protein wholly in either
    train or the independent test set, preventing protein-level leakage.
    """
    all_df, audit_df = index_normal_data(
        NORMAL_ROOT, LOCATION_FILE, min_count=MIN_IMAGES_PER_PROTEIN
    )
    if ONLY_PROTEIN is not None:
        all_df = all_df[all_df["protein"] == str(ONLY_PROTEIN)].reset_index(drop=True)
        if all_df.empty:
            raise ValueError(f"ONLY_PROTEIN={ONLY_PROTEIN!r} is not eligible or not found.")

    n_proteins = int(all_df["protein"].nunique())
    if n_proteins < max(N_FOLDS + 1, 2):
        raise ValueError(
            f"Need at least {max(N_FOLDS + 1, 2)} eligible proteins for a held-out test "
            f"plus {N_FOLDS}-fold CV; found {n_proteins}."
        )

    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_FRACTION, random_state=SEED)
    train_idx, test_idx = next(splitter.split(all_df, groups=all_df["protein"]))
    train_df = all_df.iloc[train_idx].reset_index(drop=True)
    test_df = all_df.iloc[test_idx].reset_index(drop=True)

    if set(train_df["protein"]) & set(test_df["protein"]):
        raise ValueError("Data leakage: same protein in train and independent test.")
    if train_df["protein"].nunique() < N_FOLDS:
        raise ValueError(
            f"Training split has only {train_df['protein'].nunique()} proteins, "
            f"fewer than N_FOLDS={N_FOLDS}."
        )

    audit_df.to_csv(OUTPUT_DIR / "normal_protein_filter_audit.csv",
                    index=False, encoding="utf-8-sig")
    all_df.to_csv(OUTPUT_DIR / "normal_eligible_images.csv",
                  index=False, encoding="utf-8-sig")
    print(f"Eligible NORMAL data: {len(all_df)} images / {n_proteins} proteins")
    print(f"Train: {len(train_df)} images / {train_df.protein.nunique()} proteins")
    print(f"Test:  {len(test_df)} images / {test_df.protein.nunique()} proteins")
    return train_df, test_df


def fixed_fold_splits(train_df):
    """Recover stored fold membership when provided, otherwise deterministic GroupKFold."""
    if SOURCE_FOLD_CSV is None:
        cv = GroupKFold(n_splits=N_FOLDS)
        folds = list(cv.split(train_df, groups=train_df["protein"]))
        ids = np.full(len(train_df), -1, dtype=int)
        for k, (_, val_idx) in enumerate(folds, 1):
            ids[val_idx] = k
    else:
        original = pd.read_csv(SOURCE_FOLD_CSV, encoding="utf-8-sig",
                               keep_default_na=False)
        if not {"path","fold"}.issubset(original.columns):
            raise ValueError("SOURCE_FOLD_CSV must have path and fold columns")
        if original.path.duplicated().any():
            raise ValueError("Duplicate paths in SOURCE_FOLD_CSV")
        by_path = original.set_index("path")["fold"]
        if set(by_path.index)!=set(train_df.path):
            raise ValueError("Saved fold membership differs from train80.csv image membership")
        ids = pd.to_numeric(train_df.path.map(by_path), errors="raise").to_numpy(dtype=int)
        if set(ids) != set(range(1,N_FOLDS+1)):
            raise ValueError("Invalid fold labels")
        folds = [(np.flatnonzero(ids!=k), np.flatnonzero(ids==k))
                 for k in range(1,N_FOLDS+1)]
    # Proteins must not straddle fold boundaries.
    if pd.DataFrame({"protein":train_df.protein,"fold":ids}).groupby("protein").fold.nunique().max()!=1:
        raise ValueError("Protein appears in multiple validation folds")
    fold_table=train_df[["path","protein","condition"]].copy()
    fold_table["fold"] = ids
    fold_table.to_csv(OUTPUT_DIR / "train80_with_folds.csv",
                      index=False, encoding="utf-8-sig")
    return folds


def transforms_for_images():
    # Standard mean/std for HF SwinV2; consult your preprocessor_config.json
    # if your local model was trained with different normalization settings.
    mean, std = (.485, .456, .406), (.229, .224, .225)
    # Conservative microscopy augmentation: avoid strong color/hue changes.
    train_ops = [
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.90, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomRotation(15)], p=0.5),
        transforms.ColorJitter(brightness=0.08, contrast=0.08),
    ] if USE_AUGMENT else [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    train_tf = transforms.Compose(
        train_ops + [transforms.ToTensor(), transforms.Normalize(mean, std)]
    )
    eval_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(), transforms.Normalize(mean, std)
    ])
    return train_tf, eval_tf


def build_model(dropout, device):
    """SwinV2-Tiny backbone + explicitly sized feature projection + 7-logit head.

    This compares the dimension of the classifier's learned bottleneck features,
    NOT input image resolution and NOT the native SwinV2 stage widths.
    """
    if FEATURE_DIM not in (128, 256, 512):
        raise ValueError(f"Unexpected FEATURE_DIM={FEATURE_DIM}; choose 128, 256 or 512.")
    model = Swinv2ForImageClassification.from_pretrained(
        str(LOCAL_MODEL_DIR), local_files_only=True,
        num_labels=7, problem_type="multi_label_classification",
        ignore_mismatched_sizes=True,
        id2label={i: name for i, name in enumerate(CLASS_NAMES)},
        label2id={name: i for i, name in enumerate(CLASS_NAMES)}
    )
    in_features = model.classifier.in_features
    # All feature widths are learned from the same pretrained SwinV2 backbone.
    # Output logits remain seven independent multi-label classes.
    model.classifier = nn.Sequential(
        nn.Linear(in_features, FEATURE_DIM),
        nn.LayerNorm(FEATURE_DIM),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(FEATURE_DIM, len(CLASS_NAMES)),
    )
    model.config.feature_dim = FEATURE_DIM
    return model.to(device)


def data_loader(df, tf, device, shuffle):
    opts = dict(batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS,
                pin_memory=(device.type == "cuda"))
    if NUM_WORKERS > 0:
        opts.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(CustomDataset(df, tf), **opts)


def amp_context(device):
    return (torch.autocast(device_type="cuda", dtype=torch.float16)
            if USE_AMP and device.type == "cuda" else nullcontext())


def make_scaler(device):
    enabled = USE_AMP and device.type == "cuda"
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (TypeError, AttributeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def evaluate_metrics(y_true, probabilities, threshold=PRED_THRESHOLD):
    y_true = np.asarray(y_true, dtype=np.int32)
    prob = np.asarray(probabilities, dtype=float)
    pred = (prob >= threshold).astype(np.int32)
    d = {
        "subset_accuracy": float(accuracy_score(y_true, pred)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, pred, average="micro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, pred, average="macro", zero_division=0)),
    }
    auc_each = {}
    for j, name in enumerate(CLASS_NAMES):
        if len(np.unique(y_true[:, j])) == 2:
            auc_each[name] = float(roc_auc_score(y_true[:, j], prob[:, j]))
        else:
            auc_each[name] = None
    valid_auc = [a for a in auc_each.values() if a is not None]
    d["auc_macro"] = float(np.mean(valid_auc)) if valid_auc else float("nan")
    d["auc_micro"] = (float(roc_auc_score(y_true.reshape(-1), prob.reshape(-1)))
                      if np.unique(y_true).size == 2 else float("nan"))
    d["auc_valid_class_count"] = len(valid_auc)
    d["auc_per_class"] = auc_each
    return d


def epoch_pass(model, loader, loss_fn, device, optimizer=None, scheduler=None, scaler=None):
    """Train using correctly weighted gradient accumulation.

    The group loss is the mean over all samples in each accumulation window.
    A short final window therefore receives the correct normalization.
    Scheduler advances only after a real optimizer update.
    """
    training = optimizer is not None
    model.train(training)
    total_loss, count, all_y, all_p = 0., 0, [], []
    if training and ACCUMULATION_STEPS < 1:
        raise ValueError("ACCUMULATION_STEPS must be >= 1")
    if training:
        optimizer.zero_grad(set_to_none=True)
    # Divide into windows so we know sample count in the final partial window.
    with torch.enable_grad() if training else torch.inference_mode():
        if training:
            iterator = iter(loader)
            for window_start in range(0, len(loader), ACCUMULATION_STEPS):
                window_count = min(ACCUMULATION_STEPS, len(loader) - window_start)
                microbatches = [next(iterator) for _ in range(window_count)]
                window_samples = sum(int(labels.shape[0]) for _, labels in microbatches)
                for images, labels in microbatches:
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    with amp_context(device):
                        logits = model(pixel_values=images).logits
                        loss = loss_fn(logits.float(), labels)
                    # Loss_fn returns a mean loss. Reweight by actual sample count.
                    weighted_loss = loss * (labels.shape[0] / window_samples)
                    if scaler is not None and scaler.is_enabled():
                        scaler.scale(weighted_loss).backward()
                    else:
                        weighted_loss.backward()
                    total_loss += loss.item() * labels.shape[0]
                    count += labels.shape[0]
                    all_y.append(labels.detach().cpu().numpy())
                    all_p.append(torch.sigmoid(logits.detach().float()).cpu().numpy())
                if scaler is not None and scaler.is_enabled():
                    previous_scale = scaler.get_scale()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
                    scaler.step(optimizer)
                    scaler.update()
                    stepped = scaler.get_scale() >= previous_scale
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
                    optimizer.step()
                    stepped = True
                if scheduler is not None and stepped:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                del microbatches
        else:
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with amp_context(device):
                    logits = model(pixel_values=images).logits
                    loss = loss_fn(logits.float(), labels)
                total_loss += loss.item() * labels.shape[0]
                count += labels.shape[0]
                all_y.append(labels.detach().cpu().numpy())
                all_p.append(torch.sigmoid(logits.detach().float()).cpu().numpy())
    y = np.concatenate(all_y)
    p = np.concatenate(all_p)
    metrics = evaluate_metrics(y, p)
    metrics["loss"] = float(total_loss / count)
    return metrics, y, p


def protein_level_metrics(df, y, probs, threshold=PRED_THRESHOLD):
    """Equal weight for each protein, mean image probability per protein.
    df MUST match DataLoader sample order (validation/test: shuffle=False).
    A protein's ground-truth multi-hot labels must be identical for all its images.
    """
    if len(df) != len(y) or len(y) != len(probs):
        raise ValueError("Dataframe, labels and probabilities have different lengths")
    y_columns = [f"y{i}" for i in range(len(CLASS_NAMES))]
    p_columns = [f"prob_{i}" for i in range(len(CLASS_NAMES))]
    merged = df[["protein", "condition"]].reset_index(drop=True).copy()
    for j, col in enumerate(y_columns):
        merged[col] = y[:, j].astype(int)
        merged[p_columns[j]] = probs[:, j].astype(float)
    # Check consistent truth per protein before aggregating.
    conflicts = merged.groupby("protein")[y_columns].nunique().gt(1).any(axis=1)
    if conflicts.any():
        raise ValueError(f"Inconsistent targets for protein(s): {list(conflicts[conflicts].index)[:5]}")
    grouped = merged.groupby("protein", sort=True)
    truth = grouped[y_columns].first()
    scores = grouped[p_columns].mean()
    protein_df = pd.DataFrame({"protein": truth.index,
                               "n_images": grouped.size().to_numpy()})
    for j, name in enumerate(CLASS_NAMES):
        protein_df[f"true_{j}_{name}"] = truth.iloc[:, j].to_numpy(dtype=int)
        protein_df[f"prob_{j}_{name}"] = scores.iloc[:, j].to_numpy()
        protein_df[f"pred_{j}_{name}"] = (scores.iloc[:, j].to_numpy() >= threshold).astype(int)
    return evaluate_metrics(truth.to_numpy(), scores.to_numpy(), threshold), protein_df


def per_class_table(y, probs, level):
    from sklearn.metrics import confusion_matrix
    pred = (np.asarray(probs) >= PRED_THRESHOLD).astype(int)
    rows = []
    for j, name in enumerate(CLASS_NAMES):
        tn, fp, fn, tp = confusion_matrix(y[:, j], pred[:, j], labels=[0, 1]).ravel()
        rows.append({
            "level": level, "class": name, "support_positive": int(y[:, j].sum()),
            "auc": float(roc_auc_score(y[:, j], probs[:, j])) if np.unique(y[:, j]).size == 2 else np.nan,
            "f1": float(f1_score(y[:, j], pred[:, j], zero_division=0)),
            "precision": float(precision_score(y[:, j], pred[:, j], zero_division=0)),
            "recall": float(recall_score(y[:, j], pred[:, j], zero_division=0)),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        })
    return pd.DataFrame(rows)


def save_loss_chart(history, out_path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(history["epoch"], history["train_loss"], label="Train loss")
    ax.plot(history["epoch"], history["val_loss"], label="Validation loss")
    ax.set(xlabel="Epoch", ylabel="Focal loss", title="Training vs Validation Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

# One training trajectory per fold, four independent validation criteria.
# The final label dimension remains 7 for every checkpoint.
SELECTION_METRICS = (
    "protein_auc_macro",
    "protein_auc_micro",
    "protein_f1_macro",
    "protein_f1_micro",
)
SELECTION_TIEBREAK = {
    "protein_auc_macro": "f1_macro",
    "protein_auc_micro": "f1_micro",
    "protein_f1_macro": "auc_macro",
    "protein_f1_micro": "auc_micro",
}


def finite_score(x):
    try:
        value = float(x)
    except (TypeError, ValueError):
        return -float("inf")
    return value if np.isfinite(value) else -float("inf")


def score_improves(value, tie, record):
    if record["epoch"] == 0:
        return True
    if value > record["value"] + 1e-9:
        return True
    return (abs(value - record["value"]) <= 1e-9
            and tie > record["tie"] + 1e-9)


def train_fold(train_df, val_df, params, run_tag, device, train_tf, eval_tf):
    model = build_model(params["dropout"], device)
    dl_train = data_loader(train_df, train_tf, device, shuffle=True)
    dl_val = data_loader(val_df, eval_tf, device, shuffle=False)
    y_train = train_df[[f"y{i}" for i in range(7)]].to_numpy(dtype=np.float32)
    positive = y_train.sum(axis=0)
    negative = len(y_train) - positive
    # Weighted focal loss: reduce positive/negative imbalance; cap extreme weights.
    pos_weight = np.clip(negative / np.maximum(positive, 1.), 1., MAX_POS_WEIGHT)
    loss_fn = MultiLabelFocalLoss(
        gamma=params["gamma"],
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=ADAMW_LR,
        weight_decay=ADAMW_WEIGHT_DECAY, betas=ADAMW_BETAS
    )
    # Original cosine-with-warmup scheduler, using actual fold batch count.
    # Scheduler counts optimizer updates, not microbatches.
    updates_per_epoch = (len(dl_train) + ACCUMULATION_STEPS - 1) // ACCUMULATION_STEPS
    total_steps = max(1, MAX_EPOCHS * updates_per_epoch)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(WARMUP_RATIO * total_steps),
        num_training_steps=total_steps
    )
    scaler = make_scaler(device)
    fold_dir = OUTPUT_DIR / run_tag
    fold_dir.mkdir(parents=True, exist_ok=True)
    # Each fold saves FOUR independently selected checkpoints.
    best_records = {
        criterion: {
            "value": -float("inf"), "tie": -float("inf"), "epoch": 0,
            "path": fold_dir / f"best_{criterion}.pth", "image": None, "protein": None
        }
        for criterion in SELECTION_METRICS
    }
    # Keep legacy filename: best.pth = best protein Macro-AUC checkpoint.
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()
        tr, _, _ = epoch_pass(model, dl_train, loss_fn, device, optimizer, scheduler, scaler)
        va, va_y, va_prob = epoch_pass(model, dl_val, loss_fn, device)
        prot_va, _ = protein_level_metrics(val_df, va_y, va_prob)
        epoch_minutes = (time.perf_counter() - epoch_start) / 60
        peak_gb = (torch.cuda.max_memory_allocated(device) / 1024**3
                   if device.type == "cuda" else 0.0)
        history.append({
            "epoch": epoch, "minutes": epoch_minutes, "cuda_peak_gb": peak_gb,
            **{f"train_{k}": v for k, v in tr.items() if k != "auc_per_class"},
            **{f"val_{k}": v for k, v in va.items() if k != "auc_per_class"},
            **{f"val_protein_{k}": v for k, v in prot_va.items() if k != "auc_per_class"},
        })
        print(f"{run_tag} epoch={epoch:03d} "
              f"train_loss={tr['loss']:.4f} val_loss={va['loss']:.4f} "
              f"val_AUC={va['auc_macro']:.4f} val_F1={va['f1_macro']:.4f} "
              f"protein_AUC={prot_va['auc_macro']:.4f} "
              f"protein_F1={prot_va['f1_macro']:.4f} "
              f"valid_AUC_classes={prot_va['auc_valid_class_count']}/7", flush=True)

        selected_criteria = []
        for criterion in SELECTION_METRICS:
            key = criterion.removeprefix("protein_")
            tie_key = SELECTION_TIEBREAK[criterion]
            value = finite_score(prot_va[key])
            tie = finite_score(prot_va[tie_key])
            record = best_records[criterion]
            if score_improves(value, tie, record):
                record.update(value=value, tie=tie, epoch=epoch,
                              image=dict(va), protein=dict(prot_va))
                selected_criteria.append(criterion)

        if selected_criteria:
            # One in-memory payload; the weight state is saved under distinct names.
            payload = {
                "model_state_dict": model.state_dict(),
                "params": dict(params), "epoch": epoch,
                "minutes": epoch_minutes, "cuda_peak_gb": peak_gb,
                "val_metrics_image": va, "val_metrics_protein": prot_va,
                "pos_weight": pos_weight.tolist(), "classes": CLASS_NAMES,
                "threshold": PRED_THRESHOLD, "mapping": LOCATION_TO_CLASS,
                "image_size": IMAGE_SIZE, "feature_dim": FEATURE_DIM,
                "micro_batch_size": BATCH_SIZE,
                "accumulation_steps": ACCUMULATION_STEPS,
                "effective_batch_size": BATCH_SIZE * ACCUMULATION_STEPS,
            }
            for criterion in selected_criteria:
                torch.save({**payload, "selected_by": criterion},
                           best_records[criterion]["path"])

        # No Early Stopping: continue until MAX_EPOCHS regardless of validation score.
        # All four "best" checkpoints still update independently when improved.

    history_df = pd.DataFrame(history)
    history_df.to_csv(fold_dir / "history.csv",
                      index=False, encoding="utf-8-sig")
    save_loss_chart(history_df, fold_dir / "loss_curve.png")
    del model, optimizer, scheduler, dl_train, dl_val, loss_fn, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    # Convenience alias used by older analysis scripts.
    shutil.copy2(best_records["protein_auc_macro"]["path"], fold_dir / "best.pth")
    # A fold-selection summary: every criterion's best epoch has its OWN metrics.
    fold_records = []
    for criterion, rec in best_records.items():
        fold_records.append({
            "selection_metric": criterion, "best_epoch": rec["epoch"],
            "checkpoint": str(rec["path"]),
            **{f"val_image_{k}": rec["image"].get(k, np.nan)
               for k in ("auc_macro", "auc_micro", "f1_macro", "f1_micro")},
            **{f"val_protein_{k}": rec["protein"].get(k, np.nan)
               for k in ("auc_macro", "auc_micro", "f1_macro", "f1_micro")},
        })
    pd.DataFrame(fold_records).to_csv(
        fold_dir / "best_four_metrics.csv", index=False, encoding="utf-8-sig"
    )
    macro_record = best_records["protein_auc_macro"]
    return {
        "path": str(macro_record["path"]),
        "best_epoch": macro_record["epoch"],
        "val_auc_macro": macro_record["image"]["auc_macro"],
        "val_f1_macro": macro_record["image"]["f1_macro"],
        "val_f1_micro": macro_record["image"]["f1_micro"],
        "val_subset_accuracy": macro_record["image"]["subset_accuracy"],
        "val_auc_valid_count": macro_record["image"]["auc_valid_class_count"],
        "val_protein_auc_macro": macro_record["protein"]["auc_macro"],
        "val_protein_auc_micro": macro_record["protein"]["auc_micro"],
        "val_protein_f1_macro": macro_record["protein"]["f1_macro"],
        "val_protein_f1_micro": macro_record["protein"]["f1_micro"],
        "val_protein_subset_accuracy": macro_record["protein"]["subset_accuracy"],
        "val_protein_auc_valid_count": macro_record["protein"]["auc_valid_class_count"],
        "best_by_criterion": fold_records,
    }


def plot_test_figures(y, p, figures_dir=None, thresholds=None):
    if figures_dir is None:
        figures_dir = OUTPUT_DIR / "figures"
    figures_dir.mkdir(exist_ok=True)
    pred = (p >= (PRED_THRESHOLD if thresholds is None else thresholds)).astype(int)
    cms = multilabel_confusion_matrix(y.astype(int), pred, labels=np.arange(7))
    for i, name in enumerate(CLASS_NAMES):
        fig, ax = plt.subplots(figsize=(4.5, 4))
        cm = cms[i]
        ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center")
        ax.set_xticks([0, 1], ["Neg", "Pos"])
        ax.set_yticks([0, 1], ["Neg", "Pos"])
        ax.set_title(f"Confusion Matrix: {name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        fig.tight_layout()
        fig.savefig(figures_dir / f"cm_class_{i}.png", dpi=220)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    plotted = 0
    for i, name in enumerate(CLASS_NAMES):
        if np.unique(y[:, i]).size < 2:
            continue
        fpr, tpr, _ = roc_curve(y[:, i], p[:, i])
        auc = roc_auc_score(y[:, i], p[:, i])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
        plotted += 1
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Independent Test ROC (One-vs-Rest)")
    if plotted:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "test_roc_7labels.png", dpi=240)
    plt.close(fig)




def calibrate_thresholds_on_cv(train_df, fold_splits, selection_df, eval_tf, device):
    """Out-of-fold (OOF) protein predictions for four checkpoint selectors.

    Crucially, no independent test protein is used here. For each selection
    criterion, reload the selected checkpoint from each fold and predict only
    that fold's validation proteins. Select one threshold per class from
    the five pooled OOF validation subsets.
    """
    results = {}
    threshold_root = OUTPUT_DIR / "validation_threshold_search"
    grid = make_threshold_grid(
        start=THRESHOLD_MIN,
        stop=THRESHOLD_MAX,
        step=THRESHOLD_STEP,
    )
    print(f"Threshold grid ({len(grid)} candidates): {grid.tolist()}")
    for criterion in SELECTION_METRICS:
        truth_list, prob_list, ids_list = [], [], []
        for fi, (_, val_idx) in enumerate(fold_splits, 1):
            fold_val = train_df.iloc[val_idx].reset_index(drop=True)
            match = selection_df.loc[
                (selection_df["fold"] == fi)
                & (selection_df["selection_metric"] == criterion)
            ]
            if len(match) != 1:
                raise ValueError(f"Missing unique fold {fi} checkpoint for {criterion}")
            path = Path(match.iloc[0]["checkpoint"])
            try:
                saved = torch.load(path, map_location="cpu", weights_only=True)
            except TypeError:
                saved = torch.load(path, map_location="cpu")
            if int(saved["feature_dim"]) != FEATURE_DIM or int(saved["image_size"]) != IMAGE_SIZE:
                raise ValueError(f"Wrong checkpoint dimensions: {path}")
            net = build_model(float(saved["params"]["dropout"]), device)
            net.load_state_dict(saved["model_state_dict"], strict=True)
            val_loader = data_loader(fold_val, eval_tf, device, shuffle=False)
            loss_fn = MultiLabelFocalLoss(
                gamma=float(saved["params"]["gamma"]),
                pos_weight=torch.tensor(saved["pos_weight"], dtype=torch.float32, device=device)
            ).to(device)
            _, yy, pp = epoch_pass(net, val_loader, loss_fn, device)
            protein_y, protein_probs, protein_pred = aggregate_proteins(
                fold_val, yy, pp, CLASS_NAMES, PRED_THRESHOLD
            )
            truth_list.append(protein_y)
            prob_list.append(protein_probs)
            ids_list.extend(protein_pred["protein"].astype(str).tolist())
            del net, val_loader, loss_fn, saved
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Each protein must be represented exactly once in pooled OOF predictions.
        if len(ids_list) != len(set(ids_list)):
            raise ValueError("Protein appears in multiple OOF validation folds")
        y_oof = np.vstack(truth_list)
        p_oof = np.vstack(prob_list)
        if len(y_oof) != train_df["protein"].nunique():
            raise ValueError("OOF search did not cover all training proteins")
        selected, curves = search_class_thresholds(
            y_oof, p_oof, CLASS_NAMES, grid,
            default=PRED_THRESHOLD,
            require_specificity=THRESHOLD_REQUIRE_SPECIFICITY
        )
        directory = threshold_root / criterion
        save_threshold_sweep(
            selected, curves, CLASS_NAMES, directory,
            title_prefix=f"Feature {FEATURE_DIM} | OOF protein | {criterion} |"
        )
        pd.DataFrame({
            "protein": ids_list,
            **{f"true_{j}_{name}": y_oof[:, j] for j, name in enumerate(CLASS_NAMES)},
            **{f"prob_{j}_{name}": p_oof[:, j] for j, name in enumerate(CLASS_NAMES)},
        }).to_csv(directory / "oof_protein_predictions.csv",
                  index=False, encoding="utf-8-sig")
        results[criterion] = threshold_vector_from_table(selected, CLASS_NAMES)
        print(f"[{criterion}] validated class-specific thresholds: "
              f"{dict(zip(CLASS_NAMES, results[criterion]))}")
        if (selected["selection_status"] != "all_nonzero_constraints_met").any():
            bad = selected.loc[
                selected["selection_status"] != "all_nonzero_constraints_met",
                ["class","selection_status"]
            ]
            print("Some classes cannot meet all nonzero-metric constraints:",
                  bad.to_dict(orient="records"))
    return results



def evaluate_final_checkpoint(checkpoint_path, test_df, eval_tf, device, report_dir,
                              criterion, winner_fold, winner_epoch, class_thresholds):
    """Independent held-out test of one validation-selected checkpoint.

    All four checkpoints are evaluated on exactly the same test images and proteins.
    Their test scores are NOT used to select checkpoints.
    """
    report_dir.mkdir(parents=True, exist_ok=True)
    class_thresholds = np.asarray(class_thresholds, dtype=float)
    if class_thresholds.shape != (len(CLASS_NAMES),):
        raise ValueError("Expected one class-specific threshold per class")
    if not np.all((THRESHOLD_MIN <= class_thresholds) & (class_thresholds <= THRESHOLD_MAX)):
        raise ValueError("Class thresholds must lie within configured range")
    (report_dir / "thresholds_applied.json").write_text(
        json.dumps({
            "source": "validation_threshold_search (five-fold OOF proteins)",
            "selection_metric": criterion, "feature_dim": FEATURE_DIM,
            "class_thresholds": dict(zip(CLASS_NAMES, map(float, class_thresholds)))
        }, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    model = build_model(DROPOUT, device)
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if int(checkpoint.get("feature_dim", -1)) != FEATURE_DIM:
        raise ValueError(f"FEATURE_DIM mismatch for {checkpoint_path}")
    if int(checkpoint.get("image_size", -1)) != IMAGE_SIZE:
        raise ValueError(f"IMAGE_SIZE mismatch for {checkpoint_path}")
    if checkpoint.get("classes") != CLASS_NAMES:
        raise ValueError(f"Class order mismatch for {checkpoint_path}")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    test_loader = data_loader(test_df, eval_tf, device, shuffle=False)
    loss_fn = MultiLabelFocalLoss(
        gamma=float(checkpoint["params"]["gamma"]),
        pos_weight=torch.tensor(checkpoint["pos_weight"], dtype=torch.float32, device=device)
    ).to(device)
    image_eval, y_test, probs_test = epoch_pass(model, test_loader, loss_fn, device)

    preds = (probs_test >= class_thresholds).astype(int)
    predictions = test_df[["path", "protein", "condition", "raw_locations"]].copy()
    for i, cls in enumerate(CLASS_NAMES):
        predictions[f"true_{i}_{cls}"] = y_test[:, i].astype(int)
        predictions[f"prob_{i}_{cls}"] = probs_test[:, i]
        predictions[f"pred_{i}_{cls}"] = preds[:, i].astype(int)
    predictions.to_csv(report_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    plot_test_figures(y_test, probs_test, report_dir / "figures", class_thresholds)

    prot_y, prot_prob, protein_predictions = aggregate_proteins(
        test_df, y_test, probs_test, CLASS_NAMES, class_thresholds
    )
    protein_predictions.to_csv(
        report_dir / "test_protein_predictions.csv", index=False, encoding="utf-8-sig"
    )

    by_class = []
    for level, yy, pp in (("image", y_test, probs_test),
                           ("protein", prot_y, prot_prob)):
        part = per_class_metrics(yy, pp, CLASS_NAMES, class_thresholds)
        part.insert(0, "level", level)
        by_class.append(part)
    pd.concat(by_class, ignore_index=True).to_csv(
        report_dir / "test_per_class_metrics.csv", index=False, encoding="utf-8-sig"
    )

    overall_frames, per_class_frames = [], []
    for level, yy, pp, groups in (
        ("image", y_test, probs_test, test_df["protein"].to_numpy()),
        ("protein", prot_y, prot_prob, protein_predictions["protein"].to_numpy()),
    ):
        summary, class_ci = bootstrap_cluster_ci(
            yy, pp, groups, CLASS_NAMES, reps=BOOTSTRAP_REPS,
            seed=BOOTSTRAP_SEED, threshold=class_thresholds
        )
        summary.insert(0, "level", level)
        class_ci.insert(0, "level", level)
        overall_frames.append(summary)
        per_class_frames.append(class_ci)
    pd.concat(overall_frames, ignore_index=True).to_csv(
        report_dir / "test_metrics_macro_micro_ci95.csv",
        index=False, encoding="utf-8-sig"
    )
    pd.concat(per_class_frames, ignore_index=True).to_csv(
        report_dir / "test_per_class_metrics_ci95.csv",
        index=False, encoding="utf-8-sig"
    )

    baseline_metrics = {
        "image": summary_metrics(y_test, probs_test, PRED_THRESHOLD),
        "protein": summary_metrics(prot_y, prot_prob, PRED_THRESHOLD)
    }
    (report_dir / "test_fixed_0_5_baseline.json").write_text(
        json.dumps(baseline_metrics, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    metrics = {
        "image": summary_metrics(y_test, probs_test, class_thresholds),
        "protein": summary_metrics(prot_y, prot_prob, class_thresholds),
        "selection_metric": criterion,
        "winning_fold": int(winner_fold),
        "winning_epoch": int(winner_epoch),
        "image_size": IMAGE_SIZE,
        "feature_dim": FEATURE_DIM,
        "bootstrap_method": "protein-cluster percentile bootstrap",
        "bootstrap_repetitions": BOOTSTRAP_REPS,
        "class_thresholds": dict(zip(CLASS_NAMES, map(float, class_thresholds))),
    }
    (report_dir / "test_metrics_full.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8"
    )
    metric_columns = [
        "precision_macro", "precision_micro", "recall_macro", "recall_micro",
        "f1_macro", "f1_micro", "auc_macro", "auc_micro",
        "pr_auc_macro", "pr_auc_micro",
        "n_samples", "support_total_positive", "support_total_negative",
    ]
    pd.DataFrame([
        {"level": level, **{k: metrics[level].get(k, np.nan) for k in metric_columns}}
        for level in ("image", "protein")
    ]).to_csv(report_dir / "test_metrics_summary.csv",
              index=False, encoding="utf-8-sig")

    final_result = {
        "winning_fold": int(winner_fold), "winning_epoch": int(winner_epoch),
        "selection_metric": criterion, "image_size": IMAGE_SIZE,
        "class_thresholds": dict(zip(CLASS_NAMES, map(float, class_thresholds))),
        "feature_dim": FEATURE_DIM, "checkpoint_path": str(checkpoint_path),
        "train_pool_test_protein_disjoint": True,
        "fixed_params": FIXED_PARAMS,
        "test_metrics": evaluate_metrics(y_test, probs_test, class_thresholds),
        "test_image_metrics": metrics["image"],
        "test_protein_metrics": metrics["protein"],
        "full_macro_micro_metrics": metrics,
        "test_images": int(len(y_test)),
        "test_proteins": int(len(prot_y)),
        "test_protein_count": int(len(prot_y)),
        "method_note": "Checkpoint selected using validation only; test is held out."
    }
    (report_dir / "final_test_results.json").write_text(
        json.dumps(final_result, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8"
    )
    del model, test_loader, loss_fn
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[{criterion}] Test protein AUC macro={metrics['protein']['auc_macro']:.4f} "
          f"micro={metrics['protein']['auc_micro']:.4f}; "
          f"F1 macro={metrics['protein']['f1_macro']:.4f} "
          f"micro={metrics['protein']['f1_micro']:.4f}")
    return metrics


def plot_selection_models(comparison, level, average, path):
    """Four criteria on x; two test bars (AUC/F1) per criterion."""
    auc_col = f"{level}_auc_{average}"
    f1_col = f"{level}_f1_{average}"
    x = np.arange(len(comparison))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.8))
    a = ax.bar(x - width / 2, comparison[auc_col], width,
               label=f"{average.title()} AUC", color="#427DAA")
    b = ax.bar(x + width / 2, comparison[f1_col], width,
               label=f"{average.title()} F1", color="#E6A056")
    for bars in (a, b):
        for bar in bars:
            val = bar.get_height()
            if np.isfinite(val):
                ax.annotate(f"{val:.4f}",
                            (bar.get_x() + bar.get_width() / 2, val),
                            xytext=(0, 4), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [
        name.replace("protein_", "").replace("_", " ").title()
        for name in comparison["selection_metric"]
    ])
    ax.set_ylim(0, 1.12)
    ax.set(xlabel="Validation checkpoint selection criterion",
           ylabel="Independent test score",
           title=f"{level.title()}-level {average.title()} AUC and F1")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def mirror_legacy_macro_auc_outputs(report_dir):
    """Original root paths keep their former meaning: protein Macro-AUC winner."""
    for name in (
        "test_predictions.csv", "test_protein_predictions.csv",
        "test_per_class_metrics.csv", "test_metrics_macro_micro_ci95.csv",
        "test_per_class_metrics_ci95.csv", "test_metrics_full.json",
        "test_metrics_summary.csv", "final_test_results.json",
    ):
        shutil.copy2(report_dir / name, OUTPUT_DIR / name)
    legacy_figures = OUTPUT_DIR / "figures"
    legacy_figures.mkdir(parents=True, exist_ok=True)
    for p in (report_dir / "figures").glob("*.png"):
        shutil.copy2(p, legacy_figures / p.name)



def main():
    set_seed(SEED)
    paths_ok()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if REQUIRE_CUDA and device.type != "cuda":
        raise RuntimeError("CUDA unavailable: check CUDA-enabled PyTorch installation "
                           "and PyCharm Python interpreter.")
    if device.type == "cuda":
        print(f"CUDA GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        torch.backends.cudnn.benchmark = True
        if USE_TF32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()
    print(f"Training on {device} | input={IMAGE_SIZE}x{IMAGE_SIZE} | feature_dim={FEATURE_DIM} "
          f"| AMP={USE_AMP} | micro_batch={BATCH_SIZE} "
          f"| accumulation={ACCUMULATION_STEPS} | effective_batch={BATCH_SIZE*ACCUMULATION_STEPS} "
          f"| workers={NUM_WORKERS}")
    # Build a NORMAL-only dataset directly from NORMAL_ROOT.
    # Proteins are eligible when normal-image count >= MIN_IMAGES_PER_PROTEIN.
    train_df, test_df = load_normal_splits()
    train_df.to_csv(OUTPUT_DIR / "train80.csv",index=False,encoding="utf-8-sig")
    test_df.to_csv(OUTPUT_DIR / "test20.csv",index=False,encoding="utf-8-sig")
    (OUTPUT_DIR / "location_mapping.json").write_text(
        json.dumps({"class_names":CLASS_NAMES, "location_to_class":LOCATION_TO_CLASS},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    for name,split in [("Train",train_df),("Test",test_df)]:
        counts=split[[f"y{i}" for i in range(7)]].sum().astype(int).to_list()
        print(f"{name} positive image counts by label:", dict(zip(CLASS_NAMES, counts)))

    train_tf, eval_tf = transforms_for_images()
    fold_splits = fixed_fold_splits(train_df)
    # Five independent trainings, four saved validation-selected checkpoints each.
    all_runs = []
    selection_rows = []
    for fi, (tr_idx, va_idx) in enumerate(fold_splits, start=1):
        fold_train = train_df.iloc[tr_idx].reset_index(drop=True)
        fold_val = train_df.iloc[va_idx].reset_index(drop=True)
        set_seed(SEED + fi)
        fold_result = train_fold(
            fold_train, fold_val, FIXED_PARAMS, f"fold_{fi}",
            device, train_tf, eval_tf
        )
        metric_records = fold_result.pop("best_by_criterion")
        all_runs.append({"fold": fi, **FIXED_PARAMS, **fold_result})
        for rec in metric_records:
            selection_rows.append({"fold": fi, **rec})
        print(f"Saved Fold {fi} best models for: {', '.join(SELECTION_METRICS)}")

    cv_df = pd.DataFrame(all_runs)
    cv_df.to_csv(OUTPUT_DIR / "cv_all_folds.csv",
                 index=False, encoding="utf-8-sig")
    selection_df = pd.DataFrame(selection_rows)
    selection_df.to_csv(OUTPUT_DIR / "cv_all_folds_by_selection_metric.csv",
                        index=False, encoding="utf-8-sig")
    for criterion in SELECTION_METRICS:
        selection_df.loc[
            selection_df["selection_metric"] == criterion
        ].to_csv(
            OUTPUT_DIR / f"cv_best_{criterion}_all_folds.csv",
            index=False, encoding="utf-8-sig"
        )

    cv_summary = {
        "n_folds": N_FOLDS, "fixed_params": FIXED_PARAMS,
        "auc_macro_mean": float(cv_df["val_auc_macro"].mean()),
        "auc_macro_std": float(cv_df["val_auc_macro"].std()),
        "f1_macro_mean": float(cv_df["val_f1_macro"].mean()),
        "f1_macro_std": float(cv_df["val_f1_macro"].std()),
        "subset_accuracy_mean": float(cv_df["val_subset_accuracy"].mean()),
        "subset_accuracy_std": float(cv_df["val_subset_accuracy"].std()),
        "protein_auc_macro_mean": float(cv_df["val_protein_auc_macro"].mean()),
        "protein_auc_macro_std": float(cv_df["val_protein_auc_macro"].std()),
        "protein_f1_macro_mean": float(cv_df["val_protein_f1_macro"].mean()),
        "protein_f1_macro_std": float(cv_df["val_protein_f1_macro"].std()),
        "selection_note": "Legacy cv_all_folds.csv uses protein Macro-AUC-selected epoch; "
                          "cv_all_folds_by_selection_metric.csv has all four best epochs."
    }
    cv_summary["four_selection_metrics"] = {}
    for criterion in SELECTION_METRICS:
        group = selection_df.loc[selection_df["selection_metric"] == criterion]
        chosen = criterion.removeprefix("protein_")
        score_col = f"val_protein_{chosen}"
        cv_summary["four_selection_metrics"][criterion] = {
            "mean": float(group[score_col].mean()),
            "std": float(group[score_col].std()),
            "score_column": score_col
        }
    (OUTPUT_DIR / "cv_summary.json").write_text(
        json.dumps(cv_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Choose ONE global winner for each metric, based ONLY on 5-fold validation.
    choices = []
    for criterion in SELECTION_METRICS:
        group = selection_df.loc[
            selection_df["selection_metric"] == criterion
        ].copy()
        key = criterion.removeprefix("protein_")
        primary = f"val_protein_{key}"
        secondary = f"val_protein_{SELECTION_TIEBREAK[criterion]}"
        ranked = group.sort_values(
            [primary, secondary, "fold"],
            ascending=[False, False, True],
            na_position="last"
        )
        winner = ranked.iloc[0]
        final_path = OUTPUT_DIR / f"final_best_{criterion}_model.pth"
        shutil.copy2(winner["checkpoint"], final_path)
        choices.append({
            "selection_metric": criterion,
            "fold": int(winner["fold"]),
            "epoch": int(winner["best_epoch"]),
            "validation_score": float(winner[primary]),
            "validation_tiebreak": float(winner[secondary]),
            "checkpoint": str(final_path),
        })
        print(f"Selected {criterion}: fold={winner['fold']} "
              f"epoch={winner['best_epoch']} score={winner[primary]:.5f}")
    choice_df = pd.DataFrame(choices)
    choice_df.to_csv(
        OUTPUT_DIR / "final_model_selection.csv",
        index=False, encoding="utf-8-sig"
    )
    (OUTPUT_DIR / "final_model_selection.json").write_text(
        json.dumps(choices, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Original final filename remains protein Macro-AUC-selected weights.
    shutil.copy2(OUTPUT_DIR / "final_best_protein_auc_macro_model.pth",
                 OUTPUT_DIR / "final_best_model.pth")
    # Additional easy-to-find aliases for the requested best-F1 models.
    shutil.copy2(OUTPUT_DIR / "final_best_protein_f1_macro_model.pth",
                 OUTPUT_DIR / "final_best_f1_model.pth")

    # Select class thresholds using ONLY five-fold OOF validation predictions.
    # Thresholds are model-selection-specific and FEATURE_DIM-specific.
    threshold_by_selector = calibrate_thresholds_on_cv(
        train_df, fold_splits, selection_df, eval_tf, device
    )
    # Embed threshold metadata into final .pth files for self-contained inference.
    # Checkpoint MODEL WEIGHTS are unchanged; only metadata is added.
    for criterion, vector in threshold_by_selector.items():
        final_path = OUTPUT_DIR / f"final_best_{criterion}_model.pth"
        try:
            final_payload = torch.load(final_path, map_location="cpu", weights_only=True)
        except TypeError:
            final_payload = torch.load(final_path, map_location="cpu")
        final_payload["class_thresholds"] = dict(
            zip(CLASS_NAMES, map(float, vector))
        )
        final_payload["threshold_selection_source"] = "five_fold_oof_protein_validation"
        final_payload["threshold_search_range"] = [
            float(THRESHOLD_MIN), float(THRESHOLD_MAX), float(THRESHOLD_STEP)
        ]
        torch.save(final_payload, final_path)
        del final_payload
    # Refresh compatible aliases with updated threshold metadata.
    shutil.copy2(OUTPUT_DIR / "final_best_protein_auc_macro_model.pth",
                 OUTPUT_DIR / "final_best_model.pth")
    shutil.copy2(OUTPUT_DIR / "final_best_protein_f1_macro_model.pth",
                 OUTPUT_DIR / "final_best_f1_model.pth")

    all_test_rows = []
    test_root = OUTPUT_DIR / "independent_tests"
    for chosen in choices:
        criterion = chosen["selection_metric"]
        result_dir = test_root / criterion
        metrics = evaluate_final_checkpoint(
            Path(chosen["checkpoint"]), test_df, eval_tf, device,
            result_dir, criterion, chosen["fold"], chosen["epoch"],
            threshold_by_selector[criterion]
        )
        row = {
            "selection_metric": criterion,
            "fold": chosen["fold"], "epoch": chosen["epoch"],
            "validation_score": chosen["validation_score"],
            "image_size": IMAGE_SIZE, "feature_dim": FEATURE_DIM,
        }
        for level in ("image", "protein"):
            for metric in (
                "auc_macro", "auc_micro", "f1_macro", "f1_micro",
                "precision_macro", "precision_micro", "recall_macro",
                "recall_micro", "pr_auc_macro", "pr_auc_micro",
                "n_samples", "support_total_positive", "support_total_negative",
            ):
                row[f"{level}_{metric}"] = metrics[level].get(metric, np.nan)
        all_test_rows.append(row)

        if criterion == "protein_auc_macro":
            mirror_legacy_macro_auc_outputs(result_dir)

    comparison = pd.DataFrame(all_test_rows)
    comparison.to_csv(
        OUTPUT_DIR / "four_final_models_test_comparison.csv",
        index=False, encoding="utf-8-sig"
    )
    for level in ("image", "protein"):
        for avg in ("macro", "micro"):
            plot_selection_models(
                comparison, level, avg,
                OUTPUT_DIR / f"four_models_{level}_{avg}_auc_f1.png"
            )

    print("\n=== FOUR VALIDATION-SELECTED FINAL MODELS ===")
    print(comparison[[
        "selection_metric", "fold", "epoch",
        "protein_auc_macro", "protein_auc_micro",
        "protein_f1_macro", "protein_f1_micro",
    ]].to_string(index=False))
    print("Complete results:", OUTPUT_DIR)


if __name__ == "__main__":
    main()




