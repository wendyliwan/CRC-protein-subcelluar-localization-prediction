# -*- coding: utf-8 -*-
"""Feature dimension ablation with four independent protein-level model selections.

Input image dimensions remain FIXED_IMAGE_SIZE; FEATURE_DIM varies: 128, 256, 512.
For each feature dimension, train 5 GroupKFold models once. The main script
retains four metric-selected checkpoints per fold and tests four final winners.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import main as experiment


FEATURE_DIMS = (128, 256, 512)
FIXED_IMAGE_SIZE = 256  # Match current user-uploaded main.py; set 128 if needed
BATCH_SIZE_BY_FEATURE_DIM = {128: 4, 256: 4, 512: 4}
ACCUMULATION_BY_FEATURE_DIM = {128: 4, 256: 4, 512: 4}
ROOT_OUTPUT_DIR = Path(r"D:\PythonProject学长\swinv2_feature_dimensions_threshold_search")
SKIP_COMPLETED_SIZE = False

SELECTION_METRICS = (
    "protein_auc_macro",
    "protein_auc_micro",
    "protein_f1_macro",
    "protein_f1_micro",
)
METRICS = (
    "precision_macro", "precision_micro",
    "recall_macro", "recall_micro",
    "f1_macro", "f1_micro",
    "auc_macro", "auc_micro",
    "pr_auc_macro", "pr_auc_micro",
    "n_samples", "support_total_positive", "support_total_negative",
)


def validate_configuration():
    assert hasattr(experiment, "ACCUMULATION_STEPS")
    assert hasattr(experiment, "FEATURE_DIM")
    if tuple(experiment.SELECTION_METRICS) != SELECTION_METRICS:
        raise ValueError("main.py must support all four protein-level selection criteria")
    for dim in FEATURE_DIMS:
        physical = BATCH_SIZE_BY_FEATURE_DIM[dim]
        steps = ACCUMULATION_BY_FEATURE_DIM[dim]
        if physical < 1 or steps < 1 or physical * steps != 16:
            raise ValueError(f"Effective batch size for {dim} must be 16")


def completed(folder):
    """Older results are NOT considered complete unless all four new tests exist."""
    required = [folder / "final_model_selection.csv", folder / "cv_summary.json"]
    for criterion in SELECTION_METRICS:
        report = folder / "independent_tests" / criterion
        required.extend([
            folder / f"final_best_{criterion}_model.pth",
            report / "test_metrics_full.json",
            report / "final_test_results.json",
            report / "test_metrics_macro_micro_ci95.csv",
            report / "thresholds_applied.json",
            folder / "validation_threshold_search" / criterion / "selected_thresholds.csv",
        ])
    return all(p.is_file() for p in required)


def collect_results(feature_dim, folder):
    rows = []
    for criterion in SELECTION_METRICS:
        report = folder / "independent_tests" / criterion
        test = json.loads((report / "test_metrics_full.json").read_text(encoding="utf-8"))
        final = json.loads((report / "final_test_results.json").read_text(encoding="utf-8"))
        if final["selection_metric"] != criterion:
            raise ValueError(f"Selection criterion mismatch at {report}")
        if int(final["feature_dim"]) != feature_dim or int(final["image_size"]) != FIXED_IMAGE_SIZE:
            raise ValueError(f"Wrong image/feature dimensions at {report}")
        row = {
            "image_size": FIXED_IMAGE_SIZE,
            "feature_dim": feature_dim,
            "selection_metric": criterion,
            "micro_batch_size": BATCH_SIZE_BY_FEATURE_DIM[feature_dim],
            "accumulation_steps": ACCUMULATION_BY_FEATURE_DIM[feature_dim],
            "effective_batch_size": BATCH_SIZE_BY_FEATURE_DIM[feature_dim]
                                    * ACCUMULATION_BY_FEATURE_DIM[feature_dim],
            "selected_fold": int(final["winning_fold"]),
            "selected_epoch": int(final["winning_epoch"]),
        }
        for level in ("image", "protein"):
            for metric in METRICS:
                row[f"test_{level}_{metric}"] = test[level].get(metric, np.nan)
        rows.append(row)
    return rows


def plot_feature_dimension_comparison(df, level, average, criterion, path):
    """Each chart: three dimensions on x, and AUC/F1 bars for one selector."""
    sub = df.loc[df["selection_metric"] == criterion].sort_values("feature_dim")
    if len(sub) != len(FEATURE_DIMS):
        raise ValueError(f"Missing some dimensions for {criterion}")
    auc_key = f"test_{level}_auc_{average}"
    f1_key = f"test_{level}_f1_{average}"
    x = np.arange(len(sub))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.5, 5.1))
    bars1 = ax.bar(x - w / 2, sub[auc_key], w,
                   label=f"{average.title()} AUC", color="#427DAA")
    bars2 = ax.bar(x + w / 2, sub[f1_key], w,
                   label=f"{average.title()} F1", color="#E6A056")
    for bars in (bars1, bars2):
        for bar in bars:
            y = bar.get_height()
            if np.isfinite(y):
                ax.annotate(
                    f"{y:.4f}", (bar.get_x() + bar.get_width() / 2, y),
                    textcoords="offset points", xytext=(0, 4),
                    ha="center", va="bottom", fontsize=9
                )
    ax.set_xticks(x, [str(i) for i in sub["feature_dim"]])
    ax.set_xlabel("Feature dimension")
    ax.set_ylabel("Independent test score")
    ax.set_title(
        f"{level.title()}-level {average.title()} AUC and F1\n"
        f"Checkpoint selected by: {criterion.replace('_', ' ').title()}"
    )
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def save_long_metrics(df, output_path):
    rows = []
    for _, src in df.iterrows():
        for level in ("image", "protein"):
            record = {
                "image_size": int(src["image_size"]),
                "feature_dim": int(src["feature_dim"]),
                "selection_metric": src["selection_metric"],
                "level": level,
                "micro_batch_size": int(src["micro_batch_size"]),
                "accumulation_steps": int(src["accumulation_steps"]),
                "effective_batch_size": int(src["effective_batch_size"]),
            }
            for metric in METRICS:
                record[metric] = src[f"test_{level}_{metric}"]
            rows.append(record)
    pd.DataFrame(rows).to_csv(
        output_path, index=False, encoding="utf-8-sig"
    )


def main():
    validate_configuration()
    ROOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for dim in FEATURE_DIMS:
        folder = ROOT_OUTPUT_DIR / f"feature_dim_{dim}"
        folder.mkdir(parents=True, exist_ok=True)
        if SKIP_COMPLETED_SIZE and completed(folder):
            print(f"FEATURE_DIM={dim}: reusing completed four-model results", flush=True)
        else:
            experiment.IMAGE_SIZE = FIXED_IMAGE_SIZE
            experiment.FEATURE_DIM = dim
            experiment.BATCH_SIZE = BATCH_SIZE_BY_FEATURE_DIM[dim]
            experiment.ACCUMULATION_STEPS = ACCUMULATION_BY_FEATURE_DIM[dim]
            experiment.OUTPUT_DIR = folder
            print(f"\n=== FEATURE_DIM={dim}, IMAGE_SIZE={FIXED_IMAGE_SIZE}, "
                  f"physical_batch={experiment.BATCH_SIZE}, "
                  f"grad_accum={experiment.ACCUMULATION_STEPS} ===", flush=True)
            experiment.main()
        all_rows.extend(collect_results(dim, folder))
        pd.DataFrame(all_rows).to_csv(
            ROOT_OUTPUT_DIR / "four_selectors_partial.csv",
            index=False, encoding="utf-8-sig"
        )

    df = pd.DataFrame(all_rows).sort_values(
        ["selection_metric", "feature_dim"]
    ).reset_index(drop=True)
    df.to_csv(
        ROOT_OUTPUT_DIR / "four_selectors_three_feature_dims.csv",
        index=False, encoding="utf-8-sig"
    )
    save_long_metrics(
        df, ROOT_OUTPUT_DIR / "four_selectors_three_feature_dims_long.csv"
    )

    # Save thresholds for each feature dimension x selector x class (3 x 4 x 7).
    threshold_tables = []
    for dim in FEATURE_DIMS:
        for criterion in SELECTION_METRICS:
            csv_path = (ROOT_OUTPUT_DIR / f"feature_dim_{dim}"
                        / "validation_threshold_search" / criterion
                        / "selected_thresholds.csv")
            table = pd.read_csv(csv_path, encoding="utf-8-sig")
            table.insert(0, "feature_dim", dim)
            table.insert(1, "selection_metric", criterion)
            threshold_tables.append(table)
    pd.concat(threshold_tables, ignore_index=True).to_csv(
        ROOT_OUTPUT_DIR / "three_dims_four_selectors_all_class_thresholds.csv",
        index=False, encoding="utf-8-sig"
    )

    # Preserve old macro-AUC selected comparison filenames (for backwards compatibility).
    primary = df.loc[df["selection_metric"] == "protein_auc_macro"].sort_values("feature_dim")
    primary.to_csv(
        ROOT_OUTPUT_DIR / "feature_dimension_comparison.csv",
        index=False, encoding="utf-8-sig"
    )

    for criterion in SELECTION_METRICS:
        for level in ("protein", "image"):
            for avg in ("macro", "micro"):
                filename = f"feature_dims_{criterion}_{level}_{avg}_auc_f1.png"
                plot_feature_dimension_comparison(
                    df, level, avg, criterion, ROOT_OUTPUT_DIR / filename
                )
                if criterion == "protein_auc_macro":
                    # Original diagram names point to the Macro-AUC-selected model.
                    plot_feature_dimension_comparison(
                        df, level, avg, criterion,
                        ROOT_OUTPUT_DIR
                        / f"feature_dimension_comparison_{level}_{avg}_auc_f1.png"
                    )

    print("\n=== ALL FEATURE DIMENSIONS AND MODEL SELECTION CRITERIA COMPLETED ===")
    print(df[[
        "feature_dim", "selection_metric", "selected_fold", "selected_epoch",
        "test_protein_auc_macro", "test_protein_auc_micro",
        "test_protein_f1_macro", "test_protein_f1_micro"
    ]].to_string(index=False))
    print("Output:", ROOT_OUTPUT_DIR)


if __name__ == "__main__":
    main()
