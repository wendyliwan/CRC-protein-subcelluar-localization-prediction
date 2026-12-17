# -*- coding: utf-8 -*-
"""Validation-only per-class decision-threshold calibration.

ROC-AUC uses continuous scores; it does not change with a decision threshold.
Select thresholds using F1 subject to valid/nonzero precision, recall and
specificity; AUC is reported for visibility, not used as a fictitious variable.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix

def make_threshold_grid(start=0.3, stop=0.8, step=0.1):
    start, stop, step = float(start), float(stop), float(step)
    if not (0 <= start <= stop <= 1 and step > 0):
        raise ValueError("Threshold range must be within [0, 1] and step > 0")
    return np.round(np.arange(start, stop + step / 2, step), 4)

def evaluate_thresholds(truth, probability, class_name, thresholds, require_specificity=True):
    truth = np.asarray(truth, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if truth.ndim != 1 or probability.shape != truth.shape or not len(truth):
        raise ValueError("One-dimensional nonempty aligned labels/scores are required")
    if not np.isfinite(probability).all():
        raise ValueError("Non-finite probability encountered")
    auc = float(roc_auc_score(truth, probability)) if np.unique(truth).size == 2 else np.nan
    rows = []
    for threshold in thresholds:
        pred = (probability >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0,1]).ravel()
        precision = float(precision_score(truth, pred, zero_division=0))
        recall = float(recall_score(truth, pred, zero_division=0))
        f1 = float(f1_score(truth, pred, zero_division=0))
        specificity = float(tn / (tn + fp)) if tn + fp else np.nan
        positive_predictive = int(pred.sum())
        # Nonzero AUC is required if AUC can be computed; cannot manufacture AUC
        # when validation has only one class.
        valid_auc = np.isfinite(auc) and auc > 0
        feasible = (
            valid_auc and precision > 0 and recall > 0 and f1 > 0 and
            ((np.isfinite(specificity) and specificity > 0) if require_specificity else True)
        )
        rows.append({
            "class": class_name, "threshold": float(threshold), "auc": auc,
            "precision": precision, "recall": recall, "f1": f1,
            "specificity": specificity, "predicted_positive": positive_predictive,
            "support_positive": int(truth.sum()),
            "support_negative": int(len(truth)-truth.sum()),
            "TP":int(tp), "FP":int(fp), "TN":int(tn), "FN":int(fn),
            "feasible": bool(feasible),
        })
    return pd.DataFrame(rows)

def search_class_thresholds(y, probs, names, threshold_grid,
                            default=0.5, require_specificity=True):
    y = np.asarray(y, dtype=int)
    probs = np.asarray(probs, dtype=float)
    if y.ndim != 2 or y.shape != probs.shape or y.shape[1] != len(names):
        raise ValueError("Expected labels/probabilities of shape [n_proteins, n_classes]")
    all_curves, chosen_rows = [], []
    for i, name in enumerate(names):
        curve = evaluate_thresholds(y[:,i], probs[:,i], name, threshold_grid,
                                    require_specificity=require_specificity)
        feasible = curve.loc[curve["feasible"]].copy()
        if len(feasible):
            # AUC is constant across thresholds, so select highest F1 among
            # candidates with nonzero metrics. Ties: balance P/R then closest to 0.5.
            feasible["balance"] = np.minimum(feasible["precision"], feasible["recall"])
            feasible["distance"] = abs(feasible["threshold"] - float(default))
            pick = feasible.sort_values(
                ["f1","balance","distance","threshold"],
                ascending=[False,False,True,True]
            ).iloc[0]
            status = "all_nonzero_constraints_met"
        else:
            # Do NOT report a failed constraint as met. If a class is absent
            # or genuinely impossible to predict positively, use default.
            eligible = curve.loc[
                (curve["precision"] > 0) & (curve["recall"] > 0) & (curve["f1"] > 0)
            ].copy()
            if len(eligible):
                eligible["distance"] = abs(eligible["threshold"] - float(default))
                pick = eligible.sort_values(
                    ["f1","distance","threshold"], ascending=[False,True,True]
                ).iloc[0]
                status = "fallback_positive_f1_constraints_not_all_met"
            else:
                curve["distance"] = abs(curve["threshold"] - float(default))
                pick = curve.sort_values(["distance","threshold"]).iloc[0]
                status = "fallback_no_positive_f1"
        chosen = pick.to_dict()
        chosen["selection_status"] = status
        chosen["feasible_candidates"] = int(curve["feasible"].sum())
        chosen_rows.append(chosen)
        all_curves.append(curve)
    return pd.DataFrame(chosen_rows), pd.concat(all_curves,ignore_index=True)

def threshold_vector_from_table(table, names):
    by_class = table.set_index("class")["threshold"]
    missing = [name for name in names if name not in by_class.index]
    if missing:
        raise ValueError("Missing class threshold(s): "+repr(missing))
    return by_class.loc[list(names)].to_numpy(dtype=float)

def safe_class_slug(name, index):
    return f"{index:02d}_" + re.sub(r"[^a-zA-Z0-9]+","_",name).strip("_").lower()

def save_threshold_sweep(selected, curves, class_names, output_dir, title_prefix=""):
    """Two VALIDATION curves per class: threshold-vs-AUC and threshold-vs-F1."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    selected.to_csv(output_dir / "selected_thresholds.csv",
                    index=False,encoding="utf-8-sig")
    curves.to_csv(output_dir / "threshold_sweep_all_classes.csv",
                  index=False,encoding="utf-8-sig")
    selected_idx = selected.set_index("class")
    for i,name in enumerate(class_names):
        rows = curves.loc[curves["class"]==name].sort_values("threshold")
        threshold = float(selected_idx.at[name,"threshold"])
        for metric in ("auc","f1"):
            fig,ax=plt.subplots(figsize=(7.4,4.8))
            ax.plot(rows["threshold"],rows[metric],marker=".",markersize=3,
                    linewidth=1.7,label=metric.upper() if metric=="auc" else "F1")
            ax.axvline(threshold,linestyle="--",color="#DE8B2F",
                       label=f"Selected threshold={threshold:.2f}")
            ax.set(
                xlabel="Prediction threshold",
                ylabel="ROC-AUC" if metric=="auc" else "F1 score",
                title=f"{title_prefix} {name}: Threshold vs {metric.upper()}"
            )
            ax.set_xlim(float(rows["threshold"].min()),float(rows["threshold"].max()))
            ax.set_ylim(0,1.05)
            ax.grid(alpha=0.2)
            if metric=="auc":
                ax.text(0.03,0.06,"ROC-AUC is threshold-independent",
                        transform=ax.transAxes,fontsize=9,color="#555555")
            ax.legend(loc="best")
            fig.tight_layout()
            fig.savefig(output_dir/f"{safe_class_slug(name,i)}_threshold_{metric}.png",dpi=220)
            plt.close(fig)
