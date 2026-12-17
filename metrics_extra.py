# -*- coding: utf-8 -*-
"""Multi-label image/protein reporting with protein-cluster bootstrap intervals."""
import numpy as np
import pandas as pd
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, precision_recall_curve, auc)

METRIC_NAMES = ("precision", "recall", "f1", "auc", "pr_auc")
AVERAGES = ("macro", "micro")

def safe_auc(y, score):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, score))

def safe_pr_auc(y, score):
    """Area under linearly interpolated PR curve (trapezoidal PR-AUC), not AP."""
    y=np.asarray(y,dtype=int)
    if np.unique(y).size < 2:
        return np.nan
    precision, recall, _ = precision_recall_curve(y, score)
    return float(auc(recall, precision))

def summary_metrics(y, prob, threshold=0.5):
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    if y.ndim != 2 or prob.shape != y.shape or not np.isfinite(prob).all():
        raise ValueError("Expected aligned finite multi-label arrays [n_samples, n_classes].")
    pred = (prob >= threshold).astype(int)
    metrics = {"n_samples": len(y),
               "n_labels": y.shape[1],
               "support_total_positive": int(y.sum()),
               "support_total_negative": int((1-y).sum())}
    for avg in ("macro", "micro"):
        for key, func in (("precision", precision_score),
                          ("recall", recall_score), ("f1", f1_score)):
            metrics[f"{key}_{avg}"] = float(func(y, pred, average=avg, zero_division=0))
    auc_values = [safe_auc(y[:, j], prob[:, j]) for j in range(y.shape[1])]
    valid = np.isfinite(auc_values)
    metrics["auc_valid_classes"] = int(valid.sum())
    metrics["auc_macro"] = float(np.nanmean(auc_values)) if valid.any() else np.nan
    metrics["auc_micro"] = safe_auc(y.reshape(-1), prob.reshape(-1))
    pr_values = [safe_pr_auc(y[:,j], prob[:,j]) for j in range(y.shape[1])]
    valid_pr = np.isfinite(pr_values)
    metrics["pr_auc_valid_classes"] = int(valid_pr.sum())
    metrics["pr_auc_macro"] = float(np.nanmean(pr_values)) if valid_pr.any() else np.nan
    metrics["pr_auc_micro"] = safe_pr_auc(y.reshape(-1), prob.reshape(-1))
    return metrics

def per_class_metrics(y, prob, names, threshold=0.5):
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    result = []
    for j, name in enumerate(names):
        tn, fp, fn, tp = confusion_matrix(y[:, j], pred[:, j], labels=[0,1]).ravel()
        result.append({
            "class": name, "support_positive": int(y[:, j].sum()),
            "support_negative": int((1-y[:, j]).sum()),
            "precision": float(precision_score(y[:, j], pred[:, j], zero_division=0)),
            "recall": float(recall_score(y[:, j], pred[:, j], zero_division=0)),
            "f1": float(f1_score(y[:, j], pred[:, j], zero_division=0)),
            "auc": safe_auc(y[:, j], prob[:, j]),
            "pr_auc": safe_pr_auc(y[:, j], prob[:, j]),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)
        })
    return pd.DataFrame(result)

def bootstrap_cluster_ci(y, prob, protein_ids, names, reps=300, seed=2026, threshold=0.5):
    """Percentile 95% intervals from resampling proteins with replacement.
    For image-level data, the sampled cluster carries ALL images belonging to the protein.
    For protein-level data, there is one row per protein.
    AUC bootstrap iterations with no both-class support are excluded separately.
    """
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    group = np.asarray(protein_ids).astype(str)
    if not (len(y)==len(prob)==len(group)):
        raise ValueError("Cluster bootstrap inputs are not aligned.")
    groups = np.unique(group)
    indices = [np.flatnonzero(group==g) for g in groups]
    rng = np.random.default_rng(seed)
    point = summary_metrics(y, prob, threshold)
    class_point = per_class_metrics(y, prob, names, threshold).set_index("class")
    keys = [f"{metric}_{avg}" for metric in METRIC_NAMES for avg in AVERAGES]
    point_keys = keys + ["n_samples", "support_total_positive", "support_total_negative"]
    class_keys = ("precision","recall","f1","auc","pr_auc","support_positive","support_negative")
    dist = {key: [] for key in point_keys}
    class_dist = {(name,key): [] for name in names for key in class_keys}
    for _ in range(reps):
        chosen = rng.integers(0, len(groups), size=len(groups))
        sample_idx = np.concatenate([indices[k] for k in chosen])
        yy, pp = y[sample_idx], prob[sample_idx]
        scores = summary_metrics(yy, pp, threshold)
        for key in point_keys:
            dist[key].append(scores[key])
        cs = per_class_metrics(yy, pp, names, threshold).set_index("class")
        for name in names:
            for key in class_keys:
                class_dist[(name,key)].append(cs.at[name,key])
    def interval(values):
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if len(finite) < max(30, reps//4):
            return (np.nan, np.nan, len(finite))
        lo, hi = np.percentile(finite, [2.5,97.5])
        return float(lo), float(hi), len(finite)
    overall_rows = []
    for key in point_keys:
        lo,hi,valid = interval(dist[key])
        overall_rows.append({"metric":key,"estimate":point[key],"ci95_low":lo,
                             "ci95_high":hi,"bootstrap_valid":valid,
                             "bootstrap_reps":reps})
    class_rows = []
    for name in names:
        for key in class_keys:
            lo,hi,valid=interval(class_dist[(name,key)])
            class_rows.append({"class":name,"metric":key,
                               "estimate":class_point.at[name,key],
                               "ci95_low":lo,"ci95_high":hi,
                               "bootstrap_valid":valid,"bootstrap_reps":reps})
    return pd.DataFrame(overall_rows), pd.DataFrame(class_rows)

def aggregate_proteins(df, y, prob, names, threshold=0.5):
    """Unweighted mean probability pooling across images of the same protein."""
    temp = pd.DataFrame({"protein":df["protein"].astype(str).to_numpy()})
    ycols = [f"y{i}" for i in range(len(names))]
    pcols = [f"prob{i}" for i in range(len(names))]
    for j in range(len(names)):
        temp[ycols[j]]=y[:,j].astype(int)
        temp[pcols[j]]=prob[:,j]
    check=temp.groupby("protein")[ycols].nunique()
    if (check>1).any().any():
        raise ValueError("Same protein has conflicting image-level ground-truth labels.")
    grouped=temp.groupby("protein",sort=True)
    yt=grouped[ycols].first()
    pt=grouped[pcols].mean()
    result=pd.DataFrame({"protein":yt.index.to_numpy(),
                         "n_images":grouped.size().to_numpy()})
    for j,name in enumerate(names):
        result[f"true_{j}_{name}"]=yt.iloc[:,j].to_numpy()
        result[f"prob_{j}_{name}"]=pt.iloc[:,j].to_numpy()
        result[f"pred_{j}_{name}"]=(pt.iloc[:,j].to_numpy()>=threshold).astype(int)
    return yt.to_numpy(dtype=int),pt.to_numpy(dtype=float),result
