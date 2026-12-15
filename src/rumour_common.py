"""Shared helpers for the rumour-classification experiments: the fixed 70/15/15 split and the metrics.

Task: classify every thread (source tweet + its replies) as rumour (1, "true") or non-rumour (0, "false").
The label is used ONLY as the training target; it is never part of any input feature.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 42


def get_splits(seed: int = SPLIT_SEED) -> pd.DataFrame:
    """One row per thread with columns event, thread_id, label, y (1 = rumour) and split (train/val/test).
    Stratified random 70/15/15 split over all 5 events (strata = event x label)."""
    th = pd.read_parquet(ROOT / "pheme-dataframes" / "threads.parquet",
                         columns=["event", "thread_id", "label"]).reset_index(drop=True)
    th["y"] = (th["label"] == "rumours").astype(int)
    strata = th["event"] + "|" + th["label"]
    tr, rest = train_test_split(th.index, test_size=0.30, stratify=strata, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=strata[rest], random_state=seed)
    th["split"] = "train"
    th.loc[va, "split"] = "val"
    th.loc[te, "split"] = "test"
    return th


def best_threshold(y: np.ndarray, prob: np.ndarray) -> float:
    """Decision threshold (on the validation set) that maximises macro-F1."""
    grid = np.arange(0.05, 0.951, 0.01)
    scores = [precision_recall_fscore_support(y, (prob >= t).astype(int), labels=[0, 1],
                                              average="macro", zero_division=0)[2] for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics(y: np.ndarray, prob: np.ndarray, thr: float) -> dict:
    """Accuracy, precision / recall / F1 of the rumour class ("true") and of the non-rumour class ("false"),
    macro averages, ROC-AUC and the confusion matrix."""
    pred = (prob >= thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[1, 0], zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], average="macro", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    try:
        auc = float(roc_auc_score(y, prob))
    except ValueError:
        auc = float("nan")
    return {"threshold": float(thr), "accuracy": float((pred == y).mean()),
            "precision_true": float(p[0]), "recall_true": float(r[0]), "f1_true": float(f[0]),
            "precision_false": float(p[1]), "recall_false": float(r[1]), "f1_false": float(f[1]),
            "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf), "auc": auc,
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "n": int(len(y))}
