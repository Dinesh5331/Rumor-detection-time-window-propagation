"""Simple baselines on the same 70/15/15 split as train_rumour_gnn.py (no graph, no clusters):
    lr_source : logistic regression on the MiniLM embedding of the source tweet only
    lr_thread : logistic regression on [source embedding, mean embedding of the whole thread, log #tweets]
Decision threshold is tuned on validation only. Writes pheme-results/runs/baseline_<name>.parquet.
Usage (from D:\\Research): venv\\Scripts\\python.exe src/baseline_rumour_lr.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from rumour_common import ROOT, best_threshold, get_splits, metrics

sys.stdout.reconfigure(encoding="utf-8")


def main():
    sp = get_splits()
    tw = pd.read_parquet(ROOT / "pheme-dataframes" / "tweets.parquet", columns=["event", "thread_id", "tweet_type"])
    emb = np.load(ROOT / "pheme-embeddings" / "minilm_l6_v2.npy").astype(np.float32)
    g = pd.Series(np.arange(len(tw))).groupby([tw["event"].values, tw["thread_id"].values]).indices
    src, mean, cnt = [], [], []
    is_src = tw["tweet_type"].values == "source"
    for ev, th in zip(sp["event"], sp["thread_id"]):
        rows = g[(ev, th)]
        s = rows[is_src[rows]]
        src.append(emb[s[0] if len(s) else rows[0]])
        mean.append(emb[rows].mean(0))
        cnt.append(np.log1p(len(rows)))
    src, mean, cnt = np.array(src), np.array(mean), np.array(cnt)[:, None]
    feats = {"lr_source": src, "lr_thread": np.hstack([src, mean, cnt])}
    (ROOT / "pheme-results" / "runs").mkdir(parents=True, exist_ok=True)
    for name, X in feats.items():
        m = {s: (sp["split"] == s).values for s in ("train", "val", "test")}
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X[m["train"]], sp["y"][m["train"]])
        pv, pt = clf.predict_proba(X[m["val"]])[:, 1], clf.predict_proba(X[m["test"]])[:, 1]
        thr = best_threshold(sp["y"][m["val"]].values, pv)
        row = {"tag": f"baseline_{name}", "model": "logreg", "seed": 0, "use_cluster": False, "use_window": False}
        for nm, yy, pp, t in (("val", sp["y"][m["val"]].values, pv, thr), ("test", sp["y"][m["test"]].values, pt, thr),
                              ("test@0.5", sp["y"][m["test"]].values, pt, 0.5)):
            for k, v in metrics(yy, pp, t).items():
                row[f"{nm}_{k}"] = v
        pd.DataFrame([row]).to_parquet(ROOT / "pheme-results" / "runs" / f"baseline_{name}.parquet", index=False)
        print(f"{name}: val macro-F1 {row['val_macro_f1']:.4f} | test acc {row['test_accuracy']:.4f} "
              f"F1(true) {row['test_f1_true']:.4f} F1(false) {row['test_f1_false']:.4f} macro-F1 {row['test_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
