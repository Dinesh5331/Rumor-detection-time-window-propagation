"""TF-IDF + logistic regression thread classifier (text only, no graph) on the same 70/15/15 split.

Features: word 1-2-gram TF-IDF of the SOURCE tweet and, separately, of the concatenated REPLIES (first --replies
replies, time order), URLs -> "http", @mentions -> "@user". Labels are only the training target. Writes predictions in
the same format as the GNN (pheme-results/preds/<tag>_seed0[_val].parquet) so evaluate_per_event.py can blend it.
Usage (from D:\\Research): venv\\Scripts\\python.exe src/tfidf_text_model.py [--tag tfidf_lr] [--C 4]
"""

from __future__ import annotations

import argparse
import re
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp_
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from rumour_common import ROOT, best_threshold, get_splits, metrics

sys.stdout.reconfigure(encoding="utf-8")
URL, MENTION = re.compile(r"https?://\S+|www\.\S+"), re.compile(r"@\w+")


def clean(t):
    return MENTION.sub("@user", URL.sub("http", (t or "").lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="tfidf_lr")
    ap.add_argument("--C", type=float, default=4.0)
    ap.add_argument("--replies", type=int, default=10)
    a = ap.parse_args()
    sp = get_splits()
    tw = pd.read_parquet(ROOT / "pheme-dataframes" / "tweets.parquet", columns=["event", "thread_id", "tweet_type", "text"])
    g = pd.Series(np.arange(len(tw))).groupby([tw["event"].values, tw["thread_id"].values]).indices
    is_src, texts = tw["tweet_type"].values == "source", tw["text"].values
    src_t, rep_t = [], []
    for ev, th in zip(sp["event"], sp["thread_id"]):
        rows = g[(ev, th)]
        s = rows[is_src[rows]]
        src_t.append(clean(texts[s[0]]) if len(s) else "")
        rep_t.append(" ".join(clean(texts[r]) for r in rows[~is_src[rows]][:a.replies]))
    m = {s: (sp["split"] == s).values for s in ("train", "val", "test")}
    v1 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(np.array(src_t)[m["train"]])
    v2 = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(np.array(rep_t)[m["train"]])
    X = sp_.hstack([v1.transform(src_t), v2.transform(rep_t)]).tocsr()
    y = sp["y"].values
    clf = LogisticRegression(C=a.C, max_iter=3000, class_weight="balanced").fit(X[m["train"]], y[m["train"]])
    pv, pt = clf.predict_proba(X[m["val"]])[:, 1], clf.predict_proba(X[m["test"]])[:, 1]
    thr = best_threshold(y[m["val"]], pv)
    cols = ["event", "thread_id", "label", "y"]
    out = ROOT / "pheme-results" / "preds"
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "pheme-results" / "runs").mkdir(parents=True, exist_ok=True)
    sp[m["test"]][cols].assign(prob=pt).to_parquet(out / f"{a.tag}_seed0.parquet", index=False)
    sp[m["val"]][cols].assign(prob=pv).to_parquet(out / f"{a.tag}_seed0_val.parquet", index=False)
    row = {"tag": a.tag, "model": "tfidf-logreg", "seed": 0, "use_cluster": False, "use_window": False}
    for nm, yy, pp, t in (("val", y[m["val"]], pv, thr), ("test", y[m["test"]], pt, thr), ("test@0.5", y[m["test"]], pt, 0.5)):
        for k, v in metrics(yy, pp, t).items():
            row[f"{nm}_{k}"] = v
    pd.DataFrame([row]).to_parquet(ROOT / "pheme-results" / "runs" / f"{a.tag}.parquet", index=False)
    print(f"{a.tag}: val macro-F1 {row['val_macro_f1']:.4f} | test acc {row['test_accuracy']:.4f} AUC {row['test_auc']:.4f} "
          f"F1(true) {row['test_f1_true']:.4f} F1(false) {row['test_f1_false']:.4f}")


if __name__ == "__main__":
    main()
