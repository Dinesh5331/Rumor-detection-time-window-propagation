"""Does Jaccard help the similarity find tweets that make the SAME KIND OF CLAIM?  (similarity-quality check)

Unit: source tweets of TRAIN threads only, compared inside the same final window (where the clusters are formed).
Quality measure: leave-one-out nearest-neighbour label agreement -- for each source tweet, the label of its most similar
other source tweet (in the window) equals its own label. Labels are used here ONLY to judge a similarity function, on the
train split only; they are not used to build any model feature. Also a 5-NN majority vote.
Compared: cosine, Jaccard alone (J0 word set, J_idf weighted), and hybrids alpha*J + (1-alpha)*cosine for alpha in {0.15, 0.3, 0.5},
plus a window-normalised Jaccard (J divided by its 99th percentile in the window, clipped to 1) so that J spans a range comparable to cosine.

Usage (from D:\\Research): venv\\Scripts\\python.exe src/jaccard_claim_study.py -> pheme-results/jaccard_claim_study.csv
"""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp_

from jaccard_study import ROOT, cleaned, stem, words
from rumour_common import get_splits

sys.stdout.reconfigure(encoding="utf-8")


def binary_matrix(sets):
    vocab, rows, cols = {}, [], []
    for i, s in enumerate(sets):
        for w in s:
            rows.append(i)
            cols.append(vocab.setdefault(w, len(vocab)))
    return sp_.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(sets), max(len(vocab), 1))), vocab


def jaccard_matrix(sets, weights=None):
    B, vocab = binary_matrix(sets)
    w = np.ones(B.shape[1], dtype=np.float32)
    if weights is not None:
        for t, i in vocab.items():
            w[i] = weights.get(t, 0.0)
    Bw = B.multiply(w[None, :]).tocsr()
    inter = (Bw @ B.T).toarray()
    size = np.asarray(Bw.sum(1)).ravel()
    union = size[:, None] + size[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def main():
    sp = get_splits()
    tw = pd.read_parquet(ROOT / "pheme-dataframes" / "tweets.parquet", columns=["event", "tweet_id", "thread_id", "tweet_type", "text"])
    emb = np.load(ROOT / "pheme-embeddings" / "minilm_l6_v2.npy").astype(np.float32)
    nc = pd.read_parquet(ROOT / "pheme-clusters" / "final_r4" / "node_clusters.parquet", columns=["tweet_id", "window_id"])
    tw = tw.assign(row=np.arange(len(tw))).merge(nc, on="tweet_id", how="left")
    src = tw[tw.tweet_type == "source"].merge(sp[["event", "thread_id", "y", "split"]], on=["event", "thread_id"])
    src = src[src.split == "train"]
    # event-level IDF over all tweets of the event (text only)
    idf = {}
    for ev, g in tw.groupby("event"):
        sets = [frozenset(stem(w) for w in words(x)) for x in g.text]
        df = Counter(w for s in sets for w in s)
        idf[ev] = {w: np.log(len(sets) / c) for w, c in df.items()}
    names = ["cosine", "J0", "J_idf", "hyb_J0_a0.15", "hyb_J0_a0.30", "hyb_J0_a0.50", "hyb_Jidf_a0.15", "hyb_Jidf_a0.30", "hyb_Jidf_a0.50",
             "hyb_Jnorm_a0.15", "hyb_Jnorm_a0.30", "hyb_Jnorm_a0.50"]
    hit1 = {n: 0 for n in names}
    hit5 = {n: 0 for n in names}
    total = 0
    for (ev, wid), g in src.groupby(["event", "window_id"]):
        if len(g) < 20:
            continue
        E = emb[g.row.values]
        cos = E @ E.T
        sets0 = [frozenset(words(x)) for x in g.text]
        sets_s = [frozenset(stem(w) for w in words(x)) for x in g.text]
        j0 = jaccard_matrix(sets0)
        ji = jaccard_matrix(sets_s, idf[ev])
        p99 = np.percentile(ji[np.triu_indices(len(g), 1)], 99) or 1.0
        jn = np.clip(ji / p99, 0, 1)
        mats = {"cosine": cos, "J0": j0, "J_idf": ji}
        for a in (0.15, 0.30, 0.50):
            mats[f"hyb_J0_a{a:.2f}"] = a * j0 + (1 - a) * cos
            mats[f"hyb_Jidf_a{a:.2f}"] = a * ji + (1 - a) * cos
            mats[f"hyb_Jnorm_a{a:.2f}"] = a * jn + (1 - a) * cos
        y = g.y.values
        for n, M in mats.items():
            M = M.copy()
            np.fill_diagonal(M, -np.inf)
            order = np.argsort(-M, axis=1)[:, :5]
            hit1[n] += int((y[order[:, 0]] == y).sum())
            hit5[n] += int(((y[order].mean(1) >= 0.5).astype(int) == y).sum())
        total += len(g)
    res = pd.DataFrame({"similarity": names, "1NN_label_agreement": [hit1[n] / total for n in names], "5NN_vote_agreement": [hit5[n] / total for n in names]})
    res.to_csv(ROOT / "pheme-results" / "jaccard_claim_study.csv", index=False, encoding="utf-8-sig")
    print(f"train source tweets evaluated: {total}")
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
