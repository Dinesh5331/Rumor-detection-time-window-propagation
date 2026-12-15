"""Which Jaccard definition gives the hybrid similarity real signal?  (label-free study, no rumour labels used)

The hybrid score is  sim = alpha * Jaccard + beta * cosine  (beta = 0.85, alpha = 0.15). With the original word-set Jaccard
(J0) the mean value over tweet pairs of a window is ~0.007, so alpha*J0 is ~0.001 and the hybrid is practically pure cosine.
Here we compare Jaccard variants by an intrinsic test on the FINAL windows: can a similarity separate pairs of tweets from
the SAME conversation (same thread, same window) from pairs of different threads? (Replies discuss the claim of their source
tweet, so same-thread = related.) Reported: AUC for each Jaccard alone, for cosine, and for the hybrid built with each Jaccard;
mean values; how much the Jaccard term moves edge decisions at the 0.4 threshold.

Variants
  J0       original: stop-word-free word set (URLs / @mentions removed)
  J_stem   same words after light stemming
  J_bi     stemmed words + word bigrams
  J_char4  character 4-gram shingles of the cleaned text
  J_idf    IDF-weighted set Jaccard of stemmed words:  sum w(A&B) / sum w(A|B), w = log(N/df) over the event's tweets
  J_idfall same as J_idf but stop words kept (their IDF weight is ~0, so they cannot dominate)

Usage (from D:\\Research): venv\\Scripts\\python.exe src/jaccard_study.py   -> pheme-results/jaccard_study.csv
"""

from __future__ import annotations

import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
URL, MENTION, WORD, NONALNUM = re.compile(r"https?://\S+|www\.\S+"), re.compile(r"@\w+"), re.compile(r"[a-z0-9]+"), re.compile(r"[^a-z0-9]+")
STOP = set(ENGLISH_STOP_WORDS) | {"rt", "amp"}
EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")


def cleaned(t):
    return MENTION.sub(" ", URL.sub(" ", (t or "").lower()))


def stem(w):
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 5:
        return w[:-3]
    if w.endswith(("ed", "es")) and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and len(w) > 3 and not w.endswith("ss"):
        return w[:-1]
    return w


def words(t, drop_stop=True):
    return [w for w in WORD.findall(cleaned(t)) if len(w) > 1 and (not drop_stop or w not in STOP)]


def jacc(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def wjacc(a, b, w):
    u = sum(w.get(x, 0.0) for x in a | b)
    return sum(w.get(x, 0.0) for x in a & b) / u if u > 0 else 0.0


def main():
    tw = pd.read_parquet(ROOT / "pheme-dataframes" / "tweets.parquet", columns=["event", "tweet_id", "thread_id", "text"])
    emb = np.load(ROOT / "pheme-embeddings" / "minilm_l6_v2.npy").astype(np.float32)
    nc = pd.read_parquet(ROOT / "pheme-clusters" / "final_r4" / "node_clusters.parquet", columns=["tweet_id", "window_id"])
    tw = tw.assign(row=np.arange(len(tw))).merge(nc, on="tweet_id", how="left")
    rng = np.random.default_rng(0)
    rows, all_scores = [], []
    for ev in EVENTS:
        t = tw[tw.event == ev]
        # event-level document frequencies for the IDF weights
        sets_stem = {r: frozenset(stem(w) for w in words(x)) for r, x in zip(t.row, t.text)}
        sets_all = {r: frozenset(stem(w) for w in words(x, drop_stop=False)) for r, x in zip(t.row, t.text)}
        N = len(t)
        df_s, df_a = Counter(w for s in sets_stem.values() for w in s), Counter(w for s in sets_all.values() for w in s)
        w_s = {w: np.log(N / c) for w, c in df_s.items()}
        w_a = {w: np.log(N / c) for w, c in df_a.items()}
        base = {r: frozenset(words(x)) for r, x in zip(t.row, t.text)}
        bi = {r: frozenset(stem(w) for w in words(x)) | frozenset(a + "_" + b for a, b in zip(words(x), words(x)[1:])) for r, x in zip(t.row, t.text)}
        ch = {}
        for r, x in zip(t.row, t.text):
            s = NONALNUM.sub(" ", cleaned(x)).strip()
            ch[r] = frozenset(s[i:i + 4] for i in range(max(len(s) - 3, 0)))
        # pairs: balanced same-thread / different-thread pairs inside the 4 biggest windows of the event
        win_sizes = t.groupby("window_id").size().sort_values(ascending=False)
        pairs = []
        for wid in win_sizes.index[:4]:
            g = t[t.window_id == wid]
            by_thr = {k: v.row.values for k, v in g.groupby("thread_id") if len(v) >= 2}
            if not by_thr:
                continue
            keys = list(by_thr)
            rows_all = g.row.values
            thr_of = dict(zip(g.row, g.thread_id))
            for _ in range(2500):
                k = keys[rng.integers(len(keys))]
                i, j = rng.choice(by_thr[k], 2, replace=False)
                pairs.append((i, j, 1))
                a = rows_all[rng.integers(len(rows_all))]
                b = rows_all[rng.integers(len(rows_all))]
                if thr_of[a] != thr_of[b]:
                    pairs.append((a, b, 0))
        for i, j, y in pairs:
            cos = float(emb[i] @ emb[j])
            sc = {"event": ev, "y": y, "cosine": cos, "J0": jacc(base[i], base[j]), "J_stem": jacc(sets_stem[i], sets_stem[j]),
                  "J_bi": jacc(bi[i], bi[j]), "J_char4": jacc(ch[i], ch[j]), "J_idf": wjacc(sets_stem[i], sets_stem[j], w_s),
                  "J_idfall": wjacc(sets_all[i], sets_all[j], w_a)}
            all_scores.append(sc)
        print(f"{ev}: {len(pairs)} pairs", flush=True)
    d = pd.DataFrame(all_scores)
    J = ["J0", "J_stem", "J_bi", "J_char4", "J_idf", "J_idfall"]
    out = []
    pos, neg = d[d.y == 1], d[d.y == 0]
    out.append({"score": "cosine", "auc_alone": roc_auc_score(d.y, d.cosine), "mean_same_thread": pos.cosine.mean(), "mean_diff_thread": neg.cosine.mean()})
    for j in J:
        h = 0.15 * d[j] + 0.85 * d.cosine
        flips = ((h > 0.4) != (0.85 * d.cosine > 0.4)).mean()
        out.append({"score": j, "auc_alone": roc_auc_score(d.y, d[j]), "mean_same_thread": pos[j].mean(), "mean_diff_thread": neg[j].mean(),
                    "share_pairs_J>0_same": (pos[j] > 0).mean(), "auc_hybrid_a0.15": roc_auc_score(d.y, h),
                    "auc_hybrid_a0.30": roc_auc_score(d.y, 0.3 * d[j] + 0.7 * d.cosine), "edge_decisions_flipped_by_J": flips})
    res = pd.DataFrame(out)
    res.to_csv(ROOT / "pheme-results" / "jaccard_study.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(f"\npairs: {len(d)} ({int(d.y.sum())} same-thread / {int((1 - d.y).sum())} different-thread)")
    print(res.round(4).to_string(index=False))
    print("\nper event, AUC of hybrid(alpha=0.15) vs cosine:")
    for ev in EVENTS:
        e = d[d.event == ev]
        print(f"  {ev:18} cosine {roc_auc_score(e.y, e.cosine):.4f} | " + " ".join(f"{j} {roc_auc_score(e.y, 0.15 * e[j] + 0.85 * e.cosine):.4f}" for j in J))


if __name__ == "__main__":
    main()
