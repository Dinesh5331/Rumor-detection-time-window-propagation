"""SIDE BRANCH of build_hybrid_mcl.py: same method, plus a sparse MCL so that big windows are not skipped.

The main pipeline (build_hybrid_mcl.py, pheme-clusters/) is untouched. This script writes only to
pheme-clusters-sparse/. With --mcl auto (default) windows up to 11,000 tweets use the original dense code,
so their clusters are identical; bigger windows use the sparse implementation (checked: identical edges and
clusters, ARI 1.0, against dense on 9 windows of 137-6,997 tweets).

Hybrid semantic graph + Markov clustering (MCL) per time window, from the dataframes.

Hybrid similarity (user-specified formula):
    sim(t1, t2) = alpha * Jaccard(t1, t2) + beta * cosine(t1, t2),   beta = 0.85, alpha = 1 - beta = 0.15
    - cosine : MiniLM-L6-v2 sentence embeddings (pheme-embeddings/minilm_l6_v2.npy)
    - Jaccard: word sets (lower-cased, URLs / @mentions / "rt" removed, English stop words removed)
    Edge between two tweets of the same window when sim > threshold (0.4, as in the cosine-only graph).
MCL (Markov clustering) is then run on the weighted hybrid graph of each window.
Windows above --dense-max (11,000) tweets use the sparse implementation (blockwise similarity + scipy-sparse MCL,
same algorithm and parameters), so no window is skipped; --mcl dense/sparse forces one implementation.

Window schemes (--scheme):
    fixed3  : the 3-hour windows (win_3 in tweets.parquet)
    dynamic : adaptive windows. Start from the 3-hour bins and merge consecutive bins until the window
              holds >= --min-tweets tweets (200) or spans --max-bins bins (8 = 24 h). Burst bins are never
              split, so bursts keep 3-hour resolution while quiet periods are merged up to a day.

Output: pheme-clusters-sparse/<scheme>_r<inflation>/   (+ _t<threshold> if != 0.4, + _m<min>_b<bins> if != 200/8)
    node_clusters.parquet   event, tweet_id, window_id, cluster_id (unique per event+window), cluster_size
    windows.parquet/.csv    one row per window: time span, nodes, hybrid edges, density, clusters, ...
    hybrid_edges/<event>/<window_id>.parquet   src, tgt (1-based index in the window), sim, cosine, jaccard

Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/build_hybrid_mcl_sparse.py --scheme dynamic
    venv\\Scripts\\python.exe src/build_hybrid_mcl_sparse.py --scheme fixed3 --inflation 2.0
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")
URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
WORD = re.compile(r"[a-z0-9]+")
STOP = set(ENGLISH_STOP_WORDS) | {"rt", "amp"}


def tokens(text: str) -> frozenset:
    t = MENTION.sub(" ", URL.sub(" ", (text or "").lower()))
    return frozenset(w for w in WORD.findall(t) if len(w) > 1 and w not in STOP)


def stem(w: str) -> str:
    """Light suffix stripping (plural / -ing / -ed) so that 'dead', 'shootings' and 'shooting' overlap."""
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 5:
        return w[:-3]
    if w.endswith(("ed", "es")) and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and len(w) > 3 and not w.endswith("ss"):
        return w[:-1]
    return w


def tokens_stem(text: str) -> frozenset:
    return frozenset(stem(w) for w in tokens(text))


def make_windows(bin_counts: np.ndarray, scheme: str, min_tweets: int, max_bins: int) -> np.ndarray:
    """bin_counts[b-1] = tweets in 3h bin b. Returns window number (1-based) per bin."""
    n_bins = len(bin_counts)
    if scheme == "fixed3":
        return np.arange(1, n_bins + 1)
    win_of_bin = np.zeros(n_bins, dtype=int)
    w, cur, nb = 1, 0, 0
    for b in range(n_bins):
        win_of_bin[b] = w
        cur += bin_counts[b]
        nb += 1
        if cur >= min_tweets or nb >= max_bins:
            w, cur, nb = w + 1, 0, 0
    return win_of_bin


def hybrid_matrices(emb: torch.Tensor, toks: list[frozenset], alpha: float, beta: float, idf: dict | None = None):
    """Dense cosine, Jaccard and hybrid similarity matrices (n x n) for one window."""
    n = len(toks)
    cos = emb @ emb.T
    # Jaccard via a binary term matrix restricted to terms that occur in >= 2 tweets
    df: dict[str, int] = {}
    for s in toks:
        for w in s:
            df[w] = df.get(w, 0) + 1
    vocab = {w: i for i, w in enumerate(w for w, c in df.items() if c >= 2)}
    B = torch.zeros(n, max(len(vocab), 1))
    for i, s in enumerate(toks):
        cols = [vocab[w] for w in s if w in vocab]
        if cols:
            B[i, cols] = 1.0
    if idf is None:                                      # plain set Jaccard
        inter = B @ B.T
        size = torch.tensor([len(s) for s in toks], dtype=torch.float32)
    else:                                                # IDF-weighted set Jaccard: sum w(A&B) / sum w(A|B)
        wv = torch.zeros(B.shape[1])
        for t, c in vocab.items():
            wv[c] = idf.get(t, 0.0)
        inter = (B * wv) @ B.T
        size = torch.tensor([sum(idf.get(t, 0.0) for t in s) for s in toks], dtype=torch.float32)
    union = size[:, None] + size[None, :] - inter
    jac = torch.where(union > 0, inter / union.clamp(min=1), torch.zeros_like(inter))
    return cos, jac, alpha * jac + beta * cos


def mcl(A: torch.Tensor, inflation: float, max_iter: int = 100, prune: float = 1e-4, tol: float = 1e-5):
    """Markov clustering on a dense weighted adjacency matrix. Returns (cluster label per node, iterations)."""
    n = A.shape[0]
    M = A + torch.eye(n)                              # self loops
    M = M / M.sum(0, keepdim=True)
    it = 0
    for it in range(1, max_iter + 1):
        M2 = (M @ M).pow(inflation)                  # expansion (e=2) then inflation
        M2 = M2 / M2.sum(0, keepdim=True)
        M2[M2 < prune] = 0
        M2 = M2 / M2.sum(0, keepdim=True)
        delta = float((M2 - M).abs().max())
        M = M2
        if delta < tol:
            break
    attractor = M.argmax(0)                           # hard assignment: strongest attractor of each node
    _, labels = torch.unique(attractor, return_inverse=True)
    return labels.numpy(), it


def _term_matrix(toks: list[frozenset], idf: dict | None):
    """Sparse (n x V) term matrix (terms in >= 2 tweets) and per-tweet set size, as in hybrid_matrices."""
    df: dict[str, int] = {}
    for s in toks:
        for w in s:
            df[w] = df.get(w, 0) + 1
    vocab = {w: i for i, w in enumerate(w for w, c in df.items() if c >= 2)}
    r, c = [], []
    for i, s in enumerate(toks):
        for w in s:
            if w in vocab:
                r.append(i)
                c.append(vocab[w])
    B = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(toks), max(len(vocab), 1)))
    if idf is None:
        return B, B, np.array([len(s) for s in toks], dtype=np.float32)
    wv = np.zeros(B.shape[1], dtype=np.float32)
    for t, j in vocab.items():
        wv[j] = idf.get(t, 0.0)
    return B, (B @ sp.diags(wv)).tocsr(), np.array([sum(idf.get(t, 0.0) for t in s) for s in toks], dtype=np.float32)


def sparse_hybrid_edges(emb: torch.Tensor, toks: list[frozenset], alpha: float, beta: float, thr: float,
                        idf: dict | None = None, block: int = 1024):
    """Same edges as hybrid_matrices + threshold, computed in row blocks so memory is O(block * n), not O(n^2).
    Returns (src, tgt, sim, cosine, jaccard) for pairs i < j with sim > thr, and the mean Jaccard over all pairs."""
    n = len(toks)
    B, BW, size = _term_matrix(toks, idf)
    BT = B.T.tocsc()
    size_t = torch.from_numpy(size)
    out = {k: [] for k in ("src", "tgt", "sim", "cosine", "jaccard")}
    jac_sum = 0.0
    for r0 in range(0, n, block):
        r1 = min(n, r0 + block)
        cos = emb[r0:r1] @ emb.T
        inter = torch.from_numpy((BW[r0:r1] @ BT).toarray().astype(np.float32))
        union = size_t[r0:r1, None] + size_t[None, :] - inter
        jac = torch.where(union > 0, inter / union.clamp(min=1), torch.zeros_like(inter))
        hyb = alpha * jac + beta * cos
        upper = torch.arange(n)[None, :] > torch.arange(r0, r1)[:, None]        # j > i only
        jac_sum += float(jac[upper].double().sum())
        ii, jj = torch.nonzero(upper & (hyb > thr), as_tuple=True)
        out["src"].append(ii + r0)
        out["tgt"].append(jj)
        out["sim"].append(hyb[ii, jj])
        out["cosine"].append(cos[ii, jj])
        out["jaccard"].append(jac[ii, jj])
    res = {k: torch.cat(v) for k, v in out.items()}
    return res, (jac_sum / (n * (n - 1) / 2) if n > 1 else 0.0)


def sparse_mcl(src: np.ndarray, tgt: np.ndarray, w: np.ndarray, n: int, inflation: float, max_iter: int = 100,
               prune: float = 1e-4, tol: float = 1e-5, block: int = 1024):
    """Markov clustering with a sparse matrix (scipy CSC). Same algorithm and parameters as mcl():
    self loops, column-normalise, then repeat expansion (M @ M) -> inflation -> normalise -> prune < `prune`
    -> normalise until the largest change < tol. Inflation, normalisation and pruning act per column, so the
    product is computed one column block at a time: memory is O(n * block) for the block plus the sparse M."""
    A = sp.coo_matrix((np.concatenate([w, w]), (np.concatenate([src, tgt]), np.concatenate([tgt, src]))),
                      shape=(n, n), dtype=np.float32).tocsc() + sp.identity(n, dtype=np.float32, format="csc")
    M = (A @ sp.diags(1.0 / np.asarray(A.sum(0)).ravel())).tocsc().astype(np.float32)
    it = 0
    for it in range(1, max_iter + 1):
        cols, delta = [], 0.0
        for c0 in range(0, n, block):
            c1 = min(n, c0 + block)
            old = M[:, c0:c1]
            P = (M @ old).toarray()
            np.power(P, inflation, out=P)
            P /= P.sum(0, keepdims=True)
            P[P < prune] = 0
            P /= P.sum(0, keepdims=True)
            delta = max(delta, float(np.abs(P - old.toarray()).max()))
            cols.append(sp.csc_matrix(P))
        M = sp.hstack(cols, format="csc")
        if delta < tol:
            break
    attractor = np.asarray(M.argmax(axis=0)).ravel()
    _, labels = np.unique(attractor, return_inverse=True)
    return labels, it


def process_window(emb_np, toks, alpha, beta, thr, inflation, idf=None, method="auto", dense_max=11000):
    """method: dense (n x n matrices), sparse (blockwise similarity + sparse MCL, no size limit),
    auto = dense up to `dense_max` tweets (reproduces all earlier results), sparse above."""
    n = len(toks)
    if method == "sparse" or (method == "auto" and n > dense_max):
        emb = torch.from_numpy(emb_np.astype(np.float32))
        e, mean_j = sparse_hybrid_edges(emb, toks, alpha, beta, thr, idf)
        t0 = time.time()
        labels, iters = (sparse_mcl(e["src"].numpy(), e["tgt"].numpy(), e["sim"].numpy(), n, inflation)
                         if n > 1 else (np.zeros(n, dtype=int), 0))
        edges = {"src": (e["src"] + 1).numpy().astype(np.int32), "tgt": (e["tgt"] + 1).numpy().astype(np.int32),
                 "sim": e["sim"].numpy(), "cosine": e["cosine"].numpy(), "jaccard": e["jaccard"].numpy()}
        return labels, iters, edges, time.time() - t0, mean_j
    emb = torch.from_numpy(emb_np.astype(np.float32))
    cos, jac, hyb = hybrid_matrices(emb, toks, alpha, beta, idf)
    iu = torch.triu_indices(n, n, 1)
    h = hyb[iu[0], iu[1]]
    keep = h > thr
    src, tgt = iu[0][keep], iu[1][keep]
    A = torch.zeros(n, n)
    A[src, tgt] = h[keep]
    A = A + A.T
    t0 = time.time()
    labels, iters = mcl(A, inflation) if n > 1 else (np.zeros(n, dtype=int), 0)
    edges = {"src": (src + 1).numpy().astype(np.int32), "tgt": (tgt + 1).numpy().astype(np.int32),
             "sim": h[keep].numpy(), "cosine": cos[src, tgt].numpy(), "jaccard": jac[src, tgt].numpy()}
    return labels, iters, edges, time.time() - t0, float(jac[iu[0], iu[1]].mean()) if n > 1 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scheme", choices=("dynamic", "fixed3", "static"), default="dynamic")
    ap.add_argument("--hours", type=float, default=None, help="window length for --scheme static (per event run)")
    ap.add_argument("--out-name", default=None, help="folder under pheme-clusters-sparse/ (default: derived from settings)")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--jaccard", choices=("word", "idf"), default="word",
                    help="word = plain stop-word-free word-set Jaccard (default); idf = IDF-weighted Jaccard of stemmed words")
    ap.add_argument("--max-window-nodes", type=int, default=None,
                    help="static scheme: optionally refuse windows with more tweets (default: no limit, "
                         "big windows use sparse MCL)")
    ap.add_argument("--mcl", choices=("auto", "dense", "sparse"), default="auto",
                    help="auto = dense MCL up to --dense-max tweets per window (same results as before), sparse above; "
                         "dense / sparse = force one implementation")
    ap.add_argument("--dense-max", type=int, default=11000)
    ap.add_argument("--emb", choices=("minilm", "bertc"), default="minilm",
                    help="embedding used for the cosine term: minilm = sentence-BERT all-MiniLM-L6-v2; "
                         "bertc = bert-base-uncased mean-pooled, mean-centred over all tweets and L2-normalised")
    ap.add_argument("--alpha", type=float, default=0.15)
    ap.add_argument("--beta", type=float, default=0.85)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--inflation", type=float, default=2.0)
    ap.add_argument("--min-tweets", type=int, default=200)
    ap.add_argument("--max-bins", type=int, default=8)
    ap.add_argument("--events", nargs="+", default=list(EVENTS), choices=EVENTS)
    ap.add_argument("--no-edges", action="store_true", help="do not save hybrid edge files")
    a = ap.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)
    if a.scheme == "static":
        assert a.hours, "--scheme static needs --hours"
    out = ROOT / "pheme-clusters-sparse" / (a.out_name or (f"{a.scheme}_r{a.inflation:g}"
                                     + ("" if a.threshold == 0.4 else f"_t{a.threshold:g}")
                                     + ("" if (a.min_tweets, a.max_bins) == (200, 8) else f"_m{a.min_tweets}_b{a.max_bins}")))
    (out / "hybrid_edges").mkdir(parents=True, exist_ok=True)
    tw = pd.read_parquet(ROOT / "pheme-dataframes" / "tweets.parquet",
                         columns=["event", "tweet_id", "text", "win_3", "created_at_utc"])
    evs = pd.read_parquet(ROOT / "pheme-dataframes" / "events.parquet").set_index("event")
    if a.emb == "minilm":
        emb = np.load(ROOT / "pheme-embeddings" / "minilm_l6_v2.npy")
    else:                                              # remove BERT's common direction (anisotropy) before cosine
        emb = np.load(ROOT / "pheme-embeddings" / "bert_base_uncased_mean.npy").astype(np.float32)
        emb = emb - emb.mean(0, keepdims=True)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-9)
    idx = pd.read_parquet(ROOT / "pheme-embeddings" / "tweet_index.parquet")
    assert (idx["tweet_id"].values == tw["tweet_id"].values).all(), "embeddings not aligned"

    node_rows, win_rows = [], []
    t_all = time.time()
    for ev in a.events:
        rows = np.where(tw["event"].values == ev)[0]
        sub = tw.iloc[rows]
        origin = evs.loc[ev, "window_origin_utc"]
        if a.scheme == "static":                      # fixed window length in hours, same origin as the propagation windows
            win_of_tweet = ((sub["created_at_utc"] - origin) // pd.Timedelta(hours=a.hours)).values.astype(int) + 1
            big = np.bincount(win_of_tweet).max()
            if a.max_window_nodes and big > a.max_window_nodes:
                print(f"{ev}: SKIPPED, busiest {a.hours:g}h window has {big} tweets > {a.max_window_nodes}", flush=True)
                continue
            win_of_bin = None
        else:
            n_bins = int(sub["win_3"].max())
            counts = np.bincount(sub["win_3"].values - 1, minlength=n_bins)
            win_of_bin = make_windows(counts, a.scheme, a.min_tweets, a.max_bins)
            win_of_tweet = win_of_bin[sub["win_3"].values - 1]
        groups = pd.Series(np.arange(len(sub))).groupby(win_of_tweet).indices
        idf = None
        if a.jaccard == "idf":                           # event-level document frequencies (text only, no labels)
            ev_sets = [tokens_stem(x) for x in sub["text"].values]
            dfc = Counter(w for st in ev_sets for w in st)
            idf = {w: float(np.log(len(ev_sets) / c)) for w, c in dfc.items()}
        n_clu_total = 0
        for k in sorted(groups):
            pos = groups[k]
            if a.scheme == "static":
                w_start = origin + (k - 1) * pd.Timedelta(hours=a.hours)
                w_end, span = w_start + pd.Timedelta(hours=a.hours), a.hours
                wid = f"S{a.hours:g}_{k}"
            else:
                bins = np.where(win_of_bin == k)[0]
                w_start = origin + pd.Timedelta(hours=3 * int(bins[0]))
                w_end, span = origin + pd.Timedelta(hours=3 * (int(bins[-1]) + 1)), 3 * len(bins)
                wid = f"{'D' if a.scheme == 'dynamic' else '3'}_{k}"
            toks = [(tokens_stem if idf is not None else tokens)(t) for t in sub["text"].values[pos]]
            labels, iters, edges, t_mcl, mean_j = process_window(
                emb[rows[pos]], toks, a.alpha, a.beta, a.threshold, a.inflation, idf, a.mcl, a.dense_max)
            sizes = np.bincount(labels)
            n = len(pos)
            n_edges = len(edges["src"])
            if not a.no_edges:
                (out / "hybrid_edges" / ev).mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.table(edges), out / "hybrid_edges" / ev / f"{wid}.parquet", compression="zstd")
            node_rows.append(pd.DataFrame({
                "event": ev, "tweet_id": sub["tweet_id"].values[pos], "window_id": wid,
                "cluster_id": [f"{ev}:{wid}:{c}" for c in labels], "cluster_size": sizes[labels]}))
            win_rows.append({
                "event": ev, "window_id": wid, "window_number": k,
                "window_start_utc": w_start, "window_end_utc": w_end,
                "span_hours": span, "nodes": n, "hybrid_edges": n_edges,
                "density": n_edges / (n * (n - 1) / 2) if n > 1 else 0.0, "mean_jaccard_all_pairs": mean_j,
                "clusters": len(sizes), "singleton_clusters": int((sizes == 1).sum()),
                "largest_cluster": int(sizes.max()), "largest_cluster_frac": float(sizes.max() / n),
                "mcl_iterations": iters, "mcl_seconds": t_mcl,
                "mcl_method": "sparse" if a.mcl == "sparse" or (a.mcl == "auto" and n > a.dense_max) else "dense"})
            n_clu_total += len(sizes)
        print(f"{ev:18} {len(groups):4d} windows  {len(rows):6d} tweets  {n_clu_total:6d} clusters  "
              f"({time.time() - t_all:.0f}s)", flush=True)

    if not node_rows:
        print("nothing clustered (all requested events skipped)")
        return
    nodes = pd.concat(node_rows, ignore_index=True)
    wins = pd.DataFrame(win_rows)
    nodes.to_parquet(out / "node_clusters.parquet", index=False)
    wins.to_parquet(out / "windows.parquet", index=False)
    wins.to_csv(out / "windows.csv", index=False, encoding="utf-8-sig")
    params = {k: v for k, v in vars(a).items()}
    pd.Series(params).to_json(out / "params.json")
    print(f"saved {len(nodes)} tweet->cluster rows, {len(wins)} windows -> {out}")


if __name__ == "__main__":
    main()
