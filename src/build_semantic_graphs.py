"""Semantic graph for every time window (24/12/6/3 h, all 5 events), built from the dataframes.

Method (as specified by the user, with sentence-BERT as the "pre-trained BERT" model):
    1. every tweet embedded once with sentence-transformers/all-MiniLM-L6-v2   (embed_tweets_sbert.py)
    2. inside each window, cosine similarity between every pair of tweets
    3. undirected edge between two tweets when cosine > 0.4

Inputs : pheme-dataframes/{tweets,edges,windows}.parquet, pheme-embeddings/minilm_l6_v2.npy
Output : pheme-semantic-graphs/
    semantic_windows.parquet/.csv     one row per (event, interval, window): nodes, possible pairs,
                                      semantic edges, density, mean/median similarity, isolated nodes,
                                      propagation edges and how many of them are also semantic edges
    <event>/<h>hr/<h>_<k>/semantic_edges.parquet
                                      columns src, tgt (1-based tweet `index` in the window, src < tgt,
                                      same ids as pheme-time-windows/.../tweets.parquet), similarity
No JSON, no CSV for the edge lists (they have up to tens of millions of rows).

Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/build_semantic_graphs.py [--threshold 0.4] [--events ...] [--intervals ...]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DF = ROOT / "pheme-dataframes"
EMB = ROOT / "pheme-embeddings" / "minilm_l6_v2.npy"
OUT = ROOT / "pheme-semantic-graphs"
EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")
INTERVALS = (24, 12, 6, 3)
BLOCK = 2048
SCHEMA = pa.schema([("src", pa.int32()), ("tgt", pa.int32()), ("similarity", pa.float32())])


def semantic_edges(X: torch.Tensor, thr: float):
    """All pairs i<j with cosine > thr. X is L2-normalised (n, d). Returns src, tgt (0-based), sim."""
    n = X.shape[0]
    src, tgt, sim = [], [], []
    for i in range(0, n, BLOCK):
        Xb = X[i:i + BLOCK]
        S = Xb @ X[i:].T                                   # rows i.., cols i..
        rows = torch.arange(i, i + Xb.shape[0]).unsqueeze(1)
        cols = torch.arange(i, n).unsqueeze(0)
        r, c = torch.nonzero((S > thr) & (cols > rows), as_tuple=True)   # upper triangle only
        src.append((r + i).numpy().astype(np.int32))
        tgt.append((c + i).numpy().astype(np.int32))
        sim.append(S[r, c].numpy())
    if not src:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
    return np.concatenate(src), np.concatenate(tgt), np.concatenate(sim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--events", nargs="+", default=list(EVENTS), choices=EVENTS)
    ap.add_argument("--intervals", nargs="+", type=int, default=list(INTERVALS))
    a = ap.parse_args()

    tw = pd.read_parquet(DF / "tweets.parquet", columns=["event", "tweet_id"] + [f"win_{h}" for h in INTERVALS])
    ed = pd.read_parquet(DF / "edges.parquet")
    wins = pd.read_parquet(DF / "windows.parquet")
    emb = np.load(EMB)
    idx_check = pd.read_parquet(ROOT / "pheme-embeddings" / "tweet_index.parquet")
    assert len(emb) == len(tw) and (idx_check["tweet_id"].values == tw["tweet_id"].values).all(), \
        "embeddings are not aligned with tweets.parquet"
    summary = []
    t0 = time.time()

    for ev in a.events:
        ev_rows = np.where(tw["event"].values == ev)[0]
        ev_tw = tw.iloc[ev_rows]
        ev_ed = ed[ed["event"] == ev]
        for h in a.intervals:
            wcol = f"win_{h}"
            groups = ev_tw.groupby(wcol).indices           # window -> positions inside ev_rows (time order)
            e_same = ev_ed[ev_ed[f"same_win_{h}"]]
            e_groups = e_same.groupby(wcol).indices
            w_h = wins[(wins["event"] == ev) & (wins["interval_hours"] == h)].sort_values("window_number")
            tot_edges = 0
            for _, w in w_h.iterrows():
                k = int(w["window_number"])
                pos = groups.get(k, np.empty(0, int))
                n = len(pos)
                wdir = OUT / ev / f"{h}hr" / w["window"]
                wdir.mkdir(parents=True, exist_ok=True)
                if n >= 2:
                    X = torch.from_numpy(emb[ev_rows[pos]].astype(np.float32))
                    s, t, sim = semantic_edges(X, a.threshold)
                else:
                    s, t, sim = np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
                table = pa.table({"src": s + 1, "tgt": t + 1, "similarity": sim}, schema=SCHEMA)  # 1-based index
                pq.write_table(table, wdir / "semantic_edges.parquet", compression="zstd")

                # overlap with the reply (propagation) edges of the same window
                prop = 0
                overlap = 0
                if k in e_groups:
                    pe = e_same.iloc[e_groups[k]]
                    mapper = pd.Series(np.arange(1, n + 1), index=ev_tw["tweet_id"].values[pos])
                    ps = mapper.reindex(pe["parent_id"].values).values.astype(np.int64)
                    pt = mapper.reindex(pe["child_id"].values).values.astype(np.int64)
                    lo, hi = np.minimum(ps, pt), np.maximum(ps, pt)
                    prop = len(pe)
                    if len(s):
                        sem_keys = (s.astype(np.int64) + 1) * (n + 2) + (t.astype(np.int64) + 1)
                        overlap = int(np.isin(lo * (n + 2) + hi, sem_keys).sum())
                deg = np.bincount(np.concatenate([s, t]), minlength=n) if n else np.empty(0)
                pairs = n * (n - 1) // 2
                summary.append({
                    "event": ev, "interval_hours": h, "window": w["window"], "window_number": k,
                    "window_start_utc": w["window_start_utc"], "window_end_utc": w["window_end_utc"],
                    "nodes": n, "possible_pairs": pairs, "semantic_edges": len(s),
                    "density": len(s) / pairs if pairs else 0.0,
                    "mean_similarity": float(sim.mean()) if len(sim) else np.nan,
                    "median_similarity": float(np.median(sim)) if len(sim) else np.nan,
                    "isolated_nodes": int((deg == 0).sum()) if n else 0,
                    "avg_degree": float(2 * len(s) / n) if n else 0.0,
                    "propagation_edges": prop, "propagation_edges_also_semantic": overlap,
                })
                tot_edges += len(s)
            print(f"{ev:18} {h:>2}h  {len(w_h):4d} windows  {tot_edges:>12,} semantic edges  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(summary)
    OUT.mkdir(exist_ok=True)
    if (OUT / "semantic_windows.parquet").exists():           # keep rows of other events/intervals
        old = pd.read_parquet(OUT / "semantic_windows.parquet")
        keep = old[~(old["event"].isin(a.events) & old["interval_hours"].isin(a.intervals))]
        df = pd.concat([keep, df], ignore_index=True)
    df = df.sort_values(["event", "interval_hours", "window_number"],
                        key=lambda c: c.map({v: i for i, v in enumerate(INTERVALS[::-1])}) if c.name == "interval_hours" else c
                        ).reset_index(drop=True)
    df.to_parquet(OUT / "semantic_windows.parquet", index=False)
    df.to_csv(OUT / "semantic_windows.csv", index=False, encoding="utf-8-sig")
    print(f"saved semantic_windows ({len(df)} rows) -> {OUT}")


if __name__ == "__main__":
    main()
