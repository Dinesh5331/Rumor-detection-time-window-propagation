"""Rumour / non-rumour classification of PHEME threads with a GAT (or GCN) over a combined graph.

For every thread (source tweet + replies) one graph is built from the dataframes:
    tweet nodes    : MiniLM embedding of the tweet (+ depth, hours since the thread started)
    reply edges    : the propagation graph (parent <-> reply)
    cluster nodes  : the Markov clusters (of the hybrid semantic graph of each time window) the thread's tweets
                     fall into; feature = centroid of ALL tweets of that cluster in the window, + size.
                     Edges tweet <-> cluster.
    window nodes   : one per (aggregated) time window the thread touches; feature = mean embedding of the thread's
                     tweets in that window. Edges tweet <-> window and a temporal chain window_k <-> window_k+1.
Readout = [mean over all nodes, root (source tweet) node] -> MLP -> 1 logit -> sigmoid -> rumour probability.
Labels are only the training target (BCE with pos_weight); they are not used in any feature.
Split: stratified 70 / 15 / 15 (rumour_common.get_splits). Epoch + decision threshold are chosen on validation only.

Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/train_rumour_gnn.py --clusters-dir pheme-clusters/dynamic_r2 --tag dyn_r2_gat
    ... --model gcn | --no-cluster | --no-window | --cluster-edges | --seeds 0 1 2 | --save-preds
Results -> pheme-results/runs/<tag>.parquet (one row per seed) and pheme-results/preds/<tag>_seed<s>.parquet
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool

from rumour_common import ROOT, best_threshold, get_splits, metrics

sys.stdout.reconfigure(encoding="utf-8")
EMB_DIM = 384
EVENT_LIST = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")
N_EXTRA = 5      # [is_tweet, is_cluster, is_window, scalar1, scalar2]


# ----------------------------------------------------------------------------- data
def build_graphs(clusters_dir: Path | None, use_cluster: bool, use_window: bool, splits: pd.DataFrame,
                 cluster_edges: bool = False, global_feats: bool = False, emb_kind: str = "minilm",
                 event_feat: bool = False):
    tw = pd.read_parquet(ROOT / "pheme-dataframes" / "tweets.parquet",
                         columns=["event", "tweet_id", "thread_id", "tweet_type", "in_reply_to", "depth",
                                  "created_at_utc"])
    emb = np.load(ROOT / "pheme-embeddings" / "minilm_l6_v2.npy").astype(np.float32)
    if emb_kind == "minilm+bert":                       # richer text features: MiniLM (384) + BERT mean (768, L2-normalised)
        bert = np.load(ROOT / "pheme-embeddings" / "bert_base_uncased_mean.npy").astype(np.float32)
        bert /= np.linalg.norm(bert, axis=1, keepdims=True).clip(min=1e-9)
        emb = np.hstack([emb, bert])
    EMB_DIM = emb.shape[1]
    assert len(emb) == len(tw)
    if clusters_dir is not None:
        nc = pd.read_parquet(clusters_dir / "node_clusters.parquet")
        wn = pd.read_parquet(clusters_dir / "windows.parquet")[["event", "window_id", "window_number"]]
        tw = tw.merge(nc[["tweet_id", "window_id", "cluster_id", "cluster_size"]], on="tweet_id",
                      how="left", validate="1:1").merge(wn, on=["event", "window_id"], how="left")
        assert tw["cluster_id"].notna().all() and tw["window_number"].notna().all()
        ccode, cuniq = pd.factorize(tw["cluster_id"])
        cent = np.zeros((len(cuniq), EMB_DIM), dtype=np.float32)
        np.add.at(cent, ccode, emb)
        csize = np.bincount(ccode)
        cent /= csize[:, None]
        wnum = tw["window_number"].values.astype(int)
    hours = (tw["created_at_utc"] - tw.groupby(["event", "thread_id"])["created_at_utc"].transform("min")
             ).dt.total_seconds().values / 3600
    depth = tw["depth"].values
    groups = pd.Series(np.arange(len(tw))).groupby([tw["event"].values, tw["thread_id"].values]).indices
    tid_arr, par_arr = tw["tweet_id"].values, tw["in_reply_to"].values
    is_src = (tw["tweet_type"].values == "source")

    graphs, order = [], []
    for (ev, th), y in zip(zip(splits["event"], splits["thread_id"]), splits["y"]):
        rows = groups[(ev, th)]
        n = len(rows)
        local = {t: i for i, t in enumerate(tid_arr[rows])}
        feats = [np.hstack([emb[rows], np.tile([1, 0, 0], (n, 1)).astype(np.float32),
                            np.log1p(depth[rows])[:, None].astype(np.float32) / 3,
                            np.log1p(hours[rows])[:, None].astype(np.float32) / 6])]
        src, dst, replies = [], [], []
        for i, p in enumerate(par_arr[rows]):
            j = local.get(p, -1)
            if j >= 0 and j != i:
                src += [j, i]
                dst += [i, j]
                replies.append((j, i))
        n_nodes = n
        if use_cluster:
            cc = ccode[rows]
            uc, inv = np.unique(cc, return_inverse=True)
            m = len(uc)
            share = np.bincount(inv) / n
            feats.append(np.hstack([cent[uc], np.tile([0, 1, 0], (m, 1)).astype(np.float32),
                                    (np.log1p(csize[uc]) / 8)[:, None].astype(np.float32),
                                    share[:, None].astype(np.float32)]))
            for i in range(n):
                src += [i, n_nodes + inv[i]]
                dst += [n_nodes + inv[i], i]
            if cluster_edges:                            # clusters linked when a reply goes between them
                cl = {tuple(sorted((int(inv[j]), int(inv[i])))) for j, i in replies if inv[j] != inv[i]}
                for c1, c2 in cl:
                    src += [n_nodes + c1, n_nodes + c2]
                    dst += [n_nodes + c2, n_nodes + c1]
            n_nodes += m
        if use_window:
            uw, winv = np.unique(wnum[rows], return_inverse=True)
            k = len(uw)
            wf = np.zeros((k, EMB_DIM), dtype=np.float32)
            np.add.at(wf, winv, emb[rows])
            cnt = np.bincount(winv)
            wf /= cnt[:, None]
            feats.append(np.hstack([wf, np.tile([0, 0, 1], (k, 1)).astype(np.float32),
                                    (np.log1p(cnt) / 5)[:, None].astype(np.float32),
                                    (np.arange(k) / max(k - 1, 1))[:, None].astype(np.float32)]))
            for i in range(n):
                src += [i, n_nodes + winv[i]]
                dst += [n_nodes + winv[i], i]
            for a in range(k - 1):                       # temporal chain between consecutive windows
                src += [n_nodes + a, n_nodes + a + 1]
                dst += [n_nodes + a + 1, n_nodes + a]
            n_nodes += k
        root = int(np.where(is_src[rows])[0][0]) if is_src[rows].any() else 0
        extra = {}
        if global_feats:                                  # thread-level numbers fed to the readout (no labels)
            assert clusters_dir is not None
            cc_ = ccode[rows]
            gf = [np.log1p(n), np.log1p(depth[rows].max()), depth[rows].mean(), np.log1p(hours[rows].max()),
                  np.log1p(len(np.unique(wnum[rows]))), len(np.unique(cc_)) / n,
                  float((csize[cc_] == 1).mean()), float(np.log1p(csize[cc_]).mean() / 8)]
            if event_feat:                                # event identity (known at prediction time) as one-hot
                gf += [float(ev == e) for e in EVENT_LIST]
            extra["gfeat"] = torch.tensor([gf], dtype=torch.float32)
        graphs.append(Data(x=torch.from_numpy(np.vstack(feats)),
                           edge_index=torch.tensor([src, dst], dtype=torch.long).reshape(2, -1),
                           y=torch.tensor([float(y)]), root_index=torch.tensor([root]), **extra))
        order.append((ev, th))
    return graphs


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, in_dim, hidden=128, heads=4, dropout=0.3, kind="gat", g_dim=0):
        super().__init__()
        self.g_dim = g_dim
        if kind == "gat":
            self.c1 = GATConv(in_dim, hidden // heads, heads=heads, dropout=0.2)
            self.c2 = GATConv(hidden, hidden // heads, heads=heads, dropout=0.2)
        else:
            self.c1, self.c2 = GCNConv(in_dim, hidden), GCNConv(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden + g_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, d):
        x = self.drop(torch.nn.functional.elu(self.c1(d.x, d.edge_index)))
        x = torch.nn.functional.elu(self.c2(x, d.edge_index))
        g = torch.cat([global_mean_pool(x, d.batch), x[d.root_index]], dim=1)
        if self.g_dim:
            g = torch.cat([g, d.gfeat], dim=1)
        return self.head(g).squeeze(-1)                       # logit; sigmoid(logit) = P(rumour)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    out = []
    for b in loader:
        out.append(torch.sigmoid(model(b)))
    return torch.cat(out).numpy()


def run_seed(graphs, splits, seed, a):
    torch.manual_seed(seed)
    np.random.seed(seed)
    idx = {s: np.where(splits["split"].values == s)[0] for s in ("train", "val", "test")}
    sets = {s: [graphs[i] for i in idx[s]] for s in idx}
    y = {s: splits["y"].values[idx[s]] for s in idx}
    loaders = {"train": DataLoader(sets["train"], batch_size=a.batch, shuffle=True),
               "val": DataLoader(sets["val"], batch_size=256), "test": DataLoader(sets["test"], batch_size=256)}
    model = Net(graphs[0].x.shape[1], a.hidden, a.heads, a.dropout, a.model,
                g_dim=graphs[0].gfeat.shape[1] if a.global_feats else 0)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    pos = y["train"].sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((len(y["train"]) - pos) / pos)))
    best = (-1, None, None, 0)
    bad = 0
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for b in loaders["train"]:
            opt.zero_grad()
            loss = loss_fn(model(b), b.y)
            loss.backward()
            opt.step()
            tot += float(loss) * b.num_graphs
        pv = predict(model, loaders["val"])
        thr = best_threshold(y["val"], pv)
        mf = metrics(y["val"], pv, thr)["macro_f1"]
        if mf > best[0]:
            best, bad = (mf, {k: v.clone() for k, v in model.state_dict().items()}, thr, ep), 0
        else:
            bad += 1
        if ep % 5 == 0 or ep == 1:
            print(f"    seed {seed} ep {ep:3d} loss {tot / len(y['train']):.4f} val macro-F1 {mf:.4f} (thr {thr:.2f})",
                  flush=True)
        if bad >= a.patience:
            break
    model.load_state_dict(best[1])
    thr = best[2]
    pv, pt = predict(model, loaders["val"]), predict(model, loaders["test"])
    row = {"seed": seed, "best_epoch": best[3], "epochs_run": ep}
    for name, yy, pp, t in (("val", y["val"], pv, thr), ("test", y["test"], pt, thr), ("test@0.5", y["test"], pt, 0.5)):
        for k, v in metrics(yy, pp, t).items():
            row[f"{name}_{k}"] = v
    for name, ii, yy, pp in (("val", idx["val"], y["val"], pv), ("test", idx["test"], y["test"], pt)):
        evs = splits["event"].values[ii]                       # per-event metrics at the same (validation) threshold
        for e in np.unique(evs):
            m = evs == e
            mm = metrics(yy[m], pp[m], thr)
            for k in ("n", "accuracy", "f1_true", "f1_false", "macro_f1"):
                row[f"{name}_ev_{e}_{k}"] = mm[k]
    preds = splits.iloc[idx["test"]][["event", "thread_id", "label", "y"]].assign(prob=pt)
    preds_val = splits.iloc[idx["val"]][["event", "thread_id", "label", "y"]].assign(prob=pv)
    return row, preds, preds_val


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clusters-dir", default="pheme-clusters/dynamic_r2")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", choices=("gat", "gcn"), default="gat")
    ap.add_argument("--no-cluster", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--global-feats", action="store_true", help="add thread-level features to the readout")
    ap.add_argument("--emb", choices=("minilm", "minilm+bert"), default="minilm")
    ap.add_argument("--event-feat", action="store_true", help="one-hot event identity in the readout (needs --global-feats)")
    ap.add_argument("--only-event", default=None, help="train/evaluate on a single event only")
    ap.add_argument("--cluster-edges", action="store_true",
                    help="also link clusters that have a reply between their tweets")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save-preds", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    splits = get_splits()
    if a.only_event:                                     # per-event model: same split, restricted to one event
        splits = splits[splits["event"] == a.only_event].reset_index(drop=True)
    print(f"[{a.tag}] threads: {splits['split'].value_counts().to_dict()}  rumour share: "
          f"{splits.groupby('split')['y'].mean().round(3).to_dict()}", flush=True)
    t0 = time.time()
    use_c, use_w = not a.no_cluster, not a.no_window
    cdir = ROOT / a.clusters_dir if (use_c or use_w) else None
    graphs = build_graphs(cdir, use_c, use_w, splits, a.cluster_edges, a.global_feats, a.emb, a.event_feat)
    if a.global_feats:                                   # standardise with train-split statistics only
        G = torch.cat([g.gfeat for g in graphs])
        tr = torch.from_numpy(np.where(splits["split"].values == "train")[0])
        mu, sd = G[tr].mean(0), G[tr].std(0).clamp(min=1e-6)
        for g in graphs:
            g.gfeat = (g.gfeat - mu) / sd
    print(f"[{a.tag}] built {len(graphs)} graphs (avg {np.mean([g.num_nodes for g in graphs]):.1f} nodes, "
          f"{np.mean([g.num_edges for g in graphs]):.1f} edges) in {time.time() - t0:.0f}s", flush=True)

    rows = []
    for s in a.seeds:
        row, preds, preds_val = run_seed(graphs, splits, s, a)
        row.update({"tag": a.tag, "model": a.model, "clusters_dir": a.clusters_dir if cdir else "none",
                    "use_cluster": use_c, "use_window": use_w,
                    "cluster_edges": a.cluster_edges, "global_feats": a.global_feats, "emb": a.emb,
                    "event_feat": a.event_feat, "only_event": a.only_event or "all"})
        rows.append(row)
        print(f"[{a.tag}] seed {s}: best epoch {row['best_epoch']}  val macro-F1 {row['val_macro_f1']:.4f}  "
              f"test acc {row['test_accuracy']:.4f}  F1(true) {row['test_f1_true']:.4f}  "
              f"F1(false) {row['test_f1_false']:.4f}  macro-F1 {row['test_macro_f1']:.4f}", flush=True)
        if a.save_preds:
            (ROOT / "pheme-results" / "preds").mkdir(parents=True, exist_ok=True)
            preds.to_parquet(ROOT / "pheme-results" / "preds" / f"{a.tag}_seed{s}.parquet", index=False)
            preds_val.to_parquet(ROOT / "pheme-results" / "preds" / f"{a.tag}_seed{s}_val.parquet", index=False)
    (ROOT / "pheme-results" / "runs").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(ROOT / "pheme-results" / "runs" / f"{a.tag}.parquet", index=False)
    print(f"[{a.tag}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
