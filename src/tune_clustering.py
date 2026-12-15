"""Sweep the clustering settings, train the GAT on each and compare on VALIDATION macro-F1.

For every setting: (1) hybrid graph + MCL (build_hybrid_mcl.py, skipped if the folder already exists),
(2) cluster-quality statistics, (3) GAT training with 5 seeds (train_rumour_gnn.py, tag tune_<folder>).
The hybrid formula stays 0.15*Jaccard + 0.85*cosine. Settings varied: MCL inflation, edge threshold on the
hybrid score, and the dynamic-window rule (min tweets / max 3h-bins per window).

Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/tune_clustering.py --part 0 2      # run settings 0,2,4,... (use 2 parts in parallel)
    venv\\Scripts\\python.exe src/tune_clustering.py --part 1 2
    venv\\Scripts\\python.exe src/tune_clustering.py --summarize     # table pheme-results/tuning_summary.{parquet,csv}
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / "venv" / "Scripts" / "python.exe")
SEEDS = ["0", "1", "2", "3", "4"]

# (inflation, threshold, min_tweets, max_bins)
SETTINGS = [
    (4.0, 0.4, 200, 8),      # current best (baseline of the sweep, re-trained with 5 seeds)
    (6.0, 0.4, 200, 8),      # even finer clusters
    (4.0, 0.3, 200, 8),      # denser graph
    (4.0, 0.5, 200, 8),      # sparser graph
    (4.0, 0.6, 200, 8),
    (4.0, 0.4, 100, 4),      # shorter windows (<=12 h, >=100 tweets)
    (4.0, 0.4, 500, 16),     # longer windows (<=48 h, >=500 tweets)
]


def folder(infl, thr, mt, mb) -> str:
    return (f"dynamic_r{infl:g}" + ("" if thr == 0.4 else f"_t{thr:g}")
            + ("" if (mt, mb) == (200, 8) else f"_m{mt}_b{mb}"))


def cluster_stats(name: str) -> dict:
    """Intrinsic cluster quality (no labels): sizes and how close members are to their cluster centroid."""
    d = ROOT / "pheme-clusters" / name
    nc = pd.read_parquet(d / "node_clusters.parquet")
    w = pd.read_parquet(d / "windows.parquet")
    tw = pd.read_parquet(ROOT / "pheme-dataframes" / "tweets.parquet", columns=["tweet_id"])
    emb = np.load(ROOT / "pheme-embeddings" / "minilm_l6_v2.npy").astype(np.float32)
    row = pd.Series(np.arange(len(tw)), index=tw["tweet_id"].values)
    nc = nc.assign(row=row.loc[nc["tweet_id"].values].values)
    code, uniq = pd.factorize(nc["cluster_id"])
    E = emb[nc["row"].values]
    cent = np.zeros((len(uniq), E.shape[1]), dtype=np.float32)
    np.add.at(cent, code, E)
    size = np.bincount(code)
    cent /= np.linalg.norm(cent, axis=1, keepdims=True).clip(min=1e-9)
    cos = (E * cent[code]).sum(1)
    multi = size[code] > 1
    return {"windows": int(len(w)), "clusters": int(len(uniq)), "singleton_share_of_clusters": float((size == 1).mean()),
            "tweets_in_multi_clusters": float(multi.mean()),
            "mean_cos_to_centroid_multi": float(cos[multi].mean()) if multi.any() else float("nan"),
            "largest_cluster_frac_median": float(w["largest_cluster_frac"].median()),
            "median_window_nodes": float(w["nodes"].median()), "max_window_nodes": int(w["nodes"].max()),
            "hybrid_density_median": float(w["density"].median())}


def run_setting(i: int):
    infl, thr, mt, mb = SETTINGS[i]
    name = folder(infl, thr, mt, mb)
    d = ROOT / "pheme-clusters" / name
    if not (d / "params.json").exists():
        print(f"[{i}] clustering {name}", flush=True)
        subprocess.run([PY, "src/build_hybrid_mcl.py", "--scheme", "dynamic", "--inflation", str(infl),
                        "--threshold", str(thr), "--min-tweets", str(mt), "--max-bins", str(mb), "--no-edges"],
                       cwd=ROOT, check=True)
    (ROOT / "pheme-results" / "tuning").mkdir(parents=True, exist_ok=True)
    stats = {"folder": name, "inflation": infl, "threshold": thr, "min_tweets": mt, "max_bins": mb,
             **cluster_stats(name)}
    (ROOT / "pheme-results" / "tuning" / f"{name}.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(f"[{i}] training {name}  stats: {stats}", flush=True)
    subprocess.run([PY, "src/train_rumour_gnn.py", "--clusters-dir", f"pheme-clusters/{name}", "--tag", f"tune_{name}",
                    "--seeds", *SEEDS, "--threads", "4", "--save-preds"], cwd=ROOT, check=True)


def summarize():
    rows = []
    for i, (infl, thr, mt, mb) in enumerate(SETTINGS):
        name = folder(infl, thr, mt, mb)
        f = ROOT / "pheme-results" / "runs" / f"tune_{name}.parquet"
        j = ROOT / "pheme-results" / "tuning" / f"{name}.json"
        if not (f.exists() and j.exists()):
            continue
        g, st = pd.read_parquet(f), json.loads(j.read_text(encoding="utf-8"))
        r = {**st, "val_macro_f1": g["val_macro_f1"].mean(), "val_macro_f1_std": g["val_macro_f1"].std(ddof=0)}
        for c in ("accuracy", "precision_true", "recall_true", "f1_true", "f1_false", "macro_f1", "auc"):
            r[f"test_{c}"] = g[f"test_{c}"].mean()
            r[f"test_{c}_std"] = g[f"test_{c}"].std(ddof=0)
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    df.to_parquet(ROOT / "pheme-results" / "tuning_summary.parquet", index=False)
    df.to_csv(ROOT / "pheme-results" / "tuning_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(df[["folder", "clusters", "tweets_in_multi_clusters", "mean_cos_to_centroid_multi", "val_macro_f1",
              "val_macro_f1_std", "test_accuracy", "test_f1_true", "test_f1_false", "test_macro_f1",
              "test_auc"]].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", nargs=2, type=int, metavar=("I", "N"), help="run settings i, i+N, i+2N, ...")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize()
        return
    i0, n = a.part
    for i in range(i0, len(SETTINGS), n):
        run_setting(i)


if __name__ == "__main__":
    main()
