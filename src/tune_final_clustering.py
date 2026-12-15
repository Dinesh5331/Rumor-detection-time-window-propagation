"""Tune the clustering settings on the FINAL per-event windows (the windows chosen by select_windows.py).

For each (MCL inflation, hybrid edge threshold): cluster the 5 chosen (event, window-hours) combinations
(no edge files), assemble pheme-clusters/tune_final_r<r>_t<thr>/ and train the plain GAT (5 seeds, tag
tunefin_r<r>_t<thr>). Compare on VALIDATION macro-F1 only.
The hybrid formula stays 0.15*Jaccard + 0.85*cosine.

Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/tune_final_clustering.py --run
    venv\\Scripts\\python.exe src/tune_final_clustering.py --summarize
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from tune_clustering import cluster_stats

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / "venv" / "Scripts" / "python.exe")
EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")
HOURS = json.loads((ROOT / "pheme-results" / "best_windows.json").read_text(encoding="utf-8"))["hours"]
# (inflation, threshold); (3, 0.4) is the existing final_r3 run
SETTINGS = [(2.0, 0.4), (4.0, 0.4), (6.0, 0.4), (3.0, 0.3), (3.0, 0.5), (3.0, 0.6)]


def tname(r, t):
    return f"r{r:g}_t{t:g}"


def run_one(r, t):
    parts = ROOT / "pheme-clusters" / f"tune_final_{tname(r, t)}_parts"
    for ev in EVENTS:
        h = HOURS[ev]
        d = parts / f"{ev}_h{h:g}"
        if not (d / "params.json").exists():
            subprocess.run([PY, "src/build_hybrid_mcl.py", "--scheme", "static", "--hours", str(h), "--events", ev,
                            "--inflation", str(r), "--threshold", str(t), "--no-edges", "--threads", "4",
                            "--out-name", f"tune_final_{tname(r, t)}_parts/{ev}_h{h:g}"], cwd=ROOT, check=True)
    out = ROOT / "pheme-clusters" / f"tune_final_{tname(r, t)}"
    out.mkdir(exist_ok=True)
    pd.concat([pd.read_parquet(parts / f"{ev}_h{HOURS[ev]:g}" / "node_clusters.parquet") for ev in EVENTS]).to_parquet(
        out / "node_clusters.parquet", index=False)
    pd.concat([pd.read_parquet(parts / f"{ev}_h{HOURS[ev]:g}" / "windows.parquet") for ev in EVENTS]).to_parquet(
        out / "windows.parquet", index=False)
    (ROOT / "pheme-results" / "tuning").mkdir(parents=True, exist_ok=True)
    stats = {"inflation": r, "threshold": t, **cluster_stats(f"tune_final_{tname(r, t)}")}
    (ROOT / "pheme-results" / "tuning" / f"tune_final_{tname(r, t)}.json").write_text(json.dumps(stats), encoding="utf-8")
    subprocess.run([PY, "src/train_rumour_gnn.py", "--clusters-dir", f"pheme-clusters/tune_final_{tname(r, t)}",
                    "--tag", f"tunefin_{tname(r, t)}", "--seeds", "0", "1", "2", "3", "4", "--threads", "4"],
                   cwd=ROOT, check=True)


def summarize():
    rows = []
    cands = [(3.0, 0.4, ROOT / "pheme-results" / "runs" / "fin_r3_base.parquet", None)] + [
        (r, t, ROOT / "pheme-results" / "runs" / f"tunefin_{tname(r, t)}.parquet",
         ROOT / "pheme-results" / "tuning" / f"tune_final_{tname(r, t)}.json") for r, t in SETTINGS]
    for r, t, f, j in cands:
        if not f.exists():
            continue
        g = pd.read_parquet(f)
        row = {"inflation": r, "threshold": t, "val_macro_f1": g["val_macro_f1"].mean(),
               "val_macro_f1_std": g["val_macro_f1"].std(ddof=0)}
        for c in ("accuracy", "f1_true", "f1_false", "macro_f1", "auc"):
            row[f"test_{c}"] = g[f"test_{c}"].mean()
        if j is not None and j.exists():
            st = json.loads(j.read_text(encoding="utf-8"))
            row.update({k: st[k] for k in ("clusters", "tweets_in_multi_clusters", "mean_cos_to_centroid_multi",
                                           "hybrid_density_median")})
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    df.to_csv(ROOT / "pheme-results" / "tuning_final_clustering.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.run:
        with ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(lambda s: run_one(*s), SETTINGS))
    if a.summarize:
        summarize()


if __name__ == "__main__":
    main()
