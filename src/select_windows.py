"""Choose the best STATIC window length for each event.

Candidates: 2, 3, 4, 6, 8, 12, 24 hours (windows start at the event's first tweet floored to the hour, the same
origin as the propagation windows). A candidate is eligible for an event only if its busiest window has
<= 11,000 tweets (dense Markov clustering stays tractable); otherwise that event falls back to 3 h for that run.

Pipeline
  1. cluster(event, h): hybrid similarity (0.15 Jaccard + 0.85 cosine, edge > 0.4) + MCL per window
     -> pheme-clusters/static_cache/<event>_h<h>_r<inflation>/   (each combination is computed once)
  2. assemble(h): one clusters folder per candidate = every event with window h (or the 3 h fallback)
     -> pheme-clusters/cand_h<h>_r<inflation>/
  3. train the GAT (5 seeds) on each assembled folder, pooled over all events
  4. summarize: per event, mean VALIDATION macro-F1 for each h (eligible h only). The best h per event is
     chosen on validation, never on test.

Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/select_windows.py --run [--inflation 3]
    venv\\Scripts\\python.exe src/select_windows.py --summarize [--inflation 3]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / "venv" / "Scripts" / "python.exe")
EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")
HOURS = (2, 3, 4, 6, 8, 12, 24)
FALLBACK = 3
CAP = 11000


def cache_dir(ev, h, r):
    return ROOT / "pheme-clusters" / "static_cache" / f"{ev}_h{h}_r{r:g}"


def eligible(diag: pd.DataFrame, ev: str, h: int) -> bool:
    row = diag[(diag.event == ev) & (diag.hours == h)].iloc[0]
    return int(row.max_tweets) <= CAP


def cluster_one(ev, h, r):
    d = cache_dir(ev, h, r)
    if (d / "params.json").exists():
        return
    print(f"clustering {ev} h={h}", flush=True)
    subprocess.run([PY, "src/build_hybrid_mcl.py", "--scheme", "static", "--hours", str(h), "--events", ev,
                    "--inflation", str(r), "--out-name", f"static_cache/{ev}_h{h}_r{r:g}", "--no-edges",
                    "--threads", "4"], cwd=ROOT, check=True)


def assemble(h, r, mapping=None, name=None):
    """Concatenate per-event cache folders into one clusters folder usable by train_rumour_gnn.py."""
    mapping = mapping or {ev: (h if (cache_dir(ev, h, r) / "params.json").exists() else FALLBACK) for ev in EVENTS}
    out = ROOT / "pheme-clusters" / (name or f"cand_h{h}_r{r:g}")
    out.mkdir(parents=True, exist_ok=True)
    nodes = pd.concat([pd.read_parquet(cache_dir(ev, mapping[ev], r) / "node_clusters.parquet") for ev in EVENTS])
    wins = pd.concat([pd.read_parquet(cache_dir(ev, mapping[ev], r) / "windows.parquet") for ev in EVENTS])
    nodes.to_parquet(out / "node_clusters.parquet", index=False)
    wins.to_parquet(out / "windows.parquet", index=False)
    wins.to_csv(out / "windows.csv", index=False, encoding="utf-8-sig")
    pd.Series({"mapping": mapping, "inflation": r}).to_json(out / "params.json")
    return out.name, mapping


def train_one(h, r):
    name, mapping = assemble(h, r)
    tag = f"win_cand_h{h}_r{r:g}"
    print(f"training {tag} mapping={mapping}", flush=True)
    subprocess.run([PY, "src/train_rumour_gnn.py", "--clusters-dir", f"pheme-clusters/{name}", "--tag", tag,
                    "--seeds", "0", "1", "2", "3", "4", "--threads", "4", "--save-preds"], cwd=ROOT, check=True)


def run(r):
    diag = pd.read_parquet(ROOT / "pheme-results" / "window_diagnostics.parquet")
    jobs = [(ev, h) for h in HOURS for ev in EVENTS if eligible(diag, ev, h)]
    jobs.sort(key=lambda j: -int(diag[(diag.event == j[0]) & (diag.hours == j[1])].iloc[0].max_tweets))
    print(f"{len(jobs)} (event, window) clusterings", flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(lambda j: cluster_one(j[0], j[1], r), jobs))
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(lambda h: train_one(h, r), HOURS))


def summarize(r):
    diag = pd.read_parquet(ROOT / "pheme-results" / "window_diagnostics.parquet")
    rows = []
    for h in HOURS:
        f = ROOT / "pheme-results" / "runs" / f"win_cand_h{h}_r{r:g}.parquet"
        if not f.exists():
            continue
        g = pd.read_parquet(f)
        for ev in EVENTS:
            if not eligible(diag, ev, h):
                continue
            rows.append({"event": ev, "hours": h,
                         "val_macro_f1": g[f"val_ev_{ev}_macro_f1"].mean(), "val_macro_f1_std": g[f"val_ev_{ev}_macro_f1"].std(ddof=0),
                         "val_accuracy": g[f"val_ev_{ev}_accuracy"].mean(), "val_n": int(g[f"val_ev_{ev}_n"].iloc[0]),
                         "overall_val_macro_f1": g["val_macro_f1"].mean()})
    df = pd.DataFrame(rows)
    df = df.merge(diag[["event", "hours", "windows", "nonempty", "max_tweets", "peak_share", "edge_retention"]],
                  on=["event", "hours"])
    df.to_parquet(ROOT / "pheme-results" / f"window_selection_r{r:g}.parquet", index=False)
    df.to_csv(ROOT / "pheme-results" / f"window_selection_r{r:g}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    for ev in EVENTS:
        print(f"\n{ev}"); print(df[df.event == ev].drop(columns="event").round(4).to_string(index=False))
    best = df.loc[df.groupby("event")["val_macro_f1"].idxmax()][["event", "hours", "val_macro_f1"]]
    print("\nbest window per event by validation macro-F1:\n", best.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--inflation", type=float, default=3.0)
    a = ap.parse_args()
    if a.run:
        run(a.inflation)
    if a.summarize:
        summarize(a.inflation)


if __name__ == "__main__":
    main()
