"""Build the final per-window folders for the chosen static window length of each event.

For every event with its chosen window (hours) this produces, from the dataframes only,
    pheme-final-windows/<event>/<h>hr/<window_id>/
        tweets.parquet / .csv           tweets of the window, index 1..N in time order + cluster_id, cluster_size
        propagation_edges.parquet/.csv  reply edges inside the window (src, tgt = index; parent_id, child_id)
        semantic_edges.parquet          hybrid semantic edges (src, tgt = index; sim, cosine, jaccard) with
                                        sim = 0.15*Jaccard + 0.85*cosine > threshold
    pheme-final-windows/windows_summary.parquet / .csv   one row per window (all events)
and the clusters folder pheme-clusters/<name> used for training (node_clusters + windows, all events).

Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/build_final_windows.py --windows charliehebdo=4 ferguson=24 germanwings-crash=8 ^
        ottawashooting=4 sydneysiege=3 --inflation 3 [--threshold 0.4] [--name final_r3]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / "venv" / "Scripts" / "python.exe")
EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", nargs="+", required=True, help="event=hours for all 5 events")
    ap.add_argument("--inflation", type=float, default=3.0)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    hours = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.windows}
    assert set(hours) == set(EVENTS), f"need all events, got {sorted(hours)}"
    name = a.name or f"final_r{a.inflation:g}"
    cl_root = ROOT / "pheme-clusters" / name
    cl_root.mkdir(parents=True, exist_ok=True)

    # 1. hybrid graph + MCL per event (edges saved)
    parts = {}
    for ev in EVENTS:
        h = hours[ev]
        part = f"{name}_parts/{ev}_h{h:g}"
        parts[ev] = ROOT / "pheme-clusters" / part
        if not (parts[ev] / "params.json").exists():
            print(f"hybrid + MCL: {ev} h={h:g}", flush=True)
            subprocess.run([PY, "src/build_hybrid_mcl.py", "--scheme", "static", "--hours", str(h), "--events", ev,
                            "--inflation", str(a.inflation), "--threshold", str(a.threshold), "--out-name", part,
                            "--threads", "8"], cwd=ROOT, check=True)

    # 2. clusters folder for training
    nodes = pd.concat([pd.read_parquet(parts[ev] / "node_clusters.parquet") for ev in EVENTS])
    wins = pd.concat([pd.read_parquet(parts[ev] / "windows.parquet") for ev in EVENTS])
    nodes.to_parquet(cl_root / "node_clusters.parquet", index=False)
    wins.to_parquet(cl_root / "windows.parquet", index=False)
    wins.to_csv(cl_root / "windows.csv", index=False, encoding="utf-8-sig")
    pd.Series({"windows_hours": hours, "inflation": a.inflation, "threshold": a.threshold}).to_json(cl_root / "params.json")

    # 3. per-window folders
    tw = pd.read_parquet(ROOT / "pheme-dataframes" / "tweets.parquet",
                         columns=["event", "tweet_id", "thread_id", "label", "tweet_type", "text", "in_reply_to",
                                  "created_at_utc", "depth", "parent_in_dataset"])
    tw = tw.merge(nodes[["tweet_id", "window_id", "cluster_id", "cluster_size"]], on="tweet_id", how="left", validate="1:1")
    assert tw["window_id"].notna().all()
    out_root = ROOT / "pheme-final-windows"
    summary = []
    for ev in EVENTS:
        h = hours[ev]
        t_ev = tw[tw["event"] == ev]
        w_ev = wins[wins["event"] == ev].set_index("window_id")
        for wid, g in t_ev.groupby("window_id", sort=False):
            d = out_root / ev / f"{h:g}hr" / wid
            d.mkdir(parents=True, exist_ok=True)
            g = g.reset_index(drop=True)
            g.insert(0, "index", range(1, len(g) + 1))
            g.to_parquet(d / "tweets.parquet", index=False)
            g.to_csv(d / "tweets.csv", index=False, encoding="utf-8-sig")
            idx = dict(zip(g["tweet_id"], g["index"]))
            pe = g[g["in_reply_to"].isin(idx)][["in_reply_to", "tweet_id"]].rename(
                columns={"in_reply_to": "parent_id", "tweet_id": "child_id"})
            pe.insert(0, "src", pe["parent_id"].map(idx).astype(int))
            pe.insert(1, "tgt", pe["child_id"].map(idx).astype(int))
            pe = pe.reset_index(drop=True)
            pe.to_parquet(d / "propagation_edges.parquet", index=False)
            pe.to_csv(d / "propagation_edges.csv", index=False, encoding="utf-8-sig")
            src_edges = parts[ev] / "hybrid_edges" / ev / f"{wid}.parquet"
            shutil.copyfile(src_edges, d / "semantic_edges.parquet")
            w = w_ev.loc[wid]
            summary.append({"event": ev, "window_hours": h, "window_id": wid, "window_start_utc": w["window_start_utc"],
                            "window_end_utc": w["window_end_utc"], "tweets": len(g), "threads": g["thread_id"].nunique(),
                            "propagation_edges": len(pe), "semantic_edges": int(w["hybrid_edges"]),
                            "semantic_density": float(w["density"]), "clusters": int(w["clusters"]),
                            "singleton_clusters": int(w["singleton_clusters"]),
                            "largest_cluster_frac": float(w["largest_cluster_frac"])})
        print(f"{ev}: windows written", flush=True)
    df = pd.DataFrame(summary)
    df.to_parquet(out_root / "windows_summary.parquet", index=False)
    df.to_csv(out_root / "windows_summary.csv", index=False, encoding="utf-8-sig")
    print(f"saved {len(df)} windows -> {out_root}; training clusters folder -> {cl_root}")
    (out_root / "windows_config.json").write_text(json.dumps({"hours": hours, "inflation": a.inflation,
                                                              "threshold": a.threshold}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
