"""Per-event statistics of the whole project (dataset, propagation graphs, windows, semantic graphs, clusters).
Reads only the dataframe / result files. Writes pheme-results/event_stats.{parquet,csv} (one row per event + a TOTAL row).
Usage (from D:\\Research): venv\\Scripts\\python.exe src/event_stats.py [--clusters-dir pheme-clusters/<folder>]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rumour_common import get_splits

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters-dir", default="pheme-clusters/final_r4")
    a = ap.parse_args()
    DF = ROOT / "pheme-dataframes"
    ev = pd.read_parquet(DF / "events.parquet").set_index("event")
    th = pd.read_parquet(DF / "threads.parquet")
    tw = pd.read_parquet(DF / "tweets.parquet", columns=["event", "label", "tweet_type", "depth", "parent_missing"])
    ed = pd.read_parquet(DF / "edges.parquet", columns=["event", "reply_delay_sec"])
    win = pd.read_parquet(DF / "windows.parquet")
    sem = pd.read_parquet(ROOT / "pheme-semantic-graphs" / "semantic_windows.parquet")
    cl_w = pd.read_parquet(ROOT / a.clusters_dir / "windows.parquet")
    sp = get_splits()
    rows = []
    for e in EVENTS:
        t, h = th[th["event"] == e], tw[tw["event"] == e]
        r = {"event": e,
             "threads": len(t), "rumour_threads": int((t["label"] == "rumours").sum()),
             "non_rumour_threads": int((t["label"] == "non-rumours").sum()),
             "rumour_share": float((t["label"] == "rumours").mean()),
             "raw_tweet_files": int(ev.loc[e, "raw_tweet_files"]), "duplicates_removed": int(ev.loc[e, "duplicates_removed"]),
             "unique_tweets": int(ev.loc[e, "unique_tweets"]),
             "tweets_in_rumour_threads": int((h["label"] == "rumours").sum()),
             "first_tweet_utc": ev.loc[e, "first_tweet_utc"], "last_tweet_utc": ev.loc[e, "last_tweet_utc"],
             "duration_days": float((ev.loc[e, "last_tweet_utc"] - ev.loc[e, "first_tweet_utc"]).total_seconds() / 86400),
             "reply_edges": int(ev.loc[e, "reply_edges"]), "unresolved_parent_replies": int(ev.loc[e, "unresolved_parent_replies"]),
             "avg_tweets_per_thread": float(t["n_tweets"].mean()), "max_tweets_per_thread": int(t["n_tweets"].max()),
             "single_tweet_threads": int((t["n_tweets"] == 1).sum()),
             "avg_max_depth": float(t["max_depth"].mean()), "max_depth": int(t["max_depth"].max()),
             "median_reply_delay_min": float(ed[ed["event"] == e]["reply_delay_sec"].median() / 60)}
        for hh in (24, 12, 6, 3):
            w = win[(win["event"] == e) & (win["interval_hours"] == hh)]
            s = sem[(sem["event"] == e) & (sem["interval_hours"] == hh)]
            r[f"windows_{hh}h"] = len(w)
            r[f"nonempty_windows_{hh}h"] = int((w["nodes"] > 0).sum())
            r[f"max_window_tweets_{hh}h"] = int(w["nodes"].max())
            r[f"prop_edges_in_window_{hh}h"] = int(w["edges"].sum())
            r[f"cosine_semantic_edges_{hh}h"] = int(s["semantic_edges"].sum())
        c = cl_w[cl_w["event"] == e]
        r.update({"final_windows": len(c), "final_window_median_tweets": float(c["nodes"].median()),
                  "final_window_max_tweets": int(c["nodes"].max()), "final_window_hours": float(c["span_hours"].median()),
                  "hybrid_edges_final": int(c["hybrid_edges"].sum()), "hybrid_density_median": float(c["density"].median()),
                  "clusters": int(c["clusters"].sum()), "singleton_clusters": int(c["singleton_clusters"].sum()),
                  "largest_cluster_frac_median": float(c["largest_cluster_frac"].median())})
        s_ = sp[sp["event"] == e]["split"].value_counts()
        r.update({"train_threads": int(s_.get("train", 0)), "val_threads": int(s_.get("val", 0)), "test_threads": int(s_.get("test", 0))})
        rows.append(r)
    df = pd.DataFrame(rows)
    tot = df.drop(columns=["event"]).select_dtypes("number").sum()
    tot["rumour_share"] = tot["rumour_threads"] / tot["threads"]
    for c in tot.index:                                  # sums are wrong for averages / medians / maxima
        if c.startswith(("avg_", "median_", "final_window_median")) or c.endswith(("_median", "_frac_median"))                 or c in ("duration_days", "final_window_hours"):
            tot[c] = np.nan
        elif c.startswith(("max_", "final_window_max")):
            tot[c] = df[c].max()
    tot["avg_tweets_per_thread"] = df["unique_tweets"].sum() / df["threads"].sum()
    tot = pd.concat([pd.Series({"event": "TOTAL"}), tot])
    df = pd.concat([df, tot.to_frame().T], ignore_index=True)
    (ROOT / "pheme-results").mkdir(exist_ok=True)
    df.to_parquet(ROOT / "pheme-results" / "event_stats.parquet", index=False)
    try:
        df.to_csv(ROOT / "pheme-results" / "event_stats.csv", index=False, encoding="utf-8-sig")
    except PermissionError:                              # the old csv is open/locked elsewhere: write a new name
        df.to_csv(ROOT / "pheme-results" / "event_stats_final.csv", index=False, encoding="utf-8-sig")
        print("event_stats.csv is locked; wrote event_stats_final.csv instead")
    pd.set_option("display.width", 250)
    print(df.set_index("event").T.to_string())


if __name__ == "__main__":
    main()
