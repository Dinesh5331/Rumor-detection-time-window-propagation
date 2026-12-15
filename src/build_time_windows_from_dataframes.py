"""Regenerate the per-window folders (pheme-time-windows/) from the dataframes in
pheme-dataframes/ instead of re-reading the 103k raw tweet files.

The JSON/GraphML files keep exactly the same format as the original
build_time_window_graphs.py output (they are byte-compared against the archived copy in
_archive_old_graphs/pheme-time-windows). Each window folder additionally gets dataframe files.

    pheme-time-windows/
        windows_summary.csv
        <event>/manifest.json
        <event>/<h>hr/<h>_<k>/
            tweets.json                 (unchanged format)
            propagation_graph.json      (unchanged format)
            propagation_graph.graphml   (unchanged format)
            tweets.parquet / .csv       NEW: the window's tweets as a DataFrame (column `index` = node id)
            edges.parquet / .csv        NEW: the window's reply edges (src/tgt = tweet index, plus tweet ids)

Needs pheme-dataframes/ (run build_dataframes.py first).
Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/build_time_windows_from_dataframes.py [--out DIR] [--no-graphml]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from build_time_window_graphs import to_graphml   # same GraphML writer as the original script

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DF_DIR = ROOT / "pheme-dataframes"
TS_FMT = "%Y-%m-%d %H:%M:%S"
INTERVALS = (24, 12, 6, 3)
REC_COLS = ["tweet_id", "created_at_utc", "text", "in_reply_to", "label", "tweet_type",
            "thread_id", "user_id", "user_screen_name", "retweet_count", "favorite_count"]
STAT_COLS = ["nodes", "edges", "connected_nodes", "isolated_nodes", "source_tweets", "rumour_tweets",
             "non_rumour_tweets", "threads", "cross_window_replies", "unresolved_parent_replies"]
DESC = ("Node ids are the 1-based 'index' in tweets.json. "
        "Edge [src, tgt] means tweet tgt replied to tweet src; both are in this window.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "pheme-time-windows"))
    ap.add_argument("--no-graphml", action="store_true")
    args = ap.parse_args()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    tweets = pd.read_parquet(DF_DIR / "tweets.parquet")
    edges = pd.read_parquet(DF_DIR / "edges.parquet")
    wins = pd.read_parquet(DF_DIR / "windows.parquet")
    events = pd.read_parquet(DF_DIR / "events.parquet")
    summary_rows = []

    for ev in events["event"]:
        print(f"=== {ev} ===", flush=True)
        t_ev = tweets[tweets["event"] == ev]
        e_ev = edges[edges["event"] == ev]
        info = events[events["event"] == ev].iloc[0]
        manifest = {"event": ev, "unique_tweets": int(info["unique_tweets"]),
                    "first_tweet_utc": info["first_tweet_utc"].strftime(TS_FMT),
                    "last_tweet_utc": info["last_tweet_utc"].strftime(TS_FMT),
                    "window_origin_utc": info["window_origin_utc"].strftime(TS_FMT), "intervals": {}}
        for h in INTERVALS:
            t_groups = {k: g for k, g in t_ev.groupby(f"win_{h}")}
            e_groups = {k: g for k, g in e_ev[e_ev[f"same_win_{h}"]].groupby(f"win_{h}")}
            w_h = wins[(wins["event"] == ev) & (wins["interval_hours"] == h)].sort_values("window_number")
            windows = []
            for _, w in w_h.iterrows():
                k = int(w["window_number"])
                name = w["window"]
                wdir = out_root / ev / f"{h}hr" / name
                wdir.mkdir(parents=True, exist_ok=True)
                meta = {"event": ev, "interval_hours": h, "window": name, "window_number": k,
                        "window_start_utc": w["window_start_utc"].strftime(TS_FMT),
                        "window_end_utc": w["window_end_utc"].strftime(TS_FMT)}
                stats = {c: int(w[c]) for c in STAT_COLS}

                tw = t_groups.get(k)
                if tw is None:
                    tw = t_ev.iloc[0:0]
                tw = tw.reset_index(drop=True)
                tw.insert(0, "index", range(1, len(tw) + 1))
                idx_of = dict(zip(tw["tweet_id"], tw["index"]))
                recs = []
                for r in tw[["index"] + REC_COLS].to_dict("records"):
                    rec = {"id_str": r["tweet_id"], "created_at_utc": r["created_at_utc"].strftime(TS_FMT),
                           **{c: r[c] for c in REC_COLS[2:]}, "index": int(r["index"])}
                    rec["retweet_count"] = rec["retweet_count"]
                    recs.append(rec)

                ek = e_groups.get(k)
                edge_list, adj = [], defaultdict(list)
                if ek is not None:
                    ed = ek[["parent_id", "child_id"]].copy()
                    ed["src"] = ed["parent_id"].map(idx_of)
                    ed["tgt"] = ed["child_id"].map(idx_of)
                    ed["_o"] = ed["tgt"]
                    ed = ed.sort_values("_o").drop(columns="_o").reset_index(drop=True)
                    for s, d in zip(ed["src"].astype(int), ed["tgt"].astype(int)):
                        edge_list.append([s, d])
                        adj[s].append(d)
                else:
                    ed = pd.DataFrame(columns=["parent_id", "child_id", "src", "tgt"])

                (wdir / "tweets.json").write_text(json.dumps(
                    {**meta, "total": len(recs), "tweets": recs}, indent=2, ensure_ascii=False),
                    encoding="utf-8")
                (wdir / "propagation_graph.json").write_text(json.dumps({
                    **meta, "description": DESC, **stats,
                    "adjacency_list": {str(a): v for a, v in sorted(adj.items())},
                    "edge_list": edge_list}, indent=2), encoding="utf-8")
                if not args.no_graphml:
                    to_graphml(recs, edge_list, wdir / "propagation_graph.graphml")

                # NEW: dataframe files for the window
                tw.to_parquet(wdir / "tweets.parquet", index=False)
                tw.to_csv(wdir / "tweets.csv", index=False, encoding="utf-8-sig")
                ed.to_parquet(wdir / "edges.parquet", index=False)
                ed.to_csv(wdir / "edges.csv", index=False, encoding="utf-8-sig")

                windows.append({"window": name, "window_start_utc": meta["window_start_utc"],
                                "window_end_utc": meta["window_end_utc"],
                                "nodes": stats["nodes"], "edges": stats["edges"]})
                summary_rows.append({**meta, **stats})
            manifest["intervals"][f"{h}hr"] = {
                "num_windows": len(windows), "non_empty": sum(1 for x in windows if x["nodes"]),
                "windows": windows}
            print(f"  {h:>2}h: {len(windows)} windows", flush=True)
        (out_root / ev).mkdir(parents=True, exist_ok=True)
        (out_root / ev / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with (out_root / "windows_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"Done -> {out_root}")


if __name__ == "__main__":
    main()
