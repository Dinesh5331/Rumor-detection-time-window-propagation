"""Split every PHEME event into fixed time windows (24h / 12h / 6h / 3h) and build a
propagation graph for each window.

Windows start at the event's first tweet, floored to the hour (same alignment as
event_histograms.py and the Ferguson window_analysis), and run until the last tweet.
Windows are numbered from 1; empty windows are still written so that the number
always maps to the same time slot.

Output (new tree, nothing existing is overwritten):
    pheme-time-windows/
        windows_summary.csv                    one row per window, all events/intervals
        <event>/
            manifest.json                      window list per interval
            24hr/24_1/tweets.json              tweets in the window, indexed 1..N by time
            24hr/24_1/propagation_graph.json   reply edges inside the window (index-based)
            24hr/24_1/propagation_graph.graphml
            12hr/12_1/... 6hr/6_1/... 3hr/3_1/...

Edge rule: parent -> reply, added only when both tweets fall in the same window.
Replies whose parent is in an earlier window are counted (cross_window_replies) but
not linked.

Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/build_time_window_graphs.py
    venv\\Scripts\\python.exe src/build_time_window_graphs.py --events ferguson --intervals 24 12
    venv\\Scripts\\python.exe src/build_time_window_graphs.py --png     # also draw each graph (slow)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import networkx as nx

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "pheme-rnr-dataset"
OUT_ROOT = ROOT / "pheme-time-windows"
EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")
INTERVALS = (24, 12, 6, 3)
TWITTER_FMT = "%a %b %d %H:%M:%S %z %Y"
TS_FMT = "%Y-%m-%d %H:%M:%S"


def parse_utc(raw: str) -> datetime | None:
    try:
        return datetime.strptime(raw.strip(), TWITTER_FMT).astimezone(timezone.utc)
    except (ValueError, AttributeError):
        return None


def load_event(event: str) -> list[dict]:
    """Load all tweets of an event, de-duplicated by tweet id, sorted by time."""
    by_id: dict[str, dict] = {}
    skipped = 0
    for label in ("rumours", "non-rumours"):
        label_dir = DATASET / event / label
        if not label_dir.is_dir():
            continue
        for thread_dir in label_dir.iterdir():
            if not thread_dir.is_dir():
                continue
            for sub in ("source-tweet", "reactions"):
                sub_dir = thread_dir / sub
                if not sub_dir.is_dir():
                    continue
                for jp in sub_dir.glob("*.json"):
                    if jp.name.startswith("._"):
                        continue
                    try:
                        d = json.loads(jp.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
                        skipped += 1
                        continue
                    if not isinstance(d, dict) or "created_at" not in d:
                        skipped += 1
                        continue
                    dt = parse_utc(d["created_at"])
                    if dt is None:
                        skipped += 1
                        continue
                    tid = str(d.get("id_str") or d.get("id", ""))
                    is_source = sub == "source-tweet"
                    # Ferguson copies some source tweets into reactions/: keep the source copy.
                    if tid in by_id and (by_id[tid]["tweet_type"] == "source" or not is_source):
                        continue
                    parent = str(d.get("in_reply_to_status_id_str") or d.get("in_reply_to_status_id") or "")
                    if parent == tid:
                        parent = ""
                    user = d.get("user") or {}
                    by_id[tid] = {
                        "id_str": tid,
                        "created_at_utc": dt.strftime(TS_FMT),
                        "_dt": dt,
                        "text": d.get("text", ""),
                        "in_reply_to": parent,
                        "label": label,
                        "tweet_type": "source" if is_source else "reaction",
                        "thread_id": thread_dir.name,
                        "user_id": str(user.get("id_str") or user.get("id", "")),
                        "user_screen_name": user.get("screen_name", ""),
                        "retweet_count": d.get("retweet_count", 0),
                        "favorite_count": d.get("favorite_count", 0),
                    }
    tweets = sorted(by_id.values(), key=lambda r: (r["_dt"], r["id_str"]))
    if skipped:
        print(f"  [{event}] skipped {skipped} unreadable/undated files")
    return tweets


def build_window(tweets: list[dict], all_ids: dict[str, datetime]):
    """Index tweets 1..N and build reply edges inside the window."""
    recs = []
    for i, t in enumerate(tweets, 1):
        r = {k: v for k, v in t.items() if k != "_dt"}
        r["index"] = i
        recs.append(r)
    id2idx = {r["id_str"]: r["index"] for r in recs}
    adj: dict[int, list[int]] = defaultdict(list)
    edges: list[list[int]] = []
    cross = missing = 0
    for r in recs:
        p = r["in_reply_to"]
        if not p:
            continue
        if p in id2idx:
            adj[id2idx[p]].append(r["index"])
            edges.append([id2idx[p], r["index"]])
        elif p in all_ids:
            cross += 1      # parent exists in the event but in another window
        else:
            missing += 1    # parent not in the dataset at all
    touched = {n for e in edges for n in e}
    stats = {
        "nodes": len(recs),
        "edges": len(edges),
        "connected_nodes": len(touched),
        "isolated_nodes": len(recs) - len(touched),
        "source_tweets": sum(r["tweet_type"] == "source" for r in recs),
        "rumour_tweets": sum(r["label"] == "rumours" for r in recs),
        "non_rumour_tweets": sum(r["label"] == "non-rumours" for r in recs),
        "threads": len({r["thread_id"] for r in recs}),
        "cross_window_replies": cross,
        "unresolved_parent_replies": missing,
    }
    return recs, dict(adj), edges, stats


def to_graphml(recs, edges, path: Path):
    G = nx.DiGraph()
    for r in recs:
        G.add_node(r["index"], tweet_id=r["id_str"], created_at_utc=r["created_at_utc"],
                   text=r["text"], label=r["label"], tweet_type=r["tweet_type"],
                   thread_id=r["thread_id"], user_id=r["user_id"])
    G.add_edges_from(edges)
    nx.write_graphml(G, path)
    return G


def draw(G, title: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#EF5350" if G.nodes[n]["label"] == "rumours" else "#42A5F5" for n in G.nodes]
    fig, ax = plt.subplots(figsize=(14, 10))
    pos = nx.spring_layout(G, seed=42, k=0.5) if G.number_of_nodes() else {}
    nx.draw_networkx_nodes(G, pos, node_size=15, node_color=colors, alpha=0.85, ax=ax)
    nx.draw_networkx_edges(G, pos, arrows=True, arrowsize=5, edge_color="#607D8B",
                           alpha=0.35, width=0.5, ax=ax)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def process_event(event: str, intervals, png: bool, summary_rows: list[dict]):
    print(f"\n=== {event} ===")
    tweets = load_event(event)
    if not tweets:
        print("  no tweets found")
        return
    all_ids = {t["id_str"]: t["_dt"] for t in tweets}
    first, last = tweets[0]["_dt"], tweets[-1]["_dt"]
    origin = first.replace(minute=0, second=0, microsecond=0)
    print(f"  {len(tweets)} unique tweets  {first:%Y-%m-%d %H:%M} -> {last:%Y-%m-%d %H:%M} UTC")

    manifest = {"event": event, "unique_tweets": len(tweets),
                "first_tweet_utc": first.strftime(TS_FMT), "last_tweet_utc": last.strftime(TS_FMT),
                "window_origin_utc": origin.strftime(TS_FMT), "intervals": {}}

    for h in intervals:
        step = timedelta(hours=h)
        n_win = int((last - origin) // step) + 1
        buckets: list[list[dict]] = [[] for _ in range(n_win)]
        for t in tweets:
            buckets[int((t["_dt"] - origin) // step)].append(t)
        assert sum(map(len, buckets)) == len(tweets)

        int_dir = OUT_ROOT / event / f"{h}hr"
        windows = []
        for k, bucket in enumerate(buckets, 1):
            w_start = origin + (k - 1) * step
            w_end = w_start + step
            name = f"{h}_{k}"
            wdir = int_dir / name
            wdir.mkdir(parents=True, exist_ok=True)
            recs, adj, edges, stats = build_window(bucket, all_ids)
            meta = {"event": event, "interval_hours": h, "window": name, "window_number": k,
                    "window_start_utc": w_start.strftime(TS_FMT), "window_end_utc": w_end.strftime(TS_FMT)}
            (wdir / "tweets.json").write_text(json.dumps(
                {**meta, "total": len(recs), "tweets": recs}, indent=2, ensure_ascii=False), encoding="utf-8")
            (wdir / "propagation_graph.json").write_text(json.dumps({
                **meta,
                "description": "Node ids are the 1-based 'index' in tweets.json. "
                               "Edge [src, tgt] means tweet tgt replied to tweet src; both are in this window.",
                **stats,
                "adjacency_list": {str(k2): v for k2, v in sorted(adj.items())},
                "edge_list": edges,
            }, indent=2), encoding="utf-8")
            G = to_graphml(recs, edges, wdir / "propagation_graph.graphml")
            if png and recs:
                draw(G, f"{event} {name}  {meta['window_start_utc']} -> {meta['window_end_utc']} UTC  "
                        f"nodes={stats['nodes']} edges={stats['edges']}", wdir / "propagation_graph.png")
            windows.append({**{k2: meta[k2] for k2 in ("window", "window_start_utc", "window_end_utc")},
                            "nodes": stats["nodes"], "edges": stats["edges"]})
            summary_rows.append({**meta, **stats})
        manifest["intervals"][f"{h}hr"] = {"num_windows": n_win,
                                           "non_empty": sum(1 for b in buckets if b),
                                           "windows": windows}
        print(f"  {h:>2}h: {n_win:4d} windows ({sum(1 for b in buckets if b)} non-empty), "
              f"{sum(w['edges'] for w in windows)} in-window edges")
    (OUT_ROOT / event / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", nargs="+", default=list(EVENTS), choices=EVENTS)
    ap.add_argument("--intervals", nargs="+", type=int, default=list(INTERVALS))
    ap.add_argument("--png", action="store_true", help="draw a PNG per non-empty window (slow)")
    args = ap.parse_args()

    OUT_ROOT.mkdir(exist_ok=True)
    rows: list[dict] = []
    for ev in args.events:
        process_event(ev, args.intervals, args.png, rows)

    summary = OUT_ROOT / "windows_summary.csv"
    # Merge with existing rows for events not processed in this run
    keep = []
    if summary.exists():
        with summary.open(encoding="utf-8", newline="") as f:
            keep = [r for r in csv.DictReader(f)
                    if not (r["event"] in args.events and int(r["interval_hours"]) in args.intervals)]
    all_rows = keep + rows
    if all_rows:
        with summary.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys() if rows else all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    print(f"\nDone. Summary -> {summary}")


if __name__ == "__main__":
    main()
