"""Build pandas DataFrames (parquet + csv) of the PHEME tweets, reply edges, source-tweet
cascades and 24/12/6/3-hour time windows. Replaces the graph-file outputs (GraphML/JSON) with
tables that are easy to filter and aggregate.

Output: pheme-dataframes/
    tweets.parquet/.csv     one row per unique tweet (all events); includes the window number
                            of every tweet for each interval (win_24, win_12, win_6, win_3)
    edges.parquet/.csv      one row per reply edge parent -> child (parent exists in the dataset);
                            same_win_<h> is True when parent and child fall in the same window
    threads.parquet/.csv    one row per source tweet = propagation graph (cascade) statistics
    windows.parquet/.csv    one row per (event, interval, window): size, edges, labels, ...
    events.parquet/.csv     one row per event: totals and a count check

Rules
- Tweets de-duplicated by id (Ferguson copies 772 source tweets into reactions/; the source copy is kept).
- A reply to itself is ignored. Replies whose parent is not in the dataset get parent_missing=True and no edge.
- Windows start at the event's first tweet floored to the hour and are numbered from 1
  (window name "<h>_<k>", e.g. 24_1). Empty windows are included in windows.*.

Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/build_dataframes.py
Then in Python:  pd.read_parquet("pheme-dataframes/tweets.parquet")
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "pheme-rnr-dataset"
OUT = ROOT / "pheme-dataframes"
EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")
INTERVALS = (24, 12, 6, 3)
TWITTER_FMT = "%a %b %d %H:%M:%S %z %Y"


def load_event(event: str) -> tuple[pd.DataFrame, int]:
    """Return (unique tweets DataFrame, number of raw tweet files read)."""
    rows, n_files = [], 0
    for label in ("rumours", "non-rumours"):
        ldir = DATASET / event / label
        if not ldir.is_dir():
            continue
        for tdir in ldir.iterdir():
            if not tdir.is_dir():
                continue
            for sub in ("source-tweet", "reactions"):
                sdir = tdir / sub
                if not sdir.is_dir():
                    continue
                for jp in sdir.glob("*.json"):
                    if jp.name.startswith("._"):
                        continue
                    try:
                        d = json.loads(jp.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
                        continue
                    if not isinstance(d, dict) or "created_at" not in d:
                        continue
                    n_files += 1
                    u = d.get("user") or {}
                    rows.append({
                        "event": event,
                        "tweet_id": str(d.get("id_str") or d.get("id", "")),
                        "thread_id": tdir.name,
                        "label": label,
                        "tweet_type": "source" if sub == "source-tweet" else "reaction",
                        "created_at": d["created_at"],
                        "text": d.get("text", ""),
                        "in_reply_to": str(d.get("in_reply_to_status_id_str")
                                           or d.get("in_reply_to_status_id") or ""),
                        "user_id": str(u.get("id_str") or u.get("id", "")),
                        "user_screen_name": u.get("screen_name", ""),
                        "retweet_count": d.get("retweet_count", 0),
                        "favorite_count": d.get("favorite_count", 0),
                    })
    df = pd.DataFrame(rows)
    df["created_at_utc"] = (pd.to_datetime(df.pop("created_at"), format=TWITTER_FMT, utc=True)
                            .dt.tz_localize(None))
    # de-duplicate: keep the source copy, else the first occurrence
    df["_src"] = (df["tweet_type"] == "source").astype(int)
    df = (df.sort_values(["tweet_id", "_src"], ascending=[True, False])
            .drop_duplicates("tweet_id", keep="first").drop(columns="_src"))
    df.loc[df["in_reply_to"] == df["tweet_id"], "in_reply_to"] = ""      # ignore self-replies
    df = df.sort_values(["created_at_utc", "tweet_id"]).reset_index(drop=True)
    return df, n_files


def add_depth(df: pd.DataFrame) -> pd.Series:
    """Depth in the reply tree: source / orphan roots = 0, reply = parent depth + 1."""
    parent = dict(zip(df["tweet_id"], df["in_reply_to"]))
    depth: dict[str, int] = {}
    for tid in df["tweet_id"]:
        chain, cur = [], tid
        while cur not in depth:
            p = parent.get(cur, "")
            if p == "" or p not in parent or p in chain or p == cur:   # root, orphan or cycle guard
                depth[cur] = 0
                break
            chain.append(cur)
            cur = p
        base = depth[cur]
        for node in reversed(chain):
            base += 1
            depth[node] = base
    return df["tweet_id"].map(depth)


def process_event(event: str):
    df, n_files = load_event(event)
    ids = set(df["tweet_id"])
    first, last = df["created_at_utc"].iloc[0], df["created_at_utc"].iloc[-1]
    origin = first.floor("h")

    df["parent_in_dataset"] = df["in_reply_to"].isin(ids)
    df["parent_missing"] = (df["in_reply_to"] != "") & ~df["parent_in_dataset"]
    df["depth"] = add_depth(df)
    df["hours_since_event_start"] = (df["created_at_utc"] - first).dt.total_seconds() / 3600
    for h in INTERVALS:
        df[f"win_{h}"] = ((df["created_at_utc"] - origin) // pd.Timedelta(hours=h) + 1).astype(int)

    # edges (parent exists in the dataset)
    e = df[df["parent_in_dataset"]][["event", "thread_id", "label", "in_reply_to", "tweet_id",
                                     "created_at_utc"] + [f"win_{h}" for h in INTERVALS]].copy()
    e = e.rename(columns={"in_reply_to": "parent_id", "tweet_id": "child_id",
                          "created_at_utc": "child_time"})
    ptime = df.set_index("tweet_id")["created_at_utc"]
    e["parent_time"] = e["parent_id"].map(ptime)
    e["reply_delay_sec"] = (e["child_time"] - e["parent_time"]).dt.total_seconds()
    pw = {h: e["parent_id"].map(df.set_index("tweet_id")[f"win_{h}"]) for h in INTERVALS}
    for h in INTERVALS:
        e[f"parent_win_{h}"] = pw[h]
        e[f"same_win_{h}"] = e[f"win_{h}"] == pw[h]
    e = e.reset_index(drop=True)

    # windows
    wrows = []
    for h in INTERVALS:
        n_win = int((last - origin) // pd.Timedelta(hours=h)) + 1
        step = pd.Timedelta(hours=h)
        g = df.groupby(f"win_{h}")
        ew = e[e[f"same_win_{h}"]]
        for k in range(1, n_win + 1):
            sub = df[df[f"win_{h}"] == k] if k in g.groups else df.iloc[0:0]
            ek = ew[ew[f"win_{h}"] == k]
            touched = pd.concat([ek["parent_id"], ek["child_id"]]).nunique() if len(ek) else 0
            cross = e[(e[f"win_{h}"] == k) & ~e[f"same_win_{h}"]]
            wrows.append({
                "event": event, "interval_hours": h, "window": f"{h}_{k}", "window_number": k,
                "window_start_utc": origin + (k - 1) * step, "window_end_utc": origin + k * step,
                "nodes": len(sub), "edges": len(ek), "connected_nodes": touched,
                "isolated_nodes": len(sub) - touched,
                "source_tweets": int((sub["tweet_type"] == "source").sum()),
                "rumour_tweets": int((sub["label"] == "rumours").sum()),
                "non_rumour_tweets": int((sub["label"] == "non-rumours").sum()),
                "threads": sub["thread_id"].nunique(),
                "cross_window_replies": len(cross),
                "unresolved_parent_replies": int(sub["parent_missing"].sum()),
            })
    w = pd.DataFrame(wrows)

    # threads = source-tweet propagation graphs (cascades)
    thr = df.groupby("thread_id").agg(
        event=("event", "first"), label=("label", "first"), n_tweets=("tweet_id", "size"),
        n_reactions=("tweet_type", lambda s: int((s == "reaction").sum())),
        first_tweet_utc=("created_at_utc", "min"), last_tweet_utc=("created_at_utc", "max"),
        max_depth=("depth", "max"), avg_depth=("depth", "mean"),
        unresolved_replies=("parent_missing", "sum"),
        n_users=("user_id", "nunique"), total_retweets=("retweet_count", "sum"),
    ).reset_index()
    thr["duration_hours"] = (thr["last_tweet_utc"] - thr["first_tweet_utc"]).dt.total_seconds() / 3600
    edge_counts = e.groupby("thread_id").size()
    thr["n_edges"] = thr["thread_id"].map(edge_counts).fillna(0).astype(int)
    outdeg = e.groupby(["thread_id", "parent_id"]).size().groupby("thread_id").max()
    thr["max_out_degree"] = thr["thread_id"].map(outdeg).fillna(0).astype(int)
    src = df[df["tweet_type"] == "source"].set_index("thread_id")
    thr["source_tweet_id"] = thr["thread_id"].map(src["tweet_id"])
    thr["source_text"] = thr["thread_id"].map(src["text"])
    for h in INTERVALS:
        thr[f"source_win_{h}"] = thr["thread_id"].map(src[f"win_{h}"])
    thr["is_rumour"] = (thr["label"] == "rumours").astype(int)
    ev = {"event": event, "raw_tweet_files": n_files, "unique_tweets": len(df),
          "duplicates_removed": n_files - len(df), "threads": len(thr),
          "rumour_threads": int(thr["is_rumour"].sum()), "reply_edges": len(e),
          "unresolved_parent_replies": int(df["parent_missing"].sum()),
          "first_tweet_utc": first, "last_tweet_utc": last, "window_origin_utc": origin}
    for h in INTERVALS:
        n = w[w["interval_hours"] == h]
        ev[f"windows_{h}"] = len(n)
        ev[f"window_nodes_sum_{h}"] = int(n["nodes"].sum())
    ev["totals_match"] = all(ev[f"window_nodes_sum_{h}"] == len(df) for h in INTERVALS)
    return df, e, thr, w, ev


def main():
    OUT.mkdir(exist_ok=True)
    parts = {k: [] for k in ("tweets", "edges", "threads", "windows", "events")}
    for ev in EVENTS:
        print(f"{ev} ...", flush=True)
        t, e, th, w, s = process_event(ev)
        for k, v in zip(parts, (t, e, th, w, pd.DataFrame([s]))):
            parts[k].append(v)
        print(f"  {s['raw_tweet_files']} files -> {s['unique_tweets']} unique tweets, "
              f"{s['reply_edges']} edges, {s['threads']} threads, totals_match={s['totals_match']}")
    for name, frames in parts.items():
        df = pd.concat(frames, ignore_index=True)
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(f"saved {name}: {df.shape[0]} rows x {df.shape[1]} cols")


if __name__ == "__main__":
    main()
