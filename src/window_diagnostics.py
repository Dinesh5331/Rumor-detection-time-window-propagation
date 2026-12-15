"""Which static window length fits each event? Structural diagnostics for candidate window sizes (hours),
computed from the dataframes only (no labels, no model). Windows start at the event's first tweet floored to the hour.

Per (event, hours):
    windows / nonempty            number of windows (non-empty)
    active_windows                windows with >= --active-min tweets (enough text to cluster)
    tweets_in_active              share of the event's tweets that sit in active windows
    median_tweets / p90 / max     tweets per non-empty window
    peak_share                    share of the event in its busiest window (burst resolution; lower = better resolved)
    edge_retention                share of reply edges whose parent and child are in the same window
    threads_in_one_window         share of threads entirely inside one window
    eligible                      busiest window <= --max-window-tweets (dense MCL stays tractable)
Output: pheme-results/window_diagnostics.{parquet,csv}
Usage (from D:\\Research): venv\\Scripts\\python.exe src/window_diagnostics.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")
HOURS = (2, 3, 4, 6, 8, 12, 24)


def window_numbers(created: pd.Series, origin: pd.Timestamp, hours: float) -> np.ndarray:
    return ((created - origin) // pd.Timedelta(hours=hours)).values.astype(int) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--active-min", type=int, default=100)
    ap.add_argument("--max-window-tweets", type=int, default=10000)
    a = ap.parse_args()
    DF = ROOT / "pheme-dataframes"
    tw = pd.read_parquet(DF / "tweets.parquet", columns=["event", "tweet_id", "thread_id", "in_reply_to",
                                                         "parent_in_dataset", "created_at_utc"])
    origin = pd.read_parquet(DF / "events.parquet").set_index("event")["window_origin_utc"]
    rows = []
    for ev in EVENTS:
        t = tw[tw["event"] == ev].reset_index(drop=True)
        par = t.set_index("tweet_id")
        for h in HOURS:
            w = window_numbers(t["created_at_utc"], origin[ev], h)
            wser = pd.Series(w, index=t["tweet_id"].values)
            cnt = np.bincount(w)[1:]
            ne = cnt[cnt > 0]
            has_par = t["parent_in_dataset"].values
            same = (wser.loc[t["in_reply_to"].values[has_par]].values == w[has_par]).mean()
            per_thread = pd.Series(w).groupby(t["thread_id"].values).nunique()
            rows.append({
                "event": ev, "hours": h, "windows": len(cnt), "nonempty": len(ne),
                "active_windows": int((ne >= a.active_min).sum()),
                "tweets_in_active": float(ne[ne >= a.active_min].sum() / len(t)),
                "median_tweets": float(np.median(ne)), "p90_tweets": float(np.percentile(ne, 90)),
                "max_tweets": int(ne.max()), "peak_share": float(ne.max() / len(t)),
                "edge_retention": float(same), "threads_in_one_window": float((per_thread == 1).mean()),
                "eligible": bool(ne.max() <= a.max_window_tweets)})
    df = pd.DataFrame(rows)
    df.to_parquet(ROOT / "pheme-results" / "window_diagnostics.parquet", index=False)
    df.to_csv(ROOT / "pheme-results" / "window_diagnostics.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    for ev in EVENTS:
        print(f"\n{ev}"); print(df[df.event == ev].drop(columns="event").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
