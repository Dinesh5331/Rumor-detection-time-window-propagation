"""Parse every tweet's created_at across an event, normalise to UTC, find event start/end times."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")

EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")
TWITTER_FMT = "%a %b %d %H:%M:%S %z %Y"


def parse_dt(raw: str) -> datetime | None:
    # Parse Twitter's created_at string into an aware datetime
    try:
        return datetime.strptime(raw.strip(), TWITTER_FMT)
    except (ValueError, AttributeError):
        return None


def to_utc(dt: datetime) -> datetime:
    # Convert any aware datetime to UTC
    return dt.astimezone(timezone.utc)


def collect_tweets(event_dir: Path) -> list[dict]:
    # Walk all JSON files in event dir; collect tweet records
    records = []
    for json_path in event_dir.rglob("*.json"):
        try:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(raw, dict) or "created_at" not in raw:
            continue
        tid  = str(raw.get("id_str") or raw.get("id", ""))
        text = raw.get("text", "")
        parts = json_path.parts
        label      = "rumours" if "rumours" in parts else "non-rumours"
        tweet_type = "source" if "source-tweet" in parts else "reaction"
        records.append({
            "tweet_id": tid, "created_at_raw": raw["created_at"],
            "label": label, "tweet_type": tweet_type, "text": text[:80],
        })
    return records


def analyse_event(event_dir: Path) -> dict:
    event   = event_dir.name
    records = collect_tweets(event_dir)
    if not records:
        return {"event": event, "error": "no tweets found"}

    parsed, tz_offsets, unparseable = [], Counter(), 0
    for r in records:
        dt = parse_dt(r["created_at_raw"])
        if dt is None:
            unparseable += 1; continue
        offset = dt.utcoffset()
        tz_offsets[str(offset) if offset is not None else "None"] += 1
        r["dt_utc"] = to_utc(dt)
        parsed.append(r)

    if not parsed:
        return {"event": event, "error": "no parseable timestamps"}

    parsed.sort(key=lambda r: r["dt_utc"])
    start, end = parsed[0], parsed[-1]
    duration   = end["dt_utc"] - start["dt_utc"]

    total_sec = int(duration.total_seconds())
    days, rem  = divmod(total_sec, 86400)
    hours, rem = divmod(rem, 3600)
    mins       = rem // 60

    return {
        "event":                   event,
        "total_tweets":            len(records),
        "parsed_tweets":           len(parsed),
        "unparseable":             unparseable,
        "multiple_timezones_found": len(tz_offsets) > 1,
        "all_converted_to":        "UTC",
        "event_start_utc":         start["dt_utc"].strftime("%Y-%m-%d %H:%M:%S UTC"),
        "event_end_utc":           end["dt_utc"].strftime("%Y-%m-%d %H:%M:%S UTC"),
        "duration":                f"{days}d {hours}h {mins}m",
        "first_tweet_id":          start["tweet_id"],
        "first_tweet_label":       start["label"],
        "first_tweet_type":        start["tweet_type"],
        "first_tweet_text":        start["text"],
        "last_tweet_id":           end["tweet_id"],
        "last_tweet_label":        end["label"],
        "last_tweet_type":         end["tweet_type"],
        "last_tweet_text":         end["text"],
    }


def print_result(r: dict) -> None:
    print(f"\n{'=' * 60}")
    print(f"Event : {r['event']}")
    if "error" in r:
        print(f"  ERROR: {r['error']}"); return
    print(f"Tweets: {r['parsed_tweets']} parsed  (unparseable={r['unparseable']})")
    if r["multiple_timezones_found"]:
        print("  [!] Multiple UTC offsets detected - all converted to UTC")
    print(f"Start : {r['event_start_utc']}  ({r['first_tweet_label']} / {r['first_tweet_type']})")
    print(f"        {r['first_tweet_text']}")
    print(f"End   : {r['event_end_utc']}  ({r['last_tweet_label']} / {r['last_tweet_type']})")
    print(f"        {r['last_tweet_text']}")
    print(f"Span  : {r['duration']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("pheme-rnr-dataset"))
    parser.add_argument("--events", nargs="+", default=list(EVENTS), choices=list(EVENTS))
    parser.add_argument("--output-csv", type=Path, default=Path("pheme-nx-graphs/event_timelines.csv"))
    args = parser.parse_args()

    results = []
    for event in args.events:
        event_dir = args.dataset_root / event
        if not event_dir.is_dir():
            print(f"SKIP: {event_dir} not found"); continue
        r = analyse_event(event_dir)
        print_result(r)
        results.append(r)

    if results:
        fields = ["event", "total_tweets", "parsed_tweets", "unparseable",
                  "multiple_timezones_found", "all_converted_to",
                  "event_start_utc", "event_end_utc", "duration",
                  "first_tweet_id", "first_tweet_label", "first_tweet_type", "first_tweet_text",
                  "last_tweet_id",  "last_tweet_label",  "last_tweet_type",  "last_tweet_text"]
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(results)
        print(f"\nTimeline CSV saved: {args.output_csv}")


if __name__ == "__main__":
    main()
