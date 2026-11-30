"""Generate tweet-volume histograms per event and export bin-count CSV for 24h/12h/6h/3h intervals."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.stdout.reconfigure(encoding="utf-8")

EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")
TWITTER_FMT = "%a %b %d %H:%M:%S %z %Y"
LABEL_COL = {"rumours": "#FF8A80", "non-rumours": "#82B1FF", "all": "#B0BEC5"}
FIXED_INTERVALS = [24, 12, 6, 3]  # hours


def parse_dt(raw: str) -> datetime | None:
    # Parse Twitter created_at to UTC
    try:
        return datetime.strptime(raw.strip(), TWITTER_FMT).astimezone(timezone.utc)
    except (ValueError, AttributeError):
        return None


def duration_to_hours(s: str) -> float:
    # Convert "15d 8h 17m" to total hours
    days = hours = mins = 0
    for part in s.split():
        if part.endswith("d"):   days  = int(part[:-1])
        elif part.endswith("h"): hours = int(part[:-1])
        elif part.endswith("m"): mins  = int(part[:-1])
    return days * 24 + hours + mins / 60


def optimal_bin_hours(total_hours: float) -> int:
    # Choose bin width for ~30-50 readable bars
    if total_hours <= 120:   return 2
    elif total_hours <= 360: return 6
    elif total_hours <= 720: return 12
    else:                    return 24


def collect_timestamps(event_dir: Path) -> list[tuple[datetime, str]]:
    # Walk JSON files; return (utc_datetime, label) pairs
    rows = []
    for label in ("rumours", "non-rumours"):
        label_dir = event_dir / label
        if not label_dir.is_dir():
            continue
        for json_path in label_dir.rglob("*.json"):
            try:
                raw = json.loads(json_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if not isinstance(raw, dict) or "created_at" not in raw:
                continue
            dt = parse_dt(raw["created_at"])
            if dt:
                rows.append((dt, label))
    return rows


def load_timelines(csv_path: Path) -> dict[str, dict]:
    # Load event_timelines.csv keyed by event name
    result = {}
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            result[row["event"]] = row
    return result


def make_bins(start: datetime, end: datetime, bin_hours: int) -> list[datetime]:
    # Build bin edges from start to end+1 bin
    bins = []
    cur = start.replace(minute=0, second=0, microsecond=0)
    step = timedelta(hours=bin_hours)
    while cur <= end + step:
        bins.append(cur)
        cur += step
    return bins


def histogram_data(timestamps: list[datetime], bins: list[datetime]) -> list[int]:
    # Count tweets per bin
    counts = [0] * (len(bins) - 1)
    for dt in timestamps:
        for i in range(len(bins) - 1):
            if bins[i] <= dt < bins[i + 1]:
                counts[i] += 1
                break
    return counts


def build_bin_rows(event: str, interval_h: int,
                   all_dts, rum_dts, nonr_dts,
                   start: datetime, end: datetime) -> list[dict]:
    # Build one row per bin for a given interval
    bins = make_bins(start, end, interval_h)
    all_c  = histogram_data(all_dts, bins)
    rum_c  = histogram_data(rum_dts, bins)
    nonr_c = histogram_data(nonr_dts, bins)
    rows = []
    for i in range(len(bins) - 1):
        rows.append({
            "event":          event,
            "interval_hours": interval_h,
            "bin_index":      i + 1,
            "bin_start_utc":  bins[i].strftime("%Y-%m-%d %H:%M:%S"),
            "bin_end_utc":    bins[i + 1].strftime("%Y-%m-%d %H:%M:%S"),
            "all_tweets":     all_c[i],
            "rumours":        rum_c[i],
            "non_rumours":    nonr_c[i],
        })
    return rows


def save_bin_counts_csv(all_rows: list[dict], out_path: Path) -> None:
    # Write all bin-count rows to CSV
    fields = ["event", "interval_hours", "bin_index",
              "bin_start_utc", "bin_end_utc", "all_tweets", "rumours", "non_rumours"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)


def plot_histogram(bins, counts, title, colour, bin_hours, out_path):
    fig, ax = plt.subplots(figsize=(14, 5))
    left  = bins[:-1]
    width = timedelta(hours=bin_hours * 0.85)
    ax.bar(left, counts, width=width, color=colour, edgecolor="#333333", linewidth=0.4, align="edge")

    if bin_hours <= 6:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=max(bin_hours * 4, 6)))
    elif bin_hours <= 12:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    else:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(bin_hours // 24, 1)))

    plt.xticks(rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Tweet count", fontsize=9)
    ax.set_xlabel("Time (UTC)", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.4, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if counts:
        peak_idx = counts.index(max(counts))
        ax.annotate(
            f"peak: {max(counts)}",
            xy=(mdates.date2num(bins[peak_idx]), max(counts)),
            xytext=(10, 6), textcoords="offset points",
            fontsize=7, color="#B71C1C",
            arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=0.8),
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=130, bbox_inches="tight")
    plt.close(fig)


def process_event(event: str, dataset_root: Path, timelines: dict,
                  output_root: Path) -> list[dict]:
    event_dir = dataset_root / event
    tl = timelines.get(event, {})
    duration_h = duration_to_hours(tl.get("duration", "30d"))
    bin_h = optimal_bin_hours(duration_h)

    print(f"\n{event}: duration={tl.get('duration','?')}  bin={bin_h}h")

    rows = collect_timestamps(event_dir)
    if not rows:
        print("  no data found"); return []

    all_dts  = [dt for dt, _ in rows]
    rum_dts  = [dt for dt, lbl in rows if lbl == "rumours"]
    nonr_dts = [dt for dt, lbl in rows if lbl == "non-rumours"]

    start = min(all_dts)
    end   = max(all_dts)
    bins  = make_bins(start, end, bin_h)
    out_dir = output_root / event / "histograms"

    # --- Histogram PNGs ---
    counts_all = histogram_data(all_dts, bins)
    plot_histogram(bins, counts_all,
                   title=f"{event} — All tweets  (n={len(all_dts)}, bin={bin_h}h)",
                   colour=LABEL_COL["all"], bin_hours=bin_h,
                   out_path=out_dir / f"{event}_all_tweets.png")
    print(f"  all tweets    : {len(all_dts):6d}  peak={max(counts_all)} in {bin_h}h bin")

    counts_rum = histogram_data(rum_dts, bins)
    plot_histogram(bins, counts_rum,
                   title=f"{event} — Rumours only  (n={len(rum_dts)}, bin={bin_h}h)",
                   colour=LABEL_COL["rumours"], bin_hours=bin_h,
                   out_path=out_dir / f"{event}_rumours.png")
    print(f"  rumours       : {len(rum_dts):6d}  peak={max(counts_rum)}")

    counts_nonr = histogram_data(nonr_dts, bins)
    plot_histogram(bins, counts_nonr,
                   title=f"{event} — Non-rumours only  (n={len(nonr_dts)}, bin={bin_h}h)",
                   colour=LABEL_COL["non-rumours"], bin_hours=bin_h,
                   out_path=out_dir / f"{event}_non_rumours.png")
    print(f"  non-rumours   : {len(nonr_dts):6d}  peak={max(counts_nonr)}")
    print(f"  saved -> {out_dir}")

    # --- Bin-count rows for all fixed intervals ---
    bin_rows = []
    for iv in FIXED_INTERVALS:
        bin_rows.extend(build_bin_rows(event, iv, all_dts, rum_dts, nonr_dts, start, end))
        n_bins = len(make_bins(start, end, iv)) - 1
        print(f"  {iv:2d}h interval  : {n_bins} bins")

    return bin_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",  type=Path, default=Path("pheme-rnr-dataset"))
    parser.add_argument("--timelines-csv", type=Path, default=Path("pheme-nx-graphs/event_timelines.csv"))
    parser.add_argument("--output-root",   type=Path, default=Path("pheme-nx-graphs"))
    parser.add_argument("--events", nargs="+", default=list(EVENTS), choices=list(EVENTS))
    args = parser.parse_args()

    timelines = load_timelines(args.timelines_csv)
    all_bin_rows = []
    for event in args.events:
        if not (args.dataset_root / event).is_dir():
            print(f"SKIP {event}: not found"); continue
        all_bin_rows.extend(process_event(event, args.dataset_root, timelines, args.output_root))

    # Save combined bin-count CSV
    out_csv = args.output_root / "event_bin_counts.csv"
    save_bin_counts_csv(all_bin_rows, out_csv)
    print(f"\nBin-count CSV saved: {out_csv}  ({len(all_bin_rows)} rows)")
    print("Done.")


if __name__ == "__main__":
    main()
