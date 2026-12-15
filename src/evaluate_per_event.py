"""Per-event evaluation of saved predictions, compared with the target table (pheme-results/target_stats.csv).

Reads pheme-results/preds/<tag>_seed<s>.parquet (test) and <tag>_seed<s>_val.parquet (validation), averages the
probabilities over seeds (ensemble) and reports, per event on the TEST threads:
    accuracy, AUC, and precision / recall / F1 of the rumour class ("true") and of the non-rumour class ("false"),
    macro-F1 -- once with ONE global decision threshold and once with a threshold per event.
Thresholds are chosen on the validation threads only (max macro-F1). Test labels are never used to choose.
A source is a pooled tag (e.g. v1_gfbert) or a per-event prefix ending in * (pe_* -> pe_<event> for each event).
Several sources are blended by averaging their probabilities per thread.
Output: pheme-results/per_event_<name>.csv  (+ printed comparison with the targets)

Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/evaluate_per_event.py --sources v1_gfbert --name v1
    venv\\Scripts\\python.exe src/evaluate_per_event.py --sources "pe_*" --name per_event_models
    venv\\Scripts\\python.exe src/evaluate_per_event.py --sources v1_gfbert "pe_*" ft_bert --name blend
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rumour_common import best_threshold, metrics

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "pheme-results" / "preds"
EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")


def load(tag: str, suffix: str):
    """Seed-averaged probabilities of one tag (suffix '' = test, '_val' = validation)."""
    files = sorted(PREDS.glob(f"{tag}_seed[0-9]{suffix}.parquet"))
    assert files, f"no predictions for {tag} ({suffix or 'test'})"
    frames = [pd.read_parquet(f) for f in files]
    base = frames[0][["event", "thread_id", "label", "y"]].reset_index(drop=True)
    for fr in frames:
        assert (fr["thread_id"].values == base["thread_id"].values).all(), "thread order differs between seeds"
    return base.assign(prob=np.column_stack([fr["prob"].values for fr in frames]).mean(1)), len(files)


def source_frames(src: str):
    if src.endswith("*"):
        vs, ts, ns = [], [], []
        for ev in EVENTS:
            v, k = load(src[:-1] + ev, "_val")
            t, _ = load(src[:-1] + ev, "")
            vs.append(v), ts.append(t), ns.append(k)
        return pd.concat(vs, ignore_index=True), pd.concat(ts, ignore_index=True), min(ns)
    v, k = load(src, "_val")
    t, _ = load(src, "")
    return v, t, k


def blend(sources):
    frames = [source_frames(s) for s in sources]
    out = []
    for i in (0, 1):
        base = frames[0][i].set_index(["event", "thread_id"])
        pr = np.column_stack([f[i].set_index(["event", "thread_id"]).loc[base.index, "prob"].values for f in frames])
        out.append(base.assign(prob=pr.mean(1)).reset_index())
    return out[0], out[1], min(f[2] for f in frames)


def evaluate(sources, name, verbose=True):
    val, test, n = blend(sources)
    g_thr = best_threshold(val["y"].values, val["prob"].values)
    rows = []
    for ev in EVENTS + ("ALL",):
        v = val if ev == "ALL" else val[val["event"] == ev]
        t = test if ev == "ALL" else test[test["event"] == ev]
        e_thr = best_threshold(v["y"].values, v["prob"].values)
        for mode, thr in (("global_thr", g_thr), ("event_thr", e_thr if ev != "ALL" else g_thr)):
            m = metrics(t["y"].values, t["prob"].values, thr)
            rows.append({"event": ev, "mode": mode, "n_test": m["n"], "threshold": thr,
                         "accuracy": m["accuracy"], "auc": m["auc"],
                         "precision_rumour": m["precision_true"], "recall_rumour": m["recall_true"], "f1_rumour": m["f1_true"],
                         "precision_nonrumour": m["precision_false"], "recall_nonrumour": m["recall_false"],
                         "f1_nonrumour": m["f1_false"], "macro_f1": m["macro_f1"], "seeds_averaged": n})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "pheme-results" / f"per_event_{name}.csv", index=False, encoding="utf-8-sig")
    if verbose:
        tgt = pd.read_csv(ROOT / "pheme-results" / "target_stats.csv").set_index("event")
        pd.set_option("display.width", 250)
        print(f"\n== {name}: sources={sources}, seeds averaged={n}")
        for mode in ("global_thr", "event_thr"):
            d = df[df["mode"] == mode].set_index("event")
            show = d[["n_test", "accuracy", "auc", "precision_rumour", "recall_rumour", "f1_rumour",
                      "precision_nonrumour", "recall_nonrumour", "f1_nonrumour", "macro_f1"]].round(3)
            show["target_acc"] = tgt["accuracy"]
            show["target_auc"] = tgt["auc"]
            show["acc_gap"] = (show["accuracy"] - show["target_acc"]).round(3)
            show["auc_gap"] = (show["auc"] - show["target_auc"]).round(3)
            print(f"-- {mode}")
            print(show.to_string())
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", required=True,
                    help="pooled tags and/or per-event prefixes ending in * (e.g. pe_*); several are blended")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    evaluate(a.sources, a.name)


if __name__ == "__main__":
    main()
