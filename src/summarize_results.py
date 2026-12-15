"""Collect pheme-results/runs/*.parquet into one table: mean +- std over seeds per experiment.
Experiments are ranked by VALIDATION macro-F1 (never by test). Writes pheme-results/results_summary.{parquet,csv}.
Usage (from D:\\Research): venv\\Scripts\\python.exe src/summarize_results.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "pheme-results" / "runs"
COLS = ["accuracy", "precision_true", "recall_true", "f1_true", "precision_false", "recall_false", "f1_false",
        "macro_f1", "auc"]


def main():
    df = pd.concat([pd.read_parquet(f) for f in sorted(RUNS.glob("*.parquet"))], ignore_index=True)
    rows = []
    for tag, g in df.groupby("tag"):
        r = {"tag": tag, "model": g["model"].iloc[0], "clusters_dir": g.get("clusters_dir", pd.Series(["-"])).iloc[0],
             "use_cluster": g["use_cluster"].iloc[0], "use_window": g["use_window"].iloc[0],
             "cluster_edges": bool(g["cluster_edges"].iloc[0]) if "cluster_edges" in g else False,
             "seeds": len(g), "val_macro_f1": g["val_macro_f1"].mean(), "val_macro_f1_std": g["val_macro_f1"].std(ddof=0)}
        for c in COLS:
            r[f"test_{c}"] = g[f"test_{c}"].mean()
            r[f"test_{c}_std"] = g[f"test_{c}"].std(ddof=0)
        rows.append(r)
    out = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    out.to_parquet(ROOT / "pheme-results" / "results_summary.parquet", index=False)
    out.to_csv(ROOT / "pheme-results" / "results_summary.csv", index=False, encoding="utf-8-sig")
    show = out[["tag", "seeds", "val_macro_f1", "test_accuracy", "test_precision_true", "test_recall_true",
                "test_f1_true", "test_f1_false", "test_macro_f1", "test_auc"]].copy()
    pd.set_option("display.width", 220)
    print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
