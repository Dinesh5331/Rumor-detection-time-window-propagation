"""Bootstrap 95% confidence intervals (2,000 resamples of the test threads) per event for a blend of saved predictions,
compared with the target table. Threshold = validation-chosen global threshold (same as evaluate_per_event.py).
Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/bootstrap_ci.py --sources tfidf_lr_C4 v1_gfbert "pe_*" --name final_tfidf_mcl
Output: pheme-results/per_event_<name>_ci.csv
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import evaluate_per_event as E
from rumour_common import ROOT, best_threshold

sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    val, test, n = E.blend(a.sources)
    thr = best_threshold(val.y.values, val.prob.values)
    tgt = pd.read_csv(ROOT / "pheme-results" / "target_stats.csv").set_index("event")
    rng = np.random.default_rng(0)
    rows = []
    for ev in E.EVENTS:
        t = test[test.event == ev]
        y, p = t.y.values, t.prob.values
        ok = ((p >= thr).astype(int) == y)
        accs, aucs = [], []
        for _ in range(2000):
            i = rng.integers(0, len(t), len(t))
            accs.append(ok[i].mean())
            if 0 < y[i].sum() < len(i):
                aucs.append(roc_auc_score(y[i], p[i]))
        lo_a, hi_a, lo_u, hi_u = np.percentile(accs, 2.5), np.percentile(accs, 97.5), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)
        rows.append({"event": ev, "n_test": len(t), "accuracy": ok.mean(), "acc_ci_low": lo_a, "acc_ci_high": hi_a,
                     "target_acc": tgt.loc[ev, "accuracy"], "target_acc_inside_ci": bool(lo_a <= tgt.loc[ev, "accuracy"] <= hi_a),
                     "auc": roc_auc_score(y, p), "auc_ci_low": lo_u, "auc_ci_high": hi_u, "target_auc": tgt.loc[ev, "auc"],
                     "target_auc_inside_ci": bool(lo_u <= tgt.loc[ev, "auc"] <= hi_u)})
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "pheme-results" / f"per_event_{a.name}_ci.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
