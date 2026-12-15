"""Fine-tune bert-base-uncased (from the local cache) to classify a THREAD as rumour / non-rumour from its text.

Input text of a thread: "<source tweet> [SEP] <reply 1> | <reply 2> | ..."  (first --replies replies in time order;
URLs -> "http", @mentions -> "@user"), truncated to --max-len tokens. Replies carry stance cues (denials, questions).
Trained on the TRAIN threads only (same 70/15/15 split as the GNN); the best epoch is chosen on validation
macro-F1; labels are used only as the training target. Writes probabilities for validation and test threads to
pheme-results/preds/<tag>_seed<s>[_val].parquet, so evaluate_per_event.py can average / ensemble them with the GNN.
It is an independent text model (no graph), so ensembling it with the GNN needs no cross-fitting.

Usage (from D:\\Research):
    venv\\Scripts\\python.exe src/finetune_bert_text.py --tag ft_bert --seeds 0 --epochs 3 --threads 8
"""

from __future__ import annotations

import argparse
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from rumour_common import ROOT, best_threshold, get_splits, metrics

sys.stdout.reconfigure(encoding="utf-8")
URL, MENTION = re.compile(r"https?://\S+|www\.\S+"), re.compile(r"@\w+")


def clean(t: str) -> str:
    return MENTION.sub("@user", URL.sub("http", t or "")).strip()


def thread_texts(splits: pd.DataFrame, n_replies: int) -> list[str]:
    tw = pd.read_parquet(ROOT / "pheme-dataframes" / "tweets.parquet",
                         columns=["event", "thread_id", "tweet_type", "text"])
    g = pd.Series(np.arange(len(tw))).groupby([tw["event"].values, tw["thread_id"].values]).indices
    is_src = tw["tweet_type"].values == "source"
    texts = tw["text"].values
    out = []
    for ev, th in zip(splits["event"], splits["thread_id"]):
        rows = g[(ev, th)]                                    # rows are in time order
        src = rows[is_src[rows]]
        s = clean(texts[src[0]]) if len(src) else ""
        rep = [clean(texts[r]) for r in rows[~is_src[rows]][:n_replies]]
        out.append(s + (" [SEP] " + " | ".join(rep) if rep else ""))
    return out


def predict(model, tok, texts, max_len, bs=64):
    model.eval()
    order = np.argsort([len(t) for t in texts])
    probs = np.zeros(len(texts), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            ix = order[i:i + bs]
            enc = tok([texts[j] for j in ix], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            probs[ix] = torch.sigmoid(model(**enc).logits.squeeze(-1)).numpy()
    return probs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="ft_bert")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--replies", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    sp = get_splits()
    texts = thread_texts(sp, a.replies)
    y = sp["y"].values
    idx = {s: np.where(sp["split"].values == s)[0] for s in ("train", "val", "test")}
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    (ROOT / "pheme-results" / "preds").mkdir(parents=True, exist_ok=True)
    (ROOT / "pheme-results" / "runs").mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in a.seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=1)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        steps = a.epochs * int(np.ceil(len(idx["train"]) / a.batch))
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        pos = y[idx["train"]].sum()
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((len(idx["train"]) - pos) / pos)))
        best, t0 = (-1, None, None, 0), time.time()
        for ep in range(1, a.epochs + 1):
            model.train()
            perm = rng.permutation(idx["train"])
            tot = 0.0
            for b in range(0, len(perm), a.batch):
                ix = perm[b:b + a.batch]
                enc = tok([texts[j] for j in ix], padding=True, truncation=True, max_length=a.max_len, return_tensors="pt")
                loss = loss_fn(model(**enc).logits.squeeze(-1), torch.tensor(y[ix], dtype=torch.float32))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += float(loss) * len(ix)
                if (b // a.batch) % 50 == 0:
                    print(f"    seed {seed} ep {ep} step {b // a.batch}/{len(perm) // a.batch}  loss {float(loss):.4f}  "
                          f"({time.time() - t0:.0f}s)", flush=True)
            pv = predict(model, tok, [texts[j] for j in idx["val"]], a.max_len)
            thr = best_threshold(y[idx["val"]], pv)
            mf = metrics(y[idx["val"]], pv, thr)["macro_f1"]
            print(f"[{a.tag}] seed {seed} epoch {ep}: train loss {tot / len(perm):.4f}  val macro-F1 {mf:.4f} (thr {thr:.2f})  "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if mf > best[0]:
                pt = predict(model, tok, [texts[j] for j in idx["test"]], a.max_len)
                best = (mf, pv, pt, ep)
        mf, pv, pt, ep = best
        thr = best_threshold(y[idx["val"]], pv)
        row = {"tag": a.tag, "model": "bert-finetune", "seed": seed, "best_epoch": ep, "use_cluster": False,
               "use_window": False}
        for nm, yy, pp, t in (("val", y[idx["val"]], pv, thr), ("test", y[idx["test"]], pt, thr),
                              ("test@0.5", y[idx["test"]], pt, 0.5)):
            for k, v in metrics(yy, pp, t).items():
                row[f"{nm}_{k}"] = v
        rows.append(row)
        cols = ["event", "thread_id", "label", "y"]
        sp.iloc[idx["test"]][cols].assign(prob=pt).to_parquet(ROOT / "pheme-results" / "preds" / f"{a.tag}_seed{seed}.parquet", index=False)
        sp.iloc[idx["val"]][cols].assign(prob=pv).to_parquet(ROOT / "pheme-results" / "preds" / f"{a.tag}_seed{seed}_val.parquet", index=False)
        print(f"[{a.tag}] seed {seed}: best epoch {ep} val macro-F1 {mf:.4f} test acc {row['test_accuracy']:.4f} "
              f"F1(true) {row['test_f1_true']:.4f} F1(false) {row['test_f1_false']:.4f} macro-F1 {row['test_macro_f1']:.4f}", flush=True)
    pd.DataFrame(rows).to_parquet(ROOT / "pheme-results" / "runs" / f"{a.tag}.parquet", index=False)


if __name__ == "__main__":
    main()
