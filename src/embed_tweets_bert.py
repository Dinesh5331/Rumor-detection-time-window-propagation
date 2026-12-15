"""Embed every unique tweet in pheme-dataframes/tweets.parquet with pretrained bert-base-uncased.

Each tweet is embedded ONCE (the same embedding is reused for all windows / intervals).
Raw tweet text is fed to the model as-is (max 128 tokens). Two pooled vectors per tweet:
    mean : attention-masked mean of the last hidden layer (used for the semantic graphs)
    cls  : the [CLS] vector of the last hidden layer
Saved as float16 .npy, rows aligned with tweets.parquet (row i = tweets.parquet row i):

    pheme-embeddings/bert_base_uncased_mean.npy   (N, 768)
    pheme-embeddings/bert_base_uncased_cls.npy    (N, 768)
    pheme-embeddings/tweet_index.parquet          row, event, tweet_id  (alignment check)

Resumable: finished chunks are kept in pheme-embeddings/chunks/ and skipped on rerun.
Usage (from D:\\Research):  venv\\Scripts\\python.exe src/embed_tweets_bert.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "pheme-embeddings"
CHUNKS = OUT / "chunks"
MODEL = "bert-base-uncased"
MAX_LEN, BATCH, CHUNK = 128, 64, 8192


def main():
    OUT.mkdir(exist_ok=True)
    CHUNKS.mkdir(exist_ok=True)
    torch.set_num_threads(8)
    tw = pd.read_parquet(ROOT / "pheme-dataframes" / "tweets.parquet", columns=["event", "tweet_id", "text"])
    n = len(tw)
    print(f"{n} tweets; unique ids: {tw['tweet_id'].nunique()}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()

    texts = tw["text"].fillna("").tolist()
    lens = np.array([len(t) for t in texts])
    order = np.argsort(lens, kind="stable")            # similar lengths together -> less padding
    n_chunks = (n + CHUNK - 1) // CHUNK
    t0 = time.time()
    for c in range(n_chunks):
        f = CHUNKS / f"chunk_{c:03d}.npz"
        if f.exists():
            continue
        idx = order[c * CHUNK:(c + 1) * CHUNK]
        mean_out, cls_out = [], []
        for b in range(0, len(idx), BATCH):
            bi = idx[b:b + BATCH]
            enc = tok([texts[i] for i in bi], padding=True, truncation=True,
                      max_length=MAX_LEN, return_tensors="pt")
            with torch.no_grad():
                h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            mean_out.append(((h * m).sum(1) / m.sum(1)).numpy())
            cls_out.append(h[:, 0].numpy())
        np.savez(f, idx=idx, mean=np.concatenate(mean_out).astype(np.float16),
                 cls=np.concatenate(cls_out).astype(np.float16))
        done = min((c + 1) * CHUNK, n)
        print(f"chunk {c + 1}/{n_chunks}  {done}/{n} tweets  {time.time() - t0:.0f}s", flush=True)

    mean = np.zeros((n, 768), dtype=np.float16)
    cls = np.zeros((n, 768), dtype=np.float16)
    for c in range(n_chunks):
        z = np.load(CHUNKS / f"chunk_{c:03d}.npz")
        mean[z["idx"]] = z["mean"]
        cls[z["idx"]] = z["cls"]
    np.save(OUT / "bert_base_uncased_mean.npy", mean)
    np.save(OUT / "bert_base_uncased_cls.npy", cls)
    tw[["event", "tweet_id"]].rename_axis("row").reset_index().to_parquet(OUT / "tweet_index.parquet", index=False)
    print(f"saved embeddings {mean.shape} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
