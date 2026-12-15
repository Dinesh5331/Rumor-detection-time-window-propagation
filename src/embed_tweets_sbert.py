"""Embed every unique tweet in pheme-dataframes/tweets.parquet with sentence-BERT
(sentence-transformers/all-MiniLM-L6-v2, from the local HF cache).

Same pipeline as the model card: BERT-style encoder -> attention-masked mean pooling -> L2 normalise
(so a dot product of two vectors is their cosine similarity). Raw tweet text, max 128 tokens.
Each tweet is embedded ONCE and reused for every window / interval.

Output (rows aligned with tweets.parquet row order):
    pheme-embeddings/minilm_l6_v2.npy        (N, 384) float16, L2-normalised
    pheme-embeddings/tweet_index.parquet     row, event, tweet_id (alignment check; written if missing)
Resumable via pheme-embeddings/chunks_minilm/.
Usage (from D:\\Research):  venv\\Scripts\\python.exe src/embed_tweets_sbert.py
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
CHUNKS = OUT / "chunks_minilm"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN, BATCH, CHUNK = 128, 128, 16384


def main():
    OUT.mkdir(exist_ok=True)
    CHUNKS.mkdir(exist_ok=True)
    torch.set_num_threads(8)
    tw = pd.read_parquet(ROOT / "pheme-dataframes" / "tweets.parquet", columns=["event", "tweet_id", "text"])
    n = len(tw)
    print(f"{n} tweets", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()

    texts = tw["text"].fillna("").tolist()
    order = np.argsort(np.array([len(t) for t in texts]), kind="stable")
    n_chunks = (n + CHUNK - 1) // CHUNK
    t0 = time.time()
    for c in range(n_chunks):
        f = CHUNKS / f"chunk_{c:03d}.npz"
        if f.exists():
            continue
        idx = order[c * CHUNK:(c + 1) * CHUNK]
        out = []
        for b in range(0, len(idx), BATCH):
            bi = idx[b:b + BATCH]
            enc = tok([texts[i] for i in bi], padding=True, truncation=True,
                      max_length=MAX_LEN, return_tensors="pt")
            with torch.no_grad():
                h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(e, dim=1).numpy())
        np.savez(f, idx=idx, emb=np.concatenate(out).astype(np.float16))
        print(f"chunk {c + 1}/{n_chunks}  {min((c + 1) * CHUNK, n)}/{n} tweets  {time.time() - t0:.0f}s",
              flush=True)

    emb = np.zeros((n, 384), dtype=np.float16)
    for c in range(n_chunks):
        z = np.load(CHUNKS / f"chunk_{c:03d}.npz")
        emb[z["idx"]] = z["emb"]
    np.save(OUT / "minilm_l6_v2.npy", emb)
    if not (OUT / "tweet_index.parquet").exists():
        tw[["event", "tweet_id"]].rename_axis("row").reset_index().to_parquet(
            OUT / "tweet_index.parquet", index=False)
    print(f"saved {emb.shape} -> {OUT / 'minilm_l6_v2.npy'}", flush=True)


if __name__ == "__main__":
    main()
