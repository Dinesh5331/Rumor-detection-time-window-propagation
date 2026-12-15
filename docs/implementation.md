# Implementation guide

How the pipeline in `explanation.md` is implemented: folders, scripts, data formats, parameters, run order and gotchas.
Everything runs from `D:\Research` with the project virtualenv: `venv\Scripts\python.exe <script>.py [args]`
(Python 3.11, pandas, pyarrow, torch 2.14 (CPU only), torch_geometric, transformers, scikit-learn, networkx).
Set `PYTHONIOENCODING=utf-8` when printing tweet text on the Windows console. There is no git repo and no backup, so
the scripts write to their own output folders; old outputs were moved (not deleted) to `_archive_old_graphs/`.

## 1. Folder map

| Folder | Content | Produced by |
|---|---|---|
| `pheme-rnr-dataset/` | raw PHEME JSON (read-only input) | – |
| `pheme-dataframes/` | `tweets`, `edges`, `threads`, `windows`, `events` (`.parquet` + `.csv`) | `src/build_dataframes.py` |
| `pheme-time-windows/` | 24/12/6/3 h windows: JSON + GraphML (byte-identical to the original) + per-window parquet/csv | `src/build_time_windows_from_dataframes.py` |
| `pheme-embeddings/` | `minilm_l6_v2.npy` (102,440×384), `bert_base_uncased_{mean,cls}.npy` (×768), `tweet_index.parquet` | `src/embed_tweets_sbert.py`, `src/embed_tweets_bert.py` |
| `pheme-semantic-graphs/` | cosine > 0.4 semantic edges for the 24/12/6/3 h windows (MiniLM) | `src/build_semantic_graphs.py` |
| `pheme-clusters/` | hybrid graph + MCL output per setting (`static_cache/`, `final_r4/`, `tune_final_*`, …) | `src/build_hybrid_mcl.py` and drivers |
| `pheme-final-windows/` | **final per-event windows**: tweets, propagation edges, hybrid semantic edges, clusters | `src/build_final_windows.py` |
| `pheme-results/` | all metrics, predictions (`preds/`), run tables (`runs/`), stats, selection tables | trainers / evaluators |
| `_archive_old_graphs/` | earlier GraphML / JSON outputs, kept for reference | moved on request |

## 2. Data tables (`pheme-dataframes/`)

* `tweets` (102,440 rows): `event, tweet_id, thread_id, label, tweet_type, text, in_reply_to, user_id, user_screen_name, retweet_count,
  favorite_count, created_at_utc, parent_in_dataset, parent_missing, depth, hours_since_event_start, win_24/12/6/3`.
  Rows are sorted by time within each event; `pheme-embeddings/*.npy` rows are aligned with this order (checked via `tweet_index.parquet`).
* `edges` (94,933): parent → child with times, `reply_delay_sec`, `win_<h>`, `parent_win_<h>`, `same_win_<h>`.
* `threads` (5,802): one row per source tweet (cascade statistics).
* `windows` (1,015): the original 24/12/6/3 h windows. `events` (5): counts incl. the duplicate check.
* Rules: dedupe by tweet id (keep the source copy), ignore self-replies, windows start at the event's first tweet floored to the hour.
  `src/build_dataframes.py` reads 103k small JSON files: ~28 min.

## 3. Pipeline scripts, in run order

| # | Script | What it does | Output | Time |
|---|---|---|---|---|
| 1 | `src/build_dataframes.py` | raw JSON → tables | `pheme-dataframes/` | ~28 min |
| 2 | `src/build_time_windows_from_dataframes.py` | 24/12/6/3 h window folders | `pheme-time-windows/` | minutes |
| 3 | `src/embed_tweets_sbert.py` | MiniLM-L6-v2 mean-pooled, L2-normalised, float16; raw tweet text, max 128 tokens | `minilm_l6_v2.npy` | ~10 min |
| 3b | `src/embed_tweets_bert.py` | `bert-base-uncased` mean + [CLS] (used as extra GAT features) | `bert_base_uncased_*.npy` | ~56 min |
| 4 | `src/window_diagnostics.py` | per event & window length (2,3,4,6,8,12,24 h): windows, tweets per window, burst share, reply-edge retention, eligibility (≤ 11,000 tweets) | `window_diagnostics.csv` | seconds |
| 5 | `src/select_windows.py --run` / `--summarize` | cluster every eligible (event, length), train a pooled GAT per length (5 seeds), pick the length per event on validation | `window_selection_r3.csv`, `pheme-clusters/static_cache/` | ~1 h |
| 6 | `src/build_final_windows.py --windows charliehebdo=3 ferguson=4 germanwings-crash=12 ottawashooting=8 sydneysiege=3 --inflation 4 --name final_r4` | hybrid graph + MCL per window with edges saved, per-window folders | `pheme-final-windows/`, `pheme-clusters/final_r4/` | ~15 min |
| 7 | `src/tune_final_clustering.py --run` / `--summarize` | sweep inflation {2,4,6} and threshold {0.3,0.5,0.6} on the final windows | `tuning_final_clustering.csv` | ~1 h |
| 8 | `src/train_rumour_gnn.py` | thread-graph GAT/GCN classifier (see §5) | `runs/`, `preds/` | 3–15 min |
| 9 | `src/tfidf_text_model.py` | TF-IDF + logistic regression | `preds/tfidf_lr_*` | seconds |
| 10 | `src/finetune_bert_text.py --tag ft_bert --seeds 0 --epochs 3 --threads 10` | fine-tune BERT (source + first 3 replies) | `preds/ft_bert_*` | ~1 h (CPU) |
| 11 | `src/evaluate_per_event.py --sources ft_bert tfidf_lr_C4 v1_gfbert "pe_*" --name final` | blend, per-event metrics vs targets | `per_event_final.csv` | seconds |
| 12 | `src/event_stats.py` | per-event dataset/graph statistics | `event_stats_final.csv` | seconds |

Supporting modules: `src/rumour_common.py` (split, threshold, metrics), `src/summarize_results.py`, `src/baseline_rumour_lr.py`, `src/tune_clustering.py` (cluster statistics helper
and an earlier dynamic-window sweep).

## 4. Hybrid semantic graph and MCL (`src/build_hybrid_mcl.py`)

> **Side branch — sparse MCL (`src/build_hybrid_mcl_sparse.py`, Nov 30).** A copy of this script with the same CLI that does not
> skip big windows. It writes only to `pheme-clusters-sparse/` and leaves `src/build_hybrid_mcl.py` and `pheme-clusters/` untouched.
> `--mcl auto` (the default) uses the original dense code up to `--dense-max` (11,000) tweets, so those clusters are identical.
> Above that it uses blockwise similarity (row blocks of 1,024, scipy-sparse term matrix) and sparse MCL (scipy CSC; expansion computed
> one column block at a time; same self loops, inflation, prune 1e-4 and tol 1e-5). `--mcl dense|sparse` forces one implementation, and
> `--max-window-nodes` is off by default. Check against dense on 9 windows of 137–6,997 tweets: identical edges, identical
> clusters (ARI 1.0), and the same mean Jaccard. On the biggest window (sydneysiege 24 h, 23,072 tweets, 15.7M edges) it took 655 s and about 2.3 GB RAM.

```
venv\Scripts\python.exe src/build_hybrid_mcl.py --scheme static --hours 8 --events ottawashooting --inflation 4 \
        --threshold 0.4 --out-name final_r4_parts/ottawashooting_h8 [--no-edges] [--threads 8]
```

* **Windows** (`--scheme static --hours H`): window k = `floor((created_at − origin)/H) + 1`, with `origin` = the event's first tweet floored to the hour (same grid as the
  propagation windows). Id `S<H>_<k>`. Refuses windows above `--max-window-nodes` (11,000). Other schemes: `fixed3`, and an adaptive `dynamic` scheme (merge 3 h bins until ≥ 200 tweets
  or 24 h) that was used only in the exploratory phase.
* **Similarity per window** (dense matrices): cosine = `E Eᵀ` of the MiniLM vectors; Jaccard from a binary term matrix
  (terms occurring in ≥ 2 tweets of the window for the intersection, true set sizes for the union); `sim = 0.15·Jaccard + 0.85·cosine`.
  Tokens: lower-case, URLs and `@mentions` removed, `[a-z0-9]+`, length > 1, scikit-learn English stop words + `rt`, `amp`.
* **Edges**: pairs `i < j` with `sim > threshold` (0.4). Saved (unless `--no-edges`) as `hybrid_edges/<event>/<window>.parquet`
  with `src, tgt` (1-based index within the window = row order of `tweets.parquet` in the window folder), `sim, cosine, jaccard`.
* **MCL** (own dense torch implementation): `M = A + I`, column-normalise; repeat `M ← normalise(prune((M·M)^inflation))`
  (expansion 2, prune < 1e-4, convergence 1e-5, ≤ 100 iterations); each node is assigned to the strongest attractor (hard clusters).
  Inflation 4 is used in the final run (finer clusters; 79 % of clusters are singletons but 72 % of tweets sit in multi-tweet clusters, mean cosine to centroid 0.75).
* **Outputs per run**: `node_clusters.parquet` (`event, tweet_id, window_id, cluster_id, cluster_size`), `windows.parquet/.csv` (nodes, edges, density, clusters,
  singletons, largest cluster, MCL iterations/seconds), `params.json`.
* Cost: a 7,000-tweet window takes ~1–2 min; the whole final set about 10 min.

### Final windows folder (`src/build_final_windows.py`)
`pheme-final-windows/<event>/<h>hr/<window_id>/` contains `tweets.parquet/.csv` (index 1..N in time order, `cluster_id`, `cluster_size`),
`propagation_edges.parquet/.csv` (`src, tgt, parent_id, child_id`, in-window replies only) and `semantic_edges.parquet`. `windows_summary.csv` has one row per window.
It also assembles `pheme-clusters/final_r4/` (all events) for training.

## 5. Thread-graph model (`src/train_rumour_gnn.py`)

```
venv\Scripts\python.exe src/train_rumour_gnn.py --clusters-dir pheme-clusters/tune_final_r4_t0.4 --tag v1_gfbert \
        --global-feats --emb minilm+bert --seeds 0 1 2 3 4 --threads 3 --save-preds
```
Flags: `--model gat|gcn`, `--no-cluster`, `--no-window`, `--cluster-edges`, `--global-feats`, `--event-feat`, `--emb minilm|minilm+bert`, `--only-event <event>` (per-event model).

* **Graph per thread**: tweet nodes (embedding + `[is_tweet, is_cluster, is_window, log depth, log hours since thread start]`), reply edges both ways, cluster nodes (centroid of all
  tweets of the cluster in the window, + size, + share of the thread), tweet↔cluster edges, window nodes (mean embedding of the thread's tweets in the window), tweet↔window edges, window chain.
* **Model**: 2 × `GATConv` (4 heads, hidden 128, attention dropout 0.2), ELU, dropout 0.3 → readout `[mean over nodes, root node (+ thread-level features)]` → MLP → logit; `sigmoid` = P(rumour).
  Loss `BCEWithLogits` with `pos_weight = n_neg/n_pos`; Adam (lr 1e-3, weight decay 1e-4), batch 64, ≤ 60 epochs, early stopping (patience 10) on validation macro-F1.
* **Thread-level features** (`--global-feats`, standardised with train statistics only): log #tweets, log max depth, mean depth, log duration, log #windows touched, clusters per tweet, singleton share, mean log cluster size.
* **Selection**: the epoch and decision threshold are chosen on validation macro-F1; metrics reported on test at that threshold. Per-seed rows → `pheme-results/runs/<tag>.parquet`; test and validation probabilities →
  `pheme-results/preds/<tag>_seed<s>[_val].parquet`; per-event val/test metrics are included in the run rows (`val_ev_<event>_*`).
* **Label safety**: `y` is only the target; no feature uses labels (embeddings, depth, hours and cluster statistics are text/time based). Cluster and window features are transductive over
  all tweets of a window (no labels).

## 6. Text models and the final blend

* `src/tfidf_text_model.py`: `TfidfVectorizer` (1–2-grams, sublinear tf; min_df 2 for the source text, 3 for replies) on the source tweet and, separately, the first 10 replies → `LogisticRegression(C=4, class_weight=balanced)`.
  Tag `tfidf_lr_C4` (validation macro-F1 0.846; C = 1 or 16 and 30 or 100 replies gave the same within noise, 3 replies was slightly worse at 0.824).
* `src/finetune_bert_text.py`: `bert-base-uncased` + 1-logit head, input `source [SEP] reply1 | reply2 | reply3` (URLs → `http`, mentions → `@user`), max 128 tokens, AdamW lr 3e-5, batch 16, 3 epochs,
  linear warm-up, class-weighted BCE; best epoch (3) by validation macro-F1. ~20 min per epoch on 10 CPU threads.
* `src/evaluate_per_event.py`: loads seed-averaged probabilities of each source (a pooled tag, or `prefix*` for per-event models), averages the sources with equal weight, picks the threshold on validation
  (one global threshold, and a per-event variant), and reports per event on test: accuracy, AUC, precision/recall/F1 of both classes, macro-F1. Blend choice on validation (`blend_selection.csv`):

| Blend | Val macro-F1 | Test acc | Test AUC |
|---|---:|---:|---:|
| fine-tuned BERT + TF-IDF + pooled GAT + per-event GATs (**final**) | 0.883 | 0.877 | 0.943 |
| fine-tuned BERT + pooled GAT + per-event GATs | 0.875 | 0.881 | 0.936 |
| TF-IDF + pooled GAT + per-event GATs | 0.870 | 0.870 | 0.939 |
| fine-tuned BERT + TF-IDF | 0.864 | 0.875 | 0.945 |
| fine-tuned BERT alone | 0.860 | 0.875 | 0.937 |

## 7. Statistics files

`event_stats_final.csv` (the older `event_stats.csv` is locked by another process, so the script writes the new name when needed): per event the dataset, graph, window, edge and cluster counts used in `explanation.md`.
`window_diagnostics.csv`, `window_selection_r3.csv`, `tuning_final_clustering.csv`, `results_summary.csv` (all GAT runs), `per_event_final_ci.csv` (bootstrap 95 % CIs, 2,000 resamples per event).

## 8. Known issues and gotchas

* A few CSV outputs written earlier (`semantic_windows.csv`, `event_stats.csv`) are held open by another process (Windows file lock); scripts fall back to a new file name, the parquet versions are always complete.
* All timings are for this 16-thread CPU machine (no GPU). The BERT fine-tune dominates run time (one seed).
* The small test sets (69–312 threads per event) set the precision of per-event numbers (see the confidence intervals).
* Window length hardly changes the score; the per-event choice (3/4/12/8/3 h) is validation-driven and nearly tied with several neighbours.
* Earlier exploratory runs (dynamic windows, inflation 1.5–4) are kept in `pheme-results/results_summary.csv` and `pheme-clusters/dynamic_*` for reference.

## 9. Jaccard study (after the review)

* `src/jaccard_study.py`: compares Jaccard definitions (J0, stemmed, bigrams, char 4-grams, IDF-weighted, IDF-weighted with stop words) on 99k same-thread / different-thread pairs of the final windows → `pheme-results/jaccard_study.csv`.
* `src/jaccard_claim_study.py`: nearest-neighbour label agreement of source tweets (train split only) for cosine, Jaccard and hybrids with α ∈ {0.15, 0.3, 0.5} and a window-normalised Jaccard → `pheme-results/jaccard_claim_study.csv`.
* `src/build_hybrid_mcl.py --jaccard word|idf` (default `word`): `idf` stems the words (light suffix stripping) and weights them by `log(N/df)` over the event's tweets; the weighted intersection is computed as `(B·diag(w))·Bᵀ`.
* Clusters with `--jaccard idf` for the final windows: `pheme-clusters/final_r4_idf_parts/<event>_h<h>/`; agreement with the word-Jaccard clusters: `pheme-results/jaccard_cluster_agreement.csv`.
* Also `src/review_diagnostics.py` (nearest-neighbour leakage check and leave-one-event-out TF-IDF baseline; see `explanation.md`).

## 10. Headline model and statistics (Markov clustering + TF-IDF)

* Headline blend = equal-weight average of `v1_gfbert` (pooled Markov-clustering GAT, 5 seeds), `pe_<event>` (per-event Markov-clustering GATs, 5 seeds each) and `tfidf_lr_C4`:
  `venv\Scripts\python.exe src/evaluate_per_event.py --sources tfidf_lr_C4 v1_gfbert "pe_*" --name final_tfidf_mcl` and
  `venv\Scripts\python.exe src/bootstrap_ci.py --sources tfidf_lr_C4 v1_gfbert "pe_*" --name final_tfidf_mcl`.
  Chosen by validation among the blends of `blend_selection.csv` restricted to the user's method (validation macro-F1 0.870; test acc 0.870, AUC 0.939).
* The fine-tuned BERT run (`ft_bert`, `src/finetune_bert_text.py`) is an optional extra; `--sources ft_bert tfidf_lr_C4 v1_gfbert "pe_*" --name final` reproduces the four-model numbers.
* `src/bootstrap_ci.py`: 2,000-resample bootstrap of the test threads per event for any blend; writes `per_event_<name>_ci.csv`.

## 11. Future work

* Leave-one-event-out training/evaluation for `src/train_rumour_gnn.py` and its ablations (`--no-cluster`, `--no-window`, `--model gcn`): needs a split function in `src/rumour_common.py` that holds out one event.
* Early detection: truncate threads by time or reply count before building the thread graph and the TF-IDF input.
* Claim-group-aware split: cluster source-tweet embeddings (cosine ≥ 0.85) and split by group.
* Claim-level use of the Markov clusters across threads and over successive windows.
* More BERT fine-tuning seeds/epochs, longer inputs, per-event fine-tuning; multiple TF-IDF seeds / cross-validation.
* Confirm the target table's positive class and protocol; cross-check the MCL implementation against a reference library.
