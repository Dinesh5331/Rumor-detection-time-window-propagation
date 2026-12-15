# Architecture (as implemented)

Task: classify each PHEME Twitter thread (source tweet + replies) as **rumour (1)** or **non-rumour (0)**.
Data: 5 events, 5,802 threads, 102,440 unique tweets. Labels are only the training target, never a feature.

## Pipeline

```
pheme-rnr-dataset/ (raw tweet JSON, label = folder name)
        |  src/build_dataframes.py            dedupe by tweet id, rebuild reply edges, assign windows
        v
pheme-dataframes/  tweets | edges | threads | windows | events   (parquet + csv)
        |                                   |
        |  src/build_time_windows_from_dataframes.py      src/embed_tweets_sbert.py
        v                                   v
pheme-time-windows/ (propagation graph      pheme-embeddings/minilm_l6_v2.npy
 per 24/12/6/3 h window)                    (all-MiniLM-L6-v2, 384-d, L2-normalised)
                                            |
                      src/build_hybrid_mcl.py   v
                      hybrid similarity per window: sim = 0.15*Jaccard + 0.85*cosine
                      edge if sim > 0.4  ->  Markov clustering (MCL)
                                            |
                                            v
                              pheme-clusters/<scheme>_r<inflation>/node_clusters.parquet
                                            |
        src/select_windows.py / src/build_final_windows.py   (window length per event, chosen on validation)
                                            v
                       pheme-final-windows/<event>/<h>hr/<window>/ {tweets, propagation_edges, semantic_edges}
                                            |
                                            v
                 src/train_rumour_gnn.py   per-thread graph -> GAT -> sigmoid  P(rumour)
                 src/tfidf_text_model.py   TF-IDF + logistic regression
                 src/finetune_bert_text.py (extra, optional) fine-tuned BERT
                                            |
                                            v
                 src/evaluate_per_event.py  average of probabilities, per-event metrics, bootstrap CIs
```

## Per-thread graph fed to the GAT (`src/train_rumour_gnn.py`)

| Node type | Feature | Links |
|---|---|---|
| tweet | MiniLM embedding + depth + hours since thread start | reply edges (propagation graph) |
| cluster | centroid of the cluster's tweets in the window + size | tweet -> its MCL cluster |
| window | mean embedding of the thread's tweets in that window | tweets -> window; windows chained in time |

2-layer GAT (or GCN) -> readout [mean over nodes, root node] -> MLP -> sigmoid.
Loss: BCE with pos_weight; Adam; early stopping and threshold chosen on validation macro-F1 only.

## Components

| Stage | Scripts |
|---|---|
| Tables and windows | `src/build_dataframes.py`, `src/build_time_windows_from_dataframes.py`, `src/build_time_window_graphs.py` (reference), `src/event_timeline.py`, `src/event_histograms.py` |
| GraphML propagation graphs | `src/build_source_graphs.py`, `src/build_event_graphs.py` |
| Embeddings, semantic graphs | `src/embed_tweets_sbert.py`, `src/embed_tweets_bert.py`, `src/build_semantic_graphs.py` |
| Hybrid graph + MCL, window choice | `src/build_hybrid_mcl.py`, `src/build_hybrid_mcl_sparse.py`, `src/select_windows.py`, `src/window_diagnostics.py`, `src/build_final_windows.py`, `src/tune_clustering.py`, `src/tune_final_clustering.py` |
| Models | `src/rumour_common.py`, `src/train_rumour_gnn.py`, `src/tfidf_text_model.py`, `src/baseline_rumour_lr.py`, `src/finetune_bert_text.py` |
| Evaluation / analysis | `src/evaluate_per_event.py`, `src/bootstrap_ci.py`, `src/summarize_results.py`, `src/event_stats.py`, `src/review_diagnostics.py`, `src/jaccard_study.py`, `src/jaccard_claim_study.py` |

## Data rules

- Dedupe by tweet id (Ferguson copies 772 source tweets into `reactions/`; 24,175 files -> 23,403 unique).
- Self-replies ignored; unresolved parents kept as orphans.
- Windows start at the event's first tweet floored to the hour; a reply edge belongs to a window only if parent and child share it.
- Split: stratified random 70/15/15 (event x label), seed 42 (train 4,061 / val 870 / test 871).

## Current results (random split)

Headline = Markov-clustering GAT (pooled + per-event) averaged with TF-IDF LR:
accuracy 0.870, AUC 0.939, rumour F1 0.809, non-rumour F1 0.902.
GAT alone: 0.854 / 0.924.

## Known limitations

- Random split leaks near-duplicate claims; leave-one-event-out TF-IDF falls to accuracy 0.724 / AUC 0.785.
- Source-only TF-IDF (0.859) is about as good as with replies (0.866): graph, cluster and window gains are not yet demonstrated.
- Jaccard adds nothing beyond MiniLM cosine (hybrid is effectively 0.85 x cosine).
- Cluster and window features are transductive (built from all tweets' text, no labels).
- LLM-VN reproduction (Qwen + virtual node + Bi-GAT) is shelved and not part of this repo.
