# Rumour Detection with Time-Window Propagation and Semantic Graphs (PHEME)

Rumour vs non-rumour classification of Twitter threads on the **PHEME** dataset (5 events:
charliehebdo, ferguson, germanwings-crash, ottawashooting, sydneysiege; 5,802 threads, 102,440 unique tweets).

Pipeline:

1. **Time windows.** The tweets of each event are split into time windows counted from the event's first tweet.
2. **Propagation graph** per window, built from reply edges (`in_reply_to_status_id`).
3. **Semantic graph** per window. Each tweet is embedded with sentence-BERT `all-MiniLM-L6-v2`, and the hybrid
   similarity is `0.15·Jaccard + 0.85·cosine`. Two tweets are linked when the similarity is above 0.4.
4. **Markov clustering (MCL)** on the weighted semantic graph of each window.
5. **Thread graph.** Tweet nodes, reply edges, cluster nodes and window nodes go into a **GAT**, followed by a sigmoid that gives P(rumour).
6. The GAT output is blended with a TF-IDF + logistic-regression text model.

Final result (stratified 70/15/15 split, test = 871 threads): accuracy 0.870, AUC 0.939,
rumour F1 0.809, non-rumour F1 0.902. See `docs/explanation.md` for the method, all results and a validity review.
That review covers near-duplicate leakage in the random split and leave-one-event-out numbers.

> Generated data (tables, embeddings, graphs, clusters, results) is **not** in this repo; regenerate it with the scripts below.
> The raw PHEME dataset is shared separately (DVC or per-event zips of `pheme-rnr-dataset/`). Unzip so the five event folders sit in `pheme-rnr-dataset/` before running the scripts.

## Repository structure

```
.
├── README.md, requirements.txt, LICENSE
├── docs/
│   ├── architecture.md           # implemented pipeline, graph structure, limitations
│   ├── expected_architecture.md  # target design and evaluation still needed
│   ├── explanation.md            # what was done and why, results, validity review
│   ├── implementation.md         # scripts, parameters, data formats, run order
│   ├── methodology_graph.md      # spec for per-thread propagation-graph construction
│   └── summary.md                # background on the 5 PHEME events
└── src/                          # all pipeline code; run from the repo root
    ├── build_dataframes.py, build_time_window_graphs.py, build_time_windows_from_dataframes.py,
    │   event_timeline.py, event_histograms.py        # 1. raw data -> tables -> time windows
    ├── build_source_graphs.py, build_event_graphs.py # 2. GraphML propagation graphs
    ├── embed_tweets_sbert.py, embed_tweets_bert.py, build_semantic_graphs.py   # 3. embeddings, semantic graphs
    ├── build_hybrid_mcl.py, build_hybrid_mcl_sparse.py, window_diagnostics.py, select_windows.py,
    │   build_final_windows.py, tune_clustering.py, tune_final_clustering.py    # 4. hybrid graph + MCL, windows
    ├── rumour_common.py, train_rumour_gnn.py, tfidf_text_model.py,
    │   baseline_rumour_lr.py, finetune_bert_text.py                             # 5. models
    └── evaluate_per_event.py, bootstrap_ci.py, summarize_results.py, event_stats.py,
        review_diagnostics.py, jaccard_study.py, jaccard_claim_study.py          # 6. evaluation, analysis
```

Folders the scripts create (git-ignored): `pheme-rnr-dataset/` (input), `pheme-dataframes/`, `pheme-time-windows/`,
`pheme-embeddings/`, `pheme-semantic-graphs/`, `pheme-clusters/`, `pheme-final-windows/`, `pheme-results/`.

## Setup

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

Put PHEME at `pheme-rnr-dataset/<event>/{rumours,non-rumours}/<thread_id>/{source-tweet,reactions}/*.json`.
Run every script from the repo root as `python src/<script>.py`; data paths are relative to the root. Some driver scripts call `venv\Scripts\python.exe`.

## Run order

```bash
python src/build_dataframes.py                       # ~28 min
python src/build_time_windows_from_dataframes.py
python src/embed_tweets_sbert.py
python src/embed_tweets_bert.py                      # ~1 h on CPU
python src/build_semantic_graphs.py
python src/window_diagnostics.py
python src/select_windows.py --run && python src/select_windows.py --summarize
python src/build_final_windows.py --windows charliehebdo=3 ferguson=4 germanwings-crash=12 ottawashooting=8 sydneysiege=3 --inflation 4 --name final_r4
python src/train_rumour_gnn.py --clusters-dir pheme-clusters/final_r4 --tag v1_gfbert --global-feats --emb minilm+bert --seeds 0 1 2 3 4 --save-preds
python src/tfidf_text_model.py
python src/evaluate_per_event.py --sources tfidf_lr_C4 v1_gfbert "pe_*" --name final_tfidf_mcl
python src/bootstrap_ci.py --sources tfidf_lr_C4 v1_gfbert "pe_*" --name final_tfidf_mcl
```

Per-event GATs (`pe_<event>`) come from `src/train_rumour_gnn.py --only-event <event> --tag pe_<event>`.
See `docs/implementation.md` for every flag and the exact commands.
