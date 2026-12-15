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
rumour F1 0.809, non-rumour F1 0.902. See `explanation.md` for the method, all results and a validity review.
That review covers near-duplicate leakage in the random split and leave-one-event-out numbers.

> Generated data (tables, embeddings, graphs, clusters, results) is **not** in this repo; regenerate it with the scripts below.
> The raw PHEME dataset is shared separately (DVC or per-event zips of `pheme-rnr-dataset/`). Unzip so the five event folders sit in `pheme-rnr-dataset/` before running the scripts.
> Download PHEME and regenerate them with the scripts below.

## Repository structure

```
.
├── README.md, requirements.txt
├── architecture.md           # implemented pipeline, graph structure, limitations
├── expected_architecture.md  # target design and evaluation still needed
├── explanation.md            # what was done and why, results, validity review
├── implementation.md         # scripts, parameters, data formats, run order
├── methodology_graph.md      # spec for per-thread propagation-graph construction
├── summary.md                # background on the 5 PHEME events
│
├── # 1. raw data -> tables -> time windows
├── build_dataframes.py                   # raw JSON -> tweets / edges / threads / windows / events tables
├── build_time_window_graphs.py           # reference implementation of 24/12/6/3 h window graphs (raw JSON)
├── build_time_windows_from_dataframes.py # same window folders, built from the tables
├── event_timeline.py, event_histograms.py
│
├── # 2. propagation graphs (GraphML, per thread and per event)
├── build_source_graphs.py, build_event_graphs.py
│
├── # 3. embeddings + semantic graphs
├── embed_tweets_sbert.py      # MiniLM-L6-v2 embeddings (384-d, L2-normalised)
├── embed_tweets_bert.py       # bert-base-uncased mean/[CLS] (extra GAT features)
├── build_semantic_graphs.py   # cosine > 0.4 edges per window
│
├── # 4. hybrid semantic graph + Markov clustering
├── build_hybrid_mcl.py        # hybrid similarity + dense torch MCL per window
├── build_hybrid_mcl_sparse.py # same CLI; sparse MCL for very large windows
├── window_diagnostics.py, select_windows.py   # choose the window length per event
├── build_final_windows.py     # final per-event windows + clusters
├── tune_clustering.py, tune_final_clustering.py
│
├── # 5. models
├── rumour_common.py           # split (seed 42, stratified by event x label), threshold, metrics
├── train_rumour_gnn.py        # thread-graph GAT / GCN classifier
├── tfidf_text_model.py        # TF-IDF + logistic regression
├── baseline_rumour_lr.py      # embedding-only baselines
├── finetune_bert_text.py      # fine-tuned BERT (optional extra)
│
└── # 6. evaluation and analysis
    ├── evaluate_per_event.py, bootstrap_ci.py, summarize_results.py, event_stats.py
    └── review_diagnostics.py, jaccard_study.py, jaccard_claim_study.py
```

Folders the scripts create (git-ignored): `pheme-rnr-dataset/` (input), `pheme-dataframes/`, `pheme-time-windows/`,
`pheme-embeddings/`, `pheme-semantic-graphs/`, `pheme-clusters/`, `pheme-final-windows/`, `pheme-results/`.

## Setup

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

Put PHEME at `pheme-rnr-dataset/<event>/{rumours,non-rumours}/<thread_id>/{source-tweet,reactions}/*.json`.
Run every script from the repo root, because the paths are relative. Some driver scripts call `venv\Scripts\python.exe`.

## Run order

```bash
python build_dataframes.py                       # ~28 min
python build_time_windows_from_dataframes.py
python embed_tweets_sbert.py
python embed_tweets_bert.py                      # ~1 h on CPU
python build_semantic_graphs.py
python window_diagnostics.py
python select_windows.py --run && python select_windows.py --summarize
python build_final_windows.py --windows charliehebdo=3 ferguson=4 germanwings-crash=12 ottawashooting=8 sydneysiege=3 --inflation 4 --name final_r4
python train_rumour_gnn.py --clusters-dir pheme-clusters/final_r4 --tag v1_gfbert --global-feats --emb minilm+bert --seeds 0 1 2 3 4 --save-preds
python tfidf_text_model.py
python evaluate_per_event.py --sources tfidf_lr_C4 v1_gfbert "pe_*" --name final_tfidf_mcl
python bootstrap_ci.py --sources tfidf_lr_C4 v1_gfbert "pe_*" --name final_tfidf_mcl
```

Per-event GATs (`pe_<event>`) come from `train_rumour_gnn.py --only-event <event> --tag pe_<event>`.
See `implementation.md` for every flag and the exact commands.
