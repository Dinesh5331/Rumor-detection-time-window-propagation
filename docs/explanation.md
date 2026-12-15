# What we did and why — PHEME rumour detection with time-window graphs

This document explains the project in plain terms: the task, the data, every step of the pipeline, the decisions
we made (and the evidence for them), the bottlenecks we found, and the final results (at the end).
The code-level details (scripts, folders, commands) are in `implementation.md`.

---

## 1. The task

**PHEME** is a collection of Twitter conversations about five breaking-news events. Every conversation
(a *thread*) is one **source tweet** plus the **replies** to it, and the thread carries one label:

* **rumour** (positive / "true" class): the source tweet makes an unverified claim,
* **non-rumour** (negative / "false" class): it does not.

The goal is to predict the label of a thread. The label is used **only as the training target**; it is never
an input feature. We split the 5,802 threads 70 / 15 / 15 into train / validation / test (stratified by event and
label, seed 42): 4,061 / 870 / 871 threads, with the same 34 % rumour share in each part.

## 2. The data, per event

| | Charlie Hebdo | Ferguson | Germanwings | Ottawa | Sydney | Total |
|---|---:|---:|---:|---:|---:|---:|
| Threads | 2,079 | 1,143 | 469 | 890 | 1,221 | 5,802 |
| Rumour threads | 458 | 284 | 238 | 470 | 522 | 1,972 |
| Non-rumour threads | 1,621 | 859 | 231 | 420 | 699 | 3,830 |
| Rumour share | 22.0 % | 24.8 % | 50.7 % | 52.8 % | 42.8 % | 34.0 % |
| Raw tweet files | 38,268 | 24,175 | 4,489 | 12,284 | 23,996 | 103,212 |
| Duplicate source copies removed | 0 | 772 | 0 | 0 | 0 | 772 |
| **Unique tweets** | **38,268** | **23,403** | **4,489** | **12,284** | **23,996** | **102,440** |
| Duration (days) | 15.3 | 35.7 | 8.4 | 3.5 | 4.0 | |
| Reply edges (parent in dataset) | 35,506 | 21,743 | 3,978 | 11,223 | 22,483 | 94,933 |
| Replies whose parent is missing | 538 | 452 | 41 | 151 | 278 | 1,460 |
| Avg tweets per thread | 18.4 | 20.5 | 9.6 | 13.8 | 19.7 | 17.7 |
| Largest thread | 346 | 288 | 77 | 108 | 342 | 346 |
| Threads without replies | 77 | 133 | 64 | 33 | 48 | 355 |
| Avg / max reply depth | 3.7 / 22 | 3.6 / 47 | 2.2 / 19 | 2.8 / 19 | 3.9 / 19 | |
| Median reply delay (min) | 9.3 | 10.7 | 9.6 | 8.0 | 6.4 | |
| Train / val / test threads | 1455 / 312 / 312 | 800 / 171 / 172 | 329 / 71 / 69 | 623 / 133 / 134 | 854 / 183 / 184 | 4061 / 870 / 871 |

**Tweet-count check.** 103,212 raw JSON files − 772 duplicates = 102,440 unique tweets. The tweets in the time windows add
up to exactly 102,440 for every window length that was built (24, 12, 6, 3 hours and the final per-event windows).
The 772 duplicates are Ferguson source tweets that were also copied into the `reactions/` folder; we keep one copy and
ignore self-replies.

**Shape of the traffic.** All five events are short bursts: most tweets arrive within the first one or two days, then
a long, almost empty tail (see `pheme-nx-graphs/<event>/histograms/`). The busiest 3-hour window has up to ~7,000
tweets while the median window has only 10–50. This burstiness drives most window-design decisions below.

## 3. The pipeline, step by step

### Step 1 — Everything as tables (dataframes)
All raw JSON tweets were read once into pandas tables (`pheme-dataframes/`): one row per tweet, one row per reply edge,
one row per thread, and one row per time window. This replaced the earlier graph files (GraphML/JSON), which were archived,
and makes statistics easy (filter, group, count). The window-by-window JSON/GraphML files were regenerated from the tables and
are byte-identical to the originals.

### Step 2 — Time windows and the propagation graph
A **propagation graph** has a node per tweet and an edge parent → reply. We cut each event into fixed-length **time
windows** starting at the event's first tweet (rounded down to the hour). Inside a window the propagation graph keeps only
the reply edges whose parent and reply both fall in that window. We first built 24 / 12 / 6 / 3-hour windows for all events.

### Step 3 — Semantic graph, and why the model choice mattered
A **semantic graph** links tweets whose text is similar. Each tweet is turned into a vector (an *embedding*) and two tweets
in the same window get an edge when their similarity is above a threshold.

* With the raw pre-trained **BERT** (`bert-base-uncased`), cosine similarity > 0.4 linked 99.5–100 % of all tweet pairs: every window
  became a complete graph (about 1.5 billion edges in total), which carries no information. Raw BERT vectors all point in a similar
  direction, so similarities are uniformly high.
* We therefore used **sentence-BERT** (`all-MiniLM-L6-v2`), which is trained to make similarity meaningful. At 0.4 only about
  15–25 % of pairs link.

### Step 4 — Hybrid similarity (your formula) and Markov clustering
Inside every window the similarity of two tweets is

    sim(t1, t2) = α · Jaccard(t1, t2) + β · cosine(t1, t2),   β = 0.85, α = 0.15

* **Jaccard** = overlap of the two tweets' word sets (lower-cased, URLs and @mentions removed, stop words removed).
* **cosine** = cosine of the MiniLM vectors.
* An edge is added when `sim > 0.4`. Jaccard between two tweets is tiny (average ≈ 0.007), so the score is almost 0.85 × cosine
  and the graph is sparser than the cosine-only one (about 6–10 % density).

On this weighted graph we run **Markov clustering (MCL)** per window: random-walk flow is alternately spread
(expansion) and sharpened (inflation) until the graph falls apart into groups of mutually similar tweets. The
*inflation* value sets the granularity (higher = more, smaller clusters). Each tweet ends up in exactly one cluster per window.
The number of clusters is free (as requested); we tuned it (Section 5).

### Step 5 — Choosing the window length per event
Instead of one window length for all events we chose a **static window length per event**, using the histograms and the data:

1. *Diagnostics* (`src/window_diagnostics.py`) for 2, 3, 4, 6, 8, 12, 24 h: number of windows, tweets per window, how much of the
   event sits in the busiest window, and how many reply edges stay inside a window. The trade-off is clear: short windows resolve the
   burst but cut reply chains (only 68–81 % of replies stay in a 2-hour window), long windows keep cascades (90–98 %) but pile the whole burst into one window.
   A window is only eligible if its busiest window has ≤ 11,000 tweets (dense Markov clustering stays tractable).
2. *Validation* (`src/select_windows.py`): for every eligible length we clustered, trained the same graph model and measured the
   event's own **validation** macro-F1. The best length per event is the arg-max on validation (test was never used):

| Event | Chosen window | Windows | Median / max tweets per window |
|---|---:|---:|---:|
| Charlie Hebdo | 3 h | 95 | 10 / 6,997 |
| Ferguson | 4 h | 108 | 15.5 / 3,542 |
| Germanwings | 12 h | 15 | 54 / 2,813 |
| Ottawa | 8 h | 11 | 38 / 8,872 |
| Sydney | 3 h | 31 | 34 / 4,382 |

Honest note: the differences between window lengths were small (about 0.01–0.03 validation macro-F1, with a seed-to-seed spread of
0.01–0.04), so the choice is a sensible default more than a sharp optimum. Ottawa (4 h vs 8 h) and Germanwings (2, 8, 12, 24 h) were essentially tied.

For the chosen windows we saved, per window (`pheme-final-windows/`): the tweets, the in-window **propagation edges**, the **hybrid
semantic edges** and the **clusters** (260 windows, all 102,440 tweets).

| Final windows | Charlie | Ferguson | Germanwings | Ottawa | Sydney | Total |
|---|---:|---:|---:|---:|---:|---:|
| Propagation edges inside windows | 28,200 | 16,979 | 3,726 | 10,349 | 19,077 | 78,331 |
| Hybrid semantic edges | 4.49 M | 1.39 M | 0.50 M | 3.93 M | 2.76 M | 13.06 M |
| Median semantic density | 6.1 % | 6.8 % | 9.6 % | 9.1 % | 7.7 % | |
| Clusters (inflation 4) | 13,880 | 10,377 | 1,270 | 2,840 | 7,674 | 36,041 |
| of which singletons | 10,889 | 8,380 | 942 | 2,170 | 6,040 | 28,421 |

### Step 6 — Combining propagation graph and clusters with a GAT
For every thread we build **one small graph** and classify it with a **Graph Attention Network (GAT)**:

* **tweet nodes**: the tweet's text embedding (+ reply depth and time since the thread started),
* **reply edges**: the propagation graph,
* **cluster nodes**: the semantic clusters the thread's tweets fall into (feature = the average embedding of *all* tweets of
  that cluster in that window), linked to their tweets,
* **window nodes**: one per time window the thread touches (feature = average embedding of the thread's tweets in the window), linked
  to those tweets and chained in time. This is the "aggregation over time windows".

Two GAT layers pass information along the edges, the readout takes the mean over all nodes plus the source-tweet node, and an MLP with a
**sigmoid** outputs P(rumour). It is trained with weighted binary cross-entropy (rumours are the minority). Epoch and decision
threshold are chosen on validation only. We also added thread-level numbers to the readout (size, depth, duration, windows touched,
cluster statistics) and richer text features (BERT + MiniLM vectors).

### Step 7 — Finding the bottleneck, then fixing it
Results with the graph model were stuck at ≈ 0.83–0.85 accuracy. We checked where errors come from:

* **Graph structure and clusters add little.** Ablations (propagation only / without clusters / without window nodes / GCN instead of GAT) all
  land within ≈ 0.01 macro-F1 of each other, which is seed noise; clustering settings (inflation 1.5–6, threshold 0.3–0.6) also made
  no significant difference. A plain logistic regression on the source tweet's sentence vector already scores 0.815 accuracy.
* **Threads without replies are the easiest** (92.6 % accuracy for the graph-model blend; 54 test threads), so the source tweet's wording carries most of the signal. Mid-size threads (2–5 tweets) are the hardest (82 %; 122 test threads).
* **A simple TF-IDF word model beat the graph model**: 0.860 accuracy and 0.937 AUC against 0.847 / 0.919. The frozen sentence
  embeddings lose the exact words that separate rumours from non-rumours.

So the bottleneck is the **text representation**, not the graph. Two additions fixed most of it:

* a **TF-IDF + logistic regression** model (word 1–2-grams of the source tweet and its first 10 replies), and
* a **fine-tuned BERT** classifier (reads "source tweet [SEP] first 3 replies", 3 epochs on CPU, trained on the train threads only).

The **main predictor** is the average of the probabilities of **three models: the Markov-clustering GAT (pooled, 5 seeds), per-event Markov-clustering GATs (5 seeds each) and the TF-IDF logistic regression** (the combination you asked for: Markov clustering + TF-IDF). They make different errors, and because the TF-IDF model is independent of the graph model no leakage-prone stacking is needed. A fine-tuned BERT classifier was also trained and is reported separately as an optional extra (it raises accuracy by about 0.7 points, from 0.870 to 0.877).

## 4. Assumptions and caveats (please check)

* α = 1 − β = 0.15; edge threshold 0.4 carries over to the hybrid score; Jaccard on word sets without stop words.
* The unit of classification is the **thread**; the split is random over all events (not leave-one-event-out).
* The cluster and window features are built from the text of **all** tweets in a window (including validation/test threads) but never from labels.
* The inflation value (4) and the window-selection rule were my choices. For inflation, 3 / threshold 0.6 had a marginally higher
  validation score (0.837 vs 0.833, within noise) but leaves most tweets in singleton clusters; we preferred the more meaningful clusters.
* The GAT models use 5 seeds; the TF-IDF and fine-tuned BERT models use one.
* **Comparison with the target table:** we compare mainly on **accuracy and AUC**, and report precision/recall/F1 for **both** classes (rumour = positive, and non-rumour precision/recall), so either convention can be read off.
* Test sets per event are small (69–312 threads), so differences of 2–3 points are within sampling noise (confidence intervals below).

## 5. What we tried (validation / test summary)

| Experiment | Val macro-F1 | Test acc | Test macro-F1 |
|---|---:|---:|---:|
| Logistic regression, source-tweet vector | 0.799 | 0.815 | 0.802 |
| GAT, dynamic windows, MiniLM (3 seeds) | 0.826 | 0.835 | 0.821 |
| GAT, propagation only (no clusters / windows) | 0.825 | 0.829 | 0.815 |
| GAT, fixed 3-hour windows | 0.830 | 0.829 | 0.815 |
| GAT, final per-event windows (5 seeds) | 0.826 | 0.830 | 0.815 |
| + thread-level features | 0.831 | 0.831 | 0.816 |
| + BERT text features | 0.840 | 0.845 | 0.830 |
| + both | 0.844 | 0.848 | 0.832 |
| TF-IDF + logistic regression | 0.846 | 0.860 | 0.844 |
| Fine-tuned BERT (source + 3 replies) | 0.860 | 0.875 | 0.863 |
| **Blend of 4 models (final)** | **0.883** | **0.877** | **0.864** |

Clustering tuning on the final windows (plain GAT, 5 seeds; inflation / threshold → val macro-F1): 2/0.4 → 0.831, 3/0.4 → 0.826,
4/0.4 → 0.833, 6/0.4 → 0.832, 3/0.3 → 0.827, 3/0.5 → 0.835, 3/0.6 → 0.837. All within noise.

---

# RESULTS

> Three rows of results are reported, from the strict method to the extras. **The headline is B (Markov clustering + TF-IDF).**
> A = Markov-clustering GAT only; B = A averaged with the TF-IDF model (as you asked: "continue to use tf-idf and markov"); C = B plus a fine-tuned BERT classifier (optional extra).

| Model (test set, 871 threads) | Accuracy | AUC | F1 rumour | F1 non-rumour | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| A. Markov-clustering GAT (pooled + per-event GATs) | 0.854 | 0.924 | 0.789 | 0.888 | 0.839 |
| TF-IDF logistic regression alone | 0.860 | 0.937 | 0.795 | 0.894 | 0.844 |
| **B. Markov-clustering GAT + TF-IDF (headline)** | **0.870** | **0.939** | **0.809** | **0.902** | **0.856** |
| C. B + fine-tuned BERT (optional extra) | 0.877 | 0.943 | 0.821 | 0.906 | 0.864 |

## B. Headline: Markov-clustering GAT (pooled + per-event, 5 seeds each) + TF-IDF, per event, test set

Decision threshold chosen on validation. Rumour = positive class.

| Event | n test | Accuracy | Target acc. | AUC | Target AUC | Precision (rumour) | Recall (rumour) | F1 (rumour) | F1 (non-rumour) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Charlie Hebdo | 312 | 0.897 | 0.923 | 0.953 | 0.962 | 0.734 | 0.841 | 0.784 | 0.933 |
| Ferguson | 172 | 0.849 | 0.860 | 0.899 | 0.903 | 0.718 | 0.651 | 0.683 | 0.901 |
| Germanwings | 69 | 0.841 | 0.894 | **0.972** | 0.827 | 0.900 | 0.771 | 0.831 | 0.849 |
| Ottawa | 134 | 0.873 | 0.876 | **0.944** | 0.846 | 0.865 | 0.901 | 0.883 | 0.862 |
| Sydney | 184 | **0.853** | 0.829 | **0.924** | 0.858 | 0.851 | 0.797 | 0.824 | 0.874 |
| **All** | 871 | 0.870 | | 0.939 | | 0.811 | 0.808 | 0.809 | 0.902 |

Non-rumour-class precision / recall: Charlie 0.953 / 0.914, Ferguson 0.887 / 0.915, Germanwings 0.795 / 0.912, Ottawa 0.883 / 0.841, Sydney 0.855 / 0.895.

Gaps to the target table: accuracy −0.026 (Charlie), −0.011 (Ferguson), −0.053 (Germanwings), −0.003 (Ottawa), **+0.024** (Sydney); AUC −0.009 (Charlie), −0.004 (Ferguson), **+0.145** (Germanwings), **+0.098** (Ottawa), **+0.066** (Sydney).
So with Markov clustering + TF-IDF, AUC is at or above target on three events and within 0.01 on the other two; accuracy is above target only on Sydney, within 0.011 on Ferguson and 0.003 on Ottawa, and below on Charlie and (mainly) Germanwings.

95 % bootstrap confidence intervals (2,000 resamples of the test threads, `src/bootstrap_ci.py`):

| Event | Accuracy (95 % CI) | Target acc. inside CI? | AUC (95 % CI) | Target AUC inside CI? |
|---|---|---|---|---|
| Charlie Hebdo | 0.897 (0.862–0.929) | yes | 0.953 (0.929–0.972) | yes |
| Ferguson | 0.849 (0.791–0.901) | yes | 0.899 (0.844–0.944) | yes |
| Germanwings | 0.841 (0.754–0.928) | yes | 0.972 (0.937–0.995) | no (we are higher) |
| Ottawa | 0.873 (0.813–0.925) | yes | 0.944 (0.904–0.973) | no (we are higher) |
| Sydney | 0.853 (0.804–0.902) | yes | 0.924 (0.883–0.963) | no (we are higher) |

Every target accuracy lies inside our confidence interval, so none of the accuracy differences is statistically distinguishable from the target (the test sets are small: 69–312 threads); point estimates are 1–5 points below target accuracy on Charlie Hebdo, Ferguson and Germanwings.
Files: `pheme-results/per_event_final_tfidf_mcl.csv`, `per_event_final_tfidf_mcl_ci.csv`.

### What the Markov clustering contributes here
Honest note: in all our ablations the cluster and window nodes change the GAT's scores by less than the seed noise, and TF-IDF alone already scores 0.860 accuracy, so the gain of B over TF-IDF alone (+1.0 point accuracy, +0.002 AUC) comes mostly from adding the graph model as a second, differently-built predictor. The cluster-level contribution is a topic for future work (see "Future work" at the end).

## C. Optional extra: four-model blend that also contains the fine-tuned BERT classifier, test set

Decision threshold chosen on validation. **Overall (871 test threads): accuracy 0.877, AUC 0.943, rumour F1 0.821,
non-rumour F1 0.906, macro-F1 0.864.**

### Per event, compared with the targets (rumour = positive class; "target" columns are the table you provided)

| Event | n test | Accuracy | Target acc. | AUC | Target AUC | Precision (rumour) | Recall (rumour) | F1 (rumour) | F1 (non-rumour) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Charlie Hebdo | 312 | 0.904 | 0.923 | 0.957 | 0.962 | 0.753 | 0.841 | 0.795 | 0.937 |
| Ferguson | 172 | 0.831 | 0.860 | 0.902 | 0.903 | 0.667 | 0.651 | 0.659 | 0.888 |
| Germanwings | 69 | **0.942** | 0.894 | **0.992** | 0.827 | 0.970 | 0.914 | 0.941 | 0.943 |
| Ottawa | 134 | 0.858 | 0.876 | **0.945** | 0.846 | 0.833 | 0.915 | 0.872 | 0.840 |
| Sydney | 184 | **0.864** | 0.829 | **0.925** | 0.858 | 0.875 | 0.797 | 0.834 | 0.885 |
| **All** | 871 | 0.877 | | 0.943 | | 0.815 | 0.828 | 0.821 | 0.906 |

Non-rumour-class precision / recall (for comparison with a table that treats non-rumour as positive):
Charlie 0.953 / 0.922, Ferguson 0.885 / 0.891, Germanwings 0.917 / 0.971, Ottawa 0.893 / 0.794, Sydney 0.857 / 0.914.

### How close are we to the targets?

* **AUC:** above target on Germanwings, Ottawa and Sydney; within 0.005 on Charlie Hebdo (0.957 vs 0.962) and 0.001 on Ferguson (0.902 vs 0.903).
* **Accuracy:** above target on Germanwings (+0.048) and Sydney (+0.035); below on Charlie Hebdo (−0.019), Ferguson (−0.029) and Ottawa (−0.018).
* **Statistical caveat (95 % bootstrap confidence intervals, test set):**

| Event | Accuracy (95 % CI) | Target acc. inside CI? | AUC (95 % CI) | Target AUC inside CI? |
|---|---|---|---|---|
| Charlie Hebdo | 0.904 (0.872–0.933) | yes | 0.957 (0.935–0.975) | yes |
| Ferguson | 0.831 (0.773–0.884) | yes | 0.902 (0.847–0.945) | yes |
| Germanwings | 0.942 (0.884–0.986) | yes | 0.992 (0.972–1.000) | no (we are higher) |
| Ottawa | 0.858 (0.791–0.910) | yes | 0.945 (0.905–0.976) | no (we are higher) |
| Sydney | 0.864 (0.815–0.913) | yes | 0.925 (0.883–0.963) | no (we are higher) |

**Reading:** every target accuracy lies inside our confidence interval, so on three events (Charlie, Ferguson, Ottawa) we are *statistically indistinguishable*
from the target with point estimates 2–3 points lower, and on the other two we are at or above it.

### Where the model is weakest
Ferguson's rumour class (recall 0.65, F1 0.66): only 25 % of its threads are rumours and many are short, so there is little text to go on (improvement ideas are listed under "Future work").

Result files: `pheme-results/per_event_final.csv` (both threshold modes), `per_event_final_ci.csv`, `blend_selection.csv`, `results_summary.csv`,
`event_stats_final.csv`, `window_diagnostics.csv`, `window_selection_r3.csv`.


---

# EVALUATION CHECKS (end-to-end review; script: `src/review_diagnostics.py`)

These checks put the results above in context.

1. **The random split rewards remembering claims seen in training.** The same claim is tweeted by many users, so near-identical source tweets land in both train and test.
   A 1-nearest-neighbour rule on the source-tweet vector (copy the label of the most similar *training* thread, no learning at all) already reaches **0.862 accuracy**, on par with our graph model (0.85).
   6.3 % of test threads have a training source tweet with cosine ≥ 0.95 (1-NN label agreement 96 %); 28 % have ≥ 0.85. Our final blend is also more accurate on threads that have a close training twin
   (0.911 for similarity ≥ 0.9, 0.863 below 0.8).
2. **Leave-one-event-out (train on four events, test on the fifth) is much harder.** With the TF-IDF model: mean accuracy **0.724** and AUC **0.785**, versus 0.86 / 0.93 on the same events with the random split.
   Per held-out event (accuracy / AUC / rumour F1): Charlie 0.833 / 0.853 / 0.635, Ferguson 0.763 / 0.675 / 0.273, Germanwings 0.659 / 0.801 / 0.553, Ottawa 0.680 / 0.794 / 0.608, Sydney 0.686 / 0.803 / 0.504.
   Leave-one-event-out is the usual PHEME protocol; our headline numbers are for the easier, random-split setting and will not transfer to a new event.
3. **Replies add little in this setting.** TF-IDF on the source tweet alone: accuracy 0.859 / AUC 0.936; source + first 10 replies: 0.866 / 0.937. Together with the ablations (clusters, window nodes, graph vs no graph all within noise),
   in the random-split setting the text carries most of the signal and the graph components add a small, noise-level amount.
4. **Validation was reused for several choices** (epoch, threshold, window length, clustering setting, blend), so the final validation score (0.883) is somewhat optimistic relative to test (0.864).
   Per-event test sets are small (69–312 threads); fine-tuned BERT and TF-IDF use one seed.
5. **The hybrid formula is almost pure cosine**: the Jaccard term averages ≈ 0.007, so α · Jaccard ≈ 0.001. Clusters at inflation 4 are 79 % singletons (72 % of tweets sit in multi-tweet clusters, mean cosine to centroid 0.75).
6. **Verification done:** the propagation windows and the cosine semantic edges were checked against independent recomputations (0 mismatches on 43 windows); tweet totals match for every window length; the final-window assembly and thread-graph builder were checked by sums and alignments.


---

# FIX 1 — THE JACCARD TERM OF THE HYBRID SIMILARITY (studied after the review)

**Problem.** In `sim = 0.15·Jaccard + 0.85·cosine` the word-set Jaccard averages ≈ 0.007 over tweet pairs of a window, so the hybrid was practically pure cosine.

**Question.** Is that a flaw of the Jaccard *definition* (fixable) or of the idea itself? Two label-free / train-only checks on the final windows (`src/jaccard_study.py`, `src/jaccard_claim_study.py`):

1. *Same-conversation test* (99,031 pairs; same thread vs different thread, same window). AUC alone: cosine 0.721; Jaccard variants 0.569–0.576
   (original word set 0.569, stemmed 0.574, + bigrams 0.574, character 4-grams 0.571, IDF-weighted 0.575, IDF-weighted with stop words kept 0.576). Hybrid with any of them: 0.7217–0.7222 (cosine alone 0.7212).
   The Jaccard term flips only 0.2–0.6 % of the edge decisions at the 0.4 threshold. Replies rarely repeat the source's wording, so lexical overlap is low even inside a conversation (mean 0.05).
2. *Same-claim-type test* (3,960 train source tweets, nearest neighbour inside the window, label agreement; labels used only to judge the similarity, on train threads only).
   Cosine 0.865; Jaccard alone 0.840 (IDF-weighted 0.835) — so Jaccard does carry signal — but every hybrid is within ±0.003 of cosine (0.15·J0: 0.864, 0.15·J_idf: 0.865, α = 0.3 or 0.5 and a window-normalised Jaccard are equal or slightly worse). The standard error is ≈ 0.006, so none of these differences is real.

**Finding.** Jaccard overlap is *redundant* with the sentence-embedding cosine here: changing its definition (stemming, bigrams, character n-grams, IDF weights), its scale (normalisation) or its weight α changes nothing measurable.
The formula is valid and harmless; the Jaccard term is best described as a lexical regulariser on top of the cosine graph rather than a separate source of information.

**What was changed.** `src/build_hybrid_mcl.py` got an option `--jaccard idf` (IDF-weighted Jaccard of stemmed words; no hand-made stop-word list; IDF from the event's own tweets, no labels). The default stays the original `word` Jaccard so that all existing results remain valid.
Re-clustering all final windows with `--jaccard idf` gives nearly identical clusters (agreement with the original clusters: adjusted Rand index 0.93–0.98, NMI 0.98–0.99; hybrid edges −0.8 % to −2.1 %), so the downstream model and all reported results carry over unchanged.

| Event | Clusters (word → IDF) | Hybrid edges (word → IDF) | ARI | NMI |
|---|---|---|---:|---:|
| Charlie Hebdo | 13,880 → 13,912 | 4.49 M → 4.45 M | 0.966 | 0.987 |
| Ferguson | 10,377 → 10,468 | 1.39 M → 1.36 M | 0.926 | 0.986 |
| Germanwings | 1,270 → 1,263 | 0.50 M → 0.50 M | 0.976 | 0.985 |
| Ottawa | 2,840 → 2,859 | 3.93 M → 3.89 M | 0.973 | 0.979 |
| Sydney | 7,674 → 7,693 | 2.76 M → 2.74 M | 0.930 | 0.984 |

**Consequence.** The semantic graph is, in effect, a cosine-similarity graph, and the Markov clusters group tweets by meaning. Next directions for the semantic component are listed below.


---

# FUTURE WORK

1. **Leave-one-event-out evaluation of the Markov-clustering GAT and its ablations** (train on four events, test on the fifth). The TF-IDF baseline gives mean accuracy 0.724 / AUC 0.785 in this setting, so it is where cluster and window features have the most room to help.
2. **Early-detection experiments**: classify from truncated threads (first minutes/hours or first k replies), where propagation and cluster information is available before much text has accumulated.
3. **Claim-group-aware split**: group threads by near-duplicate source tweets (e.g. MiniLM cosine ≥ 0.85) so that the same claim never appears in both train and test, giving a stricter estimate than the random split.
4. **Using the clusters at claim level**: aggregate across threads that share a cluster, track cluster growth over successive windows, and evaluate cluster quality beyond cosine-to-centroid.
5. **Stronger text models for hard cases**: more fine-tuning seeds and epochs, longer inputs and per-event fine-tuning of BERT, aimed at Ferguson's rumour recall (0.65).
6. **Target-table protocol**: confirm which class is positive and which split protocol the target precision/recall/F1 columns use, and match it.
7. **Variance reduction**: multiple seeds for TF-IDF and BERT, and cross-validation over the split to tighten the per-event confidence intervals.
8. **Independent check of the Markov clustering** against a reference MCL implementation.
