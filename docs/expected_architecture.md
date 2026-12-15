# Expected architecture (target design)

The method the project is meant to demonstrate, and what is still needed to show it is valid.
`architecture.md` describes what exists today; this file describes the intended end state.

## Intended method

```
PHEME threads
   -> time windows (per event, length chosen on validation)
   -> propagation graph per window (reply edges)
   -> semantic graph per window (sentence embedding similarity > 0.4, hybrid with Jaccard)
   -> Markov clustering of the semantic graph (topic / claim clusters)
   -> combined graph: tweets + reply edges + cluster nodes (+ window nodes)
   -> GAT
   -> sigmoid -> P(rumour) per thread
```

Expected property: clusters group tweets that discuss the same claim, so the GAT can use
cross-thread, time-local evidence that a single reply tree does not contain.

## What the final system should show

| Requirement | Status |
|---|---|
| End-to-end pipeline reproducible from raw PHEME with the scripts in this repo | Done |
| Per-event windows, hybrid graph, MCL, GAT | Done (random split) |
| Evaluation that does not leak near-duplicate claims | **Expected, not done**: group-aware split by claim cluster |
| Generalisation to an unseen event | **Expected, not done for the GAT**: leave-one-event-out for the GAT and its ablations |
| Early detection | **Expected, not done**: truncate threads by time or reply count and report metrics vs. cutoff |
| Ablations showing the graph helps | **Expected**: no clusters / no windows / propagation only / source-text only, all under the splits above |
| Semantic similarity that adds information | **Expected**: either a better lexical term than Jaccard or report the graph as cosine-only |
| Inductive cluster features | **Optional**: build clusters without val/test text, to remove transductive leakage |

## Target evaluation protocol

1. Random stratified split (kept for comparison with prior work).
2. Claim-group-aware split.
3. Leave-one-event-out over the 5 events.
4. Early-detection curves.

Report accuracy, AUC, and F1 for both classes with bootstrap 95% CIs, per event and pooled.

## Reference targets (per event, accuracy / AUC)

Charlie 0.923 / 0.962, Ferguson 0.860 / 0.903, Germanwings 0.894 / 0.827, Ottawa 0.876 / 0.846, Sydney 0.829 / 0.858.
Current: 0.904/0.957, 0.831/0.902, 0.942/0.992, 0.858/0.945, 0.864/0.925 (random split; all targets lie inside our 95% CIs).
The target table's precision/recall/F1 protocol is unconfirmed.

## Out of scope

LLM-VN (virtual-node edge prediction with an LLM, arXiv:2602.13279): shelved.
