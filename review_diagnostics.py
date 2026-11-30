import re, sys, numpy as np, pandas as pd, scipy.sparse as sp_
sys.path.insert(0, "D:/Research")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from rumour_common import get_splits, best_threshold
import evaluate_per_event as E
URL, MEN = re.compile(r"https?://\S+|www\.\S+"), re.compile(r"@\w+")
clean = lambda t: MEN.sub("@user", URL.sub("http", (t or "").lower()))
sp = get_splits()
tw = pd.read_parquet("pheme-dataframes/tweets.parquet", columns=["event","thread_id","tweet_type","text","hours_since_event_start"])
emb = np.load("pheme-embeddings/minilm_l6_v2.npy").astype(np.float32)
g = pd.Series(np.arange(len(tw))).groupby([tw.event.values, tw.thread_id.values]).indices
isrc = tw.tweet_type.values == "source"; txt = tw.text.values
src_row, src_t, rep_t = [], [], []
for ev, th in zip(sp.event, sp.thread_id):
    r = g[(ev, th)]; s = r[isrc[r]]; s = s[0] if len(s) else r[0]
    src_row.append(s); src_t.append(clean(txt[s])); rep_t.append(" ".join(clean(txt[x]) for x in r[~isrc[r]][:10]))
src_row = np.array(src_row); S = emb[src_row]; y = sp.y.values
tr, va, te = [(sp.split == s).values for s in ("train", "val", "test")]

print("=== D1. near-duplicate / topic leakage in the random split ===")
sim = S[te] @ S[tr].T; nn = sim.argmax(1); nns = sim.max(1)
print("1-NN on source embedding (nearest TRAIN thread's label): test acc %.3f" % (y[tr][nn] == y[te]).mean(),
      "| rumour class F1 %.3f" % f1_score(y[te], y[tr][nn]))
for lo, hi in [(0.95, 1.01), (0.85, 0.95), (0.7, 0.85), (0, 0.7)]:
    m = (nns >= lo) & (nns < hi); print(f"  nearest-train-source cosine in [{lo},{hi}): {m.mean():.1%} of test threads, 1-NN acc {(y[tr][nn][m]==y[te][m]).mean():.3f}" if m.any() else "")
val_, test_, _ = E.blend(["ft_bert", "tfidf_lr_C4", "v1_gfbert", "pe_*"]); thr = best_threshold(val_.y.values, val_.prob.values)
t = test_.copy(); t["nn"] = pd.Series(nns, index=sp[te].thread_id.values).reindex(t.thread_id.values).values
t["ok"] = ((t.prob >= thr).astype(int) == t.y)
print("  final blend accuracy by nearest-train-source similarity:")
for lo, hi in [(0.9, 1.01), (0.8, 0.9), (0.0, 0.8)]:
    m = (t.nn >= lo) & (t.nn < hi); print(f"   [{lo},{hi}) n={m.sum():3d} acc {t.ok[m].mean():.3f}")

print("\n=== D2. leave-one-event-out (train on 4 events, test on the 5th) vs random split, TF-IDF LR ===")
rows = []
for ev in E.EVENTS:
    te_m = (sp.event == ev).values; tr_m = ~te_m
    v1 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(np.array(src_t)[tr_m])
    v2 = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(np.array(rep_t)[tr_m])
    X = sp_.hstack([v1.transform(src_t), v2.transform(rep_t)]).tocsr()
    clf = LogisticRegression(C=4, max_iter=3000, class_weight="balanced").fit(X[tr_m], y[tr_m])
    p = clf.predict_proba(X[te_m])[:, 1]
    # random-split reference for the same model family on this event's test threads
    ref = E.load("tfidf_lr_C4", "")[0]; ref = ref[ref.event == ev]
    rows.append({"held-out event": ev, "n": int(te_m.sum()), "LOEO acc": ((p >= .5) == y[te_m]).mean(), "LOEO AUC": roc_auc_score(y[te_m], p),
                 "LOEO F1 rumour": f1_score(y[te_m], p >= .5), "random-split acc (same model)": ((ref.prob >= .5) == ref.y).mean(), "random-split AUC": roc_auc_score(ref.y, ref.prob)})
d = pd.DataFrame(rows); pd.set_option("display.width", 220); print(d.round(3).to_string(index=False))
print("mean LOEO acc %.3f, AUC %.3f" % (d["LOEO acc"].mean(), d["LOEO AUC"].mean()))

print("\n=== D3. does the text model need late replies? (source-only vs + replies, random split, TF-IDF LR) ===")
for name, feats in [("source only", [src_t]), ("source + replies", [src_t, rep_t])]:
    mats = [TfidfVectorizer(ngram_range=(1, 2), min_df=2 if i == 0 else 3, sublinear_tf=True).fit(np.array(f)[tr]).transform(f) for i, f in enumerate(feats)]
    X = sp_.hstack(mats).tocsr(); clf = LogisticRegression(C=4, max_iter=3000, class_weight="balanced").fit(X[tr], y[tr])
    pt = clf.predict_proba(X[te])[:, 1]; print(f"  {name:18} test acc {((pt>=.5)==y[te]).mean():.3f}  AUC {roc_auc_score(y[te], pt):.3f}")
