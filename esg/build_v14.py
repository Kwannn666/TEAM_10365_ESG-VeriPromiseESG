"""V14 PROBE = V12 + KNN / near-duplicate LABEL-TRANSFER detector (no new models).
Retrieval: TF-IDF char_wb 3-5 grams cosine (best for literal near-duplicates; no
cached encoder embeddings exist). Base = V12 (evidence-No + promise-No cascade).

FOLD-SAFE: each labeled row retrieves neighbors ONLY from other folds (never its own
fold / its own gold). Flip only when the top-k neighbors UNANIMOUSLY hold a label that
differs from V12, the k-th neighbor similarity >= an OOF-chosen threshold, V12 is not
near-certain on that task, and the result stays hierarchy-consistent.

Flip types (priority): promise Yes->No cascade ; evidence Yes->No (quality=N/A) ;
timeline correction to a unanimous active-class neighbor label. Does NOT touch
Misleading / clarity Clear<->Not-Clear.

nested-CV over a config grid (types x k x sim-thr, including the V12 base = no flip).
Submit only if combined incremental OOF gain > +0.0005 and test flips not excessive.
Run: python -m esg.build_v14"""
import json
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.data_utils import ACTIVE_CLASSES, NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]
ACTIVE_TL = set(ACTIVE_CLASSES["verification_timeline"])
CONF_CAP = 0.90          # don't override V12 when it is near-certain (prob >= cap)
K_MAX = 5
K_GRID = [3, 5]
THR_GRID = [0.5, 0.6, 0.7, 0.8]
TYPE_SETS = [("promise",), ("evidence",), ("timeline",),
             ("promise", "evidence"), ("promise", "evidence", "timeline")]
TEST_FLIP_CAP = 60
BASE_KEY = ("base",)


def topk_fold_safe(Xa, Xb, fold_a, fold_b, K):
    """For each row of Xa, return (idx, sim) of its top-K neighbors in Xb, excluding
    neighbors in the same fold (fold_b == fold_a[i]); fold_a None => no fold mask (test)."""
    S = (Xa @ Xb.T).toarray().astype(np.float32)
    if fold_a is not None:
        same = fold_a[:, None] == fold_b[None, :]
        S[same] = -1.0
    order = np.argsort(-S, axis=1)[:, :K]
    sim = np.take_along_axis(S, order, axis=1)
    return order, sim


def flips(base_pred, nbr_idx, nbr_sim, L, conf, types, k, thr):
    out = base_pred.reset_index(drop=True).copy()
    prom = out["promise_status"].to_numpy().copy()
    evd = out["evidence_status"].to_numpy().copy()
    qual = out["evidence_quality"].to_numpy().copy()
    tl = out["verification_timeline"].to_numpy().copy()
    enc1, enc2, tlmax = conf
    cnt = {"promise": 0, "evidence": 0, "timeline": 0}
    for i in range(len(out)):
        if nbr_sim[i][k - 1] < thr:          # require all top-k to be near-duplicates
            continue
        nb = nbr_idx[i][:k]
        if "promise" in types and prom[i] == "Yes" and enc1[i] < CONF_CAP:
            if np.all(L["prom"][nb] == "No"):
                prom[i] = "No"; evd[i] = NA; qual[i] = NA; tl[i] = NA
                cnt["promise"] += 1
                continue
        if "evidence" in types and prom[i] == "Yes" and evd[i] == "Yes" and enc2[i] < CONF_CAP:
            if np.all(L["ev"][nb] == "No"):
                evd[i] = "No"; qual[i] = NA
                cnt["evidence"] += 1
        if "timeline" in types and prom[i] == "Yes":
            y0 = L["tl"][nb][0]
            if y0 in ACTIVE_TL and np.all(L["tl"][nb] == y0) and tl[i] != y0 and tlmax[i] < CONF_CAP:
                tl[i] = y0
                cnt["timeline"] += 1
    out["promise_status"] = prom; out["evidence_status"] = evd
    out["evidence_quality"] = qual; out["verification_timeline"] = tl
    return out, cnt


def nested(df, fold, preds, base_key):
    full = preds[base_key].copy()
    chosen = {}
    for f in sorted(set(fold)):
        tr = fold != f
        best = (weighted_score(df[tr], preds[base_key][tr], "with_na")[0], base_key)
        for g, pr in preds.items():
            if g == base_key:
                continue
            s = weighted_score(df[tr], pr[tr], "with_na")[0]
            if s > best[0] + 1e-9:
                best = (s, g)
        chosen[f] = best[1]
        idx = np.where(fold == f)[0]
        full.iloc[idx] = preds[best[1]].iloc[idx].values
    return full, chosen


def per_task(df, pred):
    return {t: task_f1(df[t], pred[t], t, "with_na") for t in TASKS}


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    N = len(df)
    P = parts(df, "oof")
    TP = parts(te, "te")
    fsc = feat_score(df["data"]); tfsc = feat_score(te["data"])

    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    v12_te = build_pred(te["id"], TP, tfsc, BASE_EV, BASE_PR)
    base_score = weighted_score(df, v12, "with_na")[0]
    print(f"V12 OOF base = {base_score:.5f}  (N labeled={N}, test={len(te)})")

    # TF-IDF char n-gram retrieval (fit on labeled+test text; unsupervised, no label leak)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    Xall = vec.fit_transform(list(df["data"]) + list(te["data"]))
    Xlab, Xte = Xall[:N], Xall[N:]
    idx_oof, sim_oof = topk_fold_safe(Xlab, Xlab, fold, fold, K_MAX)
    idx_te, sim_te = topk_fold_safe(Xte, Xlab, None, fold, K_MAX)
    dup = int((sim_oof[:, 0] >= 0.9).sum())
    print(f"near-dup OOF rows (top-1 sim>=0.90, cross-fold) = {dup}/{N}; "
          f"test top-1 sim>=0.90 = {int((sim_te[:,0]>=0.9).sum())}/{len(te)}")

    L = {"prom": df["promise_status"].to_numpy(), "ev": df["evidence_status"].to_numpy(),
         "tl": df["verification_timeline"].to_numpy()}
    conf_oof = (P[4], P[6], P[2].max(1))
    conf_te = (TP[4], TP[6], TP[2].max(1))

    # build OOF prediction for every config (fold-safe), nested-CV select
    preds = {BASE_KEY: v12}
    for types in TYPE_SETS:
        for k in K_GRID:
            for thr in THR_GRID:
                preds[(types, k, thr)] = flips(v12, idx_oof, sim_oof, L, conf_oof, types, k, thr)[0]

    # per-type standalone nested incremental
    print("\nper-type standalone nested-CV incremental over V12:")
    for types in TYPE_SETS:
        sub = {BASE_KEY: v12}
        for k in K_GRID:
            for thr in THR_GRID:
                sub[(types, k, thr)] = preds[(types, k, thr)]
        full_t, _ = nested(df, fold, sub, BASE_KEY)
        inc = weighted_score(df, full_t, "with_na")[0] - base_score
        n = int((full_t[TASKS].to_numpy() != v12[TASKS].to_numpy()).any(1).sum())
        print(f"  {'+'.join(types):28s} inc={inc:+.5f}  rows changed={n}")

    # combined full-grid nested-CV
    full, chosen = nested(df, fold, preds, BASE_KEY)
    inc = weighted_score(df, full, "with_na")[0] - base_score
    pt0, pt1 = per_task(df, v12), per_task(df, full)
    nrows = int((full[TASKS].to_numpy() != v12[TASKS].to_numpy()).any(1).sum())
    print(f"\n[COMBINED] chosen per fold = {[chosen[f] for f in sorted(chosen)]}")
    print(f"  nested-CV incremental over V12 = {inc:+.5f}  ({base_score:.5f} -> {base_score+inc:.5f})")
    print(f"  OOF rows changed vs V12 = {nrows}")
    for t in TASKS:
        print(f"    {t:24s} {pt0[t]:.4f} -> {pt1[t]:.4f}  ({pt1[t]-pt0[t]:+.4f})")

    if inc <= 0.0005:
        print(f"\n-> incremental {inc:+.5f} <= +0.0005. Do NOT submit V14; V12 stays final.")
        return

    # deploy config = most-chosen non-base across folds (conservative tie -> simplest)
    cnt = Counter(g for g in chosen.values() if g != BASE_KEY)
    if not cnt:
        print("\n-> nested chose base every fold; nothing to deploy. V12 stays final.")
        return
    (types, k, thr), _ = cnt.most_common(1)[0]
    print(f"\n-> deploy config: types={types} k={k} thr={thr}")

    sub, ccnt = flips(v12_te, idx_te, sim_te, L, conf_te, types, k, thr)
    sub = sub.reset_index(drop=True)
    n_te = int((sub[TASKS].to_numpy() != v12_te[TASKS].to_numpy()).any(1).sum())
    print(f"test flips by type = {ccnt}; total test rows changed = {n_te} (cap {TEST_FLIP_CAP})")
    if n_te > TEST_FLIP_CAP:
        print(f"-> too many test flips; NOT submitting. V12 stays final.")
        return

    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in TASKS:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v14_knn.csv")


if __name__ == "__main__":
    main()
