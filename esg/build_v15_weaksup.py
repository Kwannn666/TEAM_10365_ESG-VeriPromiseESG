"""V15 PROBE = WEAK SUPERVISION label model (cheap-first, no training, no API).
Treat our cached predictors as labeling functions and combine them with a fold-safe
Dawid-Skene / Naive-Bayes label model. Base sources = V12 (our best: encoder+Sonnet
+detectors) PLUS the two sources V12 never used: Haiku (diverse LLM) and hunter
(Opus Misleading-detector). Sonnet is already inside V12 so it is NOT re-added.

FOLD-SAFE: per held-out fold, each source's per-class reliability P(vote|true) and the
class prior are estimated ONLY on the other folds' gold; held-out rows are predicted
from those. Cascade hierarchy enforced (promise->evidence->quality, timeline).

Cheap falsification test: if a label model over all cached sources can't beat the
hand-tuned V12 by >+0.0005 OOF, the weak-supervision premise (sources denoise each
other beyond V12) is dead for this data -> the expensive synthetic-data + retrain
route is even less promising. Run: python -m esg.build_v15_weaksup"""
import json
from collections import defaultdict

import numpy as np

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.cascade import QUALITY_CLASSES, TIMELINE_CLASSES
from esg.data_utils import NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]
CLASSES = {"promise_status": ["Yes", "No"], "evidence_status": ["Yes", "No"],
           "evidence_quality": QUALITY_CLASSES, "verification_timeline": TIMELINE_CLASSES}
ABS = "ABS"
ALPHA = 1.0  # Laplace smoothing


def load_src(path, key_quality=False):
    rows = json.load(open(f"runs/{path}", encoding="utf-8"))
    if key_quality:  # hunter: only a quality vote
        return {str(r["id"]): {"evidence_quality": r.get("quality") or ABS} for r in rows}
    return {str(r["id"]): r for r in rows}


def votes_for(task, ids, v12, sonnet, haiku, hunter):
    """Return dict source_name -> array of vote labels (ABS if missing/N-A)."""
    out = {}
    out["v12"] = v12[task].to_numpy().astype(str)
    def pull(src):
        a = []
        for rid in ids:
            r = src.get(str(rid), {})
            val = r.get(task)
            a.append(val if val in CLASSES[task] else ABS)
        return np.array(a)
    out["haiku"] = pull(haiku)
    if task == "evidence_quality":
        out["hunter"] = pull(hunter)
    return out


def fit_nb(classes, votes, y, mask):
    prior = {c: ALPHA for c in classes}
    for c in y[mask]:
        prior[c] = prior.get(c, 0) + 1
    tot = sum(prior.values())
    logp = {c: np.log(prior[c] / tot) for c in classes}
    lik = {}  # src -> class -> vote -> logprob
    for s, vv in votes.items():
        vocab = list(set(vv[mask]) | set(classes) | {ABS})
        lik[s] = {}
        for c in classes:
            cnt = {v: ALPHA for v in vocab}
            sel = mask & (y == c)
            for v in vv[sel]:
                cnt[v] = cnt.get(v, 0) + 1
            t = sum(cnt.values())
            lik[s][c] = defaultdict(lambda t=t: np.log(ALPHA / t),
                                    {v: np.log(n / t) for v, n in cnt.items()})
    return logp, lik


def predict_nb(classes, votes, logp, lik, rows):
    pred = np.empty(len(next(iter(votes.values()))), dtype=object)
    for i in rows:
        best, bc = -1e18, classes[0]
        for c in classes:
            sc = logp[c] + sum(lik[s][c][votes[s][i]] for s in votes)
            if sc > best:
                best, bc = sc, c
        pred[i] = bc
    return pred


def nb_cascade(df, fold, ids, v12, srcs, train_mask_fn, active_pred):
    """One fold-safe pass: returns a full prediction DataFrame (cascaded)."""
    out = v12.copy()
    P = out["promise_status"].to_numpy().copy()
    E = out["evidence_status"].to_numpy().copy()
    Q = out["evidence_quality"].to_numpy().copy()
    T = out["verification_timeline"].to_numpy().copy()
    gold = {t: df[t].to_numpy() for t in TASKS}

    for f in sorted(set(fold)):
        tr, teidx = fold != f, np.where(fold == f)[0]
        # promise (always active)
        vp = srcs["promise_status"]
        lp, lk = fit_nb(CLASSES["promise_status"], vp, gold["promise_status"], tr)
        pp = predict_nb(CLASSES["promise_status"], vp, lp, lk, teidx)
        for i in teidx:
            P[i] = pp[i]
        # evidence (active: promise Yes)
        ve = srcs["evidence_status"]
        m = tr & (gold["promise_status"] == "Yes")
        lp, lk = fit_nb(CLASSES["evidence_status"], ve, gold["evidence_status"], m)
        act = [i for i in teidx if P[i] == "Yes"]
        pe = predict_nb(CLASSES["evidence_status"], ve, lp, lk, act)
        for i in teidx:
            E[i] = pe[i] if P[i] == "Yes" else NA
        # quality (active: evidence Yes)
        vq = srcs["evidence_quality"]
        m = tr & (gold["evidence_status"] == "Yes")
        lp, lk = fit_nb(CLASSES["evidence_quality"], vq, gold["evidence_quality"], m)
        act = [i for i in teidx if E[i] == "Yes"]
        pq = predict_nb(CLASSES["evidence_quality"], vq, lp, lk, act)
        for i in teidx:
            Q[i] = pq[i] if E[i] == "Yes" else NA
        # timeline (active: promise Yes)
        vt = srcs["verification_timeline"]
        m = tr & (gold["promise_status"] == "Yes")
        lp, lk = fit_nb(CLASSES["verification_timeline"], vt, gold["verification_timeline"], m)
        act = [i for i in teidx if P[i] == "Yes"]
        pt = predict_nb(CLASSES["verification_timeline"], vt, lp, lk, act)
        for i in teidx:
            T[i] = pt[i] if P[i] == "Yes" else NA

    out["promise_status"], out["evidence_status"] = P, E
    out["evidence_quality"], out["verification_timeline"] = Q, T
    return out


def main():
    df = load_labeled().reset_index(drop=True)
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof")
    fsc = feat_score(df["data"])
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    base = weighted_score(df, v12, "with_na")[0]
    print(f"V12 OOF base = {base:.5f}")

    sonnet = load_src("llm_fewshot_oof_sonnet.json")
    haiku = load_src("llm_fewshot_oof_haiku.json")
    hunter = load_src("hunter_oof.json", key_quality=True)
    ids = df["id"].tolist()
    srcs = {t: votes_for(t, ids, v12, sonnet, haiku, hunter) for t in TASKS}
    print("sources per task:", {t: list(srcs[t].keys()) for t in TASKS})

    full = nb_cascade(df, fold, ids, v12, srcs, None, None)
    sc = weighted_score(df, full, "with_na")[0]
    print(f"\nweak-sup label model OOF = {sc:.5f}   incremental over V12 = {sc-base:+.5f}")
    for t in TASKS:
        a = task_f1(df[t], v12[t], t, "with_na")
        b = task_f1(df[t], full[t], t, "with_na")
        print(f"  {t:24s} {a:.4f} -> {b:.4f}  ({b-a:+.4f})")
    # Misleading recovery (the clarity bottleneck)
    g = df["evidence_quality"].to_numpy()
    pm = full["evidence_quality"].to_numpy()
    nmis_gold = int((g == "Misleading").sum())
    nmis_pred = int((pm == "Misleading").sum())
    nmis_hit = int(((pm == "Misleading") & (g == "Misleading")).sum())
    print(f"  Misleading: gold={nmis_gold} predicted={nmis_pred} correct={nmis_hit}")
    nrows = int((full[TASKS].to_numpy() != v12[TASKS].to_numpy()).any(1).sum())
    print(f"  rows changed vs V12 = {nrows}")

    if sc - base <= 0.0005:
        print(f"\n-> incremental {sc-base:+.5f} <= +0.0005. Weak supervision FALSIFIED cheaply; V12 stays final.")
        return

    print("\n-> PASSES. Building test submission (NB fit on ALL labeled folds).")
    te = load_split("test")
    TP = parts(te, "te")
    v12_te = build_pred(te["id"], TP, feat_score(te["data"]), BASE_EV, BASE_PR)
    s_t = load_src("llm_fewshot_test_sonnet.json")
    h_t = load_src("llm_fewshot_test_haiku.json")
    hu_t = load_src("hunter_test.json", key_quality=True)
    tids = te["id"].tolist()
    srcs_te = {t: votes_for(t, tids, v12_te, s_t, h_t, hu_t) for t in TASKS}
    # fit on all labeled, predict all test
    gold = {t: df[t].to_numpy() for t in TASKS}
    sub = v12_te.copy()
    Pp = sub["promise_status"].to_numpy().copy(); Ee = sub["evidence_status"].to_numpy().copy()
    Qq = sub["evidence_quality"].to_numpy().copy(); Tt = sub["verification_timeline"].to_numpy().copy()
    allidx = np.arange(len(df))
    teidx = np.arange(len(te))
    lp, lk = fit_nb(CLASSES["promise_status"], srcs["promise_status"], gold["promise_status"], np.ones(len(df), bool))
    Pp[:] = predict_nb(CLASSES["promise_status"], srcs_te["promise_status"], lp, lk, teidx)
    m = gold["promise_status"] == "Yes"
    lp, lk = fit_nb(CLASSES["evidence_status"], srcs["evidence_status"], gold["evidence_status"], m)
    pe = predict_nb(CLASSES["evidence_status"], srcs_te["evidence_status"], lp, lk, [i for i in teidx if Pp[i] == "Yes"])
    Ee = np.where(Pp == "Yes", pe, NA)
    m = gold["evidence_status"] == "Yes"
    lp, lk = fit_nb(CLASSES["evidence_quality"], srcs["evidence_quality"], gold["evidence_quality"], m)
    pq = predict_nb(CLASSES["evidence_quality"], srcs_te["evidence_quality"], lp, lk, [i for i in teidx if Ee[i] == "Yes"])
    Qq = np.where(Ee == "Yes", pq, NA)
    m = gold["promise_status"] == "Yes"
    lp, lk = fit_nb(CLASSES["verification_timeline"], srcs["verification_timeline"], gold["verification_timeline"], m)
    pt = predict_nb(CLASSES["verification_timeline"], srcs_te["verification_timeline"], lp, lk, [i for i in teidx if Pp[i] == "Yes"])
    Tt = np.where(Pp == "Yes", pt, NA)
    sub["promise_status"], sub["evidence_status"] = Pp, Ee
    sub["evidence_quality"], sub["verification_timeline"] = Qq, Tt
    sub = sub.reset_index(drop=True)
    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in TASKS:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v15_weaksup.csv")


if __name__ == "__main__":
    main()
