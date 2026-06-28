"""Nested-CV adjudication of GPT's remaining low-risk levers, on top of the v8
baseline (v7 + fixed bagged timeline bias). Accept criterion: 5-seed nested-CV
mean > +0.001 AND min >= 0. Run: python -m esg.exp_levers"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import load_labeled
from esg.metric import weighted_score

W = (0.0, 0.45, 0.15, 0.30)
TL_BIAS = np.array([0.1385, -0.2496, 0.2537, 0.0466])  # validated bagged v8 bias
SEEDS = [0, 1, 2, 7, 13]


def load():
    df = load_labeled().reset_index(drop=True)
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    # raw encoder + raw LLM kept separate so we can re-mix per lever
    enc = dict(p1=avg("oof_p1"), p2=avg("oof_p2"), ptl=avg("oof_ptl"), pq=avg("oof_pq"))
    llm = dict(o1=o1, o2=o2, otl=otl, oq=oq)
    return df, enc, llm, Z[0]["fold"]


def base_probs(enc, llm, w2):
    p1 = mix(enc["p1"], llm["o1"], W[0])
    p2 = mix(enc["p2"], llm["o2"], w2)
    ptl = mix(enc["ptl"], llm["otl"], W[2]) + TL_BIAS[None, :]
    pq = mix(enc["pq"], llm["oq"], W[3])
    return p1, p2, ptl, pq


def score(df, ids, p1, p2, ptl, pq):
    return weighted_score(df, assemble(ids, p1, p2, ptl, pq, *FROZEN), "with_na")[0]


def nested(df, enc, llm, fold, fit_fn, apply_fn):
    """fit_fn(train_df, train_idx)->params ; apply_fn(idx, params)->(p1,p2,ptl,pq)."""
    deltas = []
    ids = df["id"]
    base = score(df, ids, *base_probs(enc, llm, W[1]))
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        pred_parts = {}
        for f in sorted(set(fold)):
            tr = fold != f; te = fold == f
            params = fit_fn(df[tr], tr, rng)
            pred_parts[f] = (te, apply_fn(te, params))
        # assemble held-out predictions task-by-task
        p1 = np.zeros(len(df)); p2 = np.zeros(len(df))
        ptl = np.zeros((len(df), 4)); pq = np.zeros((len(df), 2))
        for f, (te, (a, b, c, d)) in pred_parts.items():
            p1[te] = a[te]; p2[te] = b[te]; ptl[te] = c[te]; pq[te] = d[te]
        deltas.append(score(df, ids, p1, p2, ptl, pq) - base)
    d = np.array(deltas)
    return base, d


def report(name, base, d):
    ok = d.mean() > 0.001 and d.min() >= 0
    print(f"[{name}] base={base:.5f} nested-CV mean={d.mean():+.5f} std={d.std():.5f} "
          f"min={d.min():+.5f} max={d.max():+.5f} -> {'ACCEPT' if ok else 'reject'}")
    return ok


def main():
    df, enc, llm, fold = load()
    ids = df["id"]

    # ---- Lever 1: evidence weight micro-tune (fit best w2 on train, apply held) ----
    GRID = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]

    def fit_w2(tr_df, tr, rng):
        best = (-1, 0.45)
        for w2 in GRID:
            s = score(tr_df, ids[tr], *base_probs({k: v[tr] for k, v in enc.items()},
                                                  {k: v[tr] for k, v in llm.items()}, w2))
            if s > best[0]:
                best = (s, w2)
        return best[1]

    def apply_w2(te, w2):
        return base_probs(enc, llm, w2)
    report("evidence-weight", *nested(df, enc, llm, fold, fit_w2, apply_w2))
    chosen = [fit_w2(df[fold != f], fold != f, None) for f in sorted(set(fold))]
    print(f"   (per-fold chosen w2: {chosen})")

    # ---- Lever 2: LLM trust gate on evidence (skip LLM where encoder is confident) ----
    def fit_gate(tr_df, tr, rng):
        best = (-1, 1.0)  # tau=1.0 => never skip (== baseline)
        for tau in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
            p1, p2b, ptl, pq = base_probs({k: v[tr] for k, v in enc.items()},
                                          {k: v[tr] for k, v in llm.items()}, W[1])
            conf = np.abs(enc["p2"][tr] - 0.5) > tau
            p2g = np.where(conf, enc["p2"][tr], p2b)
            s = score(tr_df, ids[tr], p1, p2g, ptl, pq)
            if s > best[0]:
                best = (s, tau)
        return best[1]

    def apply_gate(te, tau):
        p1, p2b, ptl, pq = base_probs(enc, llm, W[1])
        conf = np.abs(enc["p2"] - 0.5) > tau
        p2g = np.where(conf, enc["p2"], p2b)
        return p1, p2g, ptl, pq
    report("evidence-trust-gate", *nested(df, enc, llm, fold, fit_gate, apply_gate))

    # ---- Lever 3: clarity threshold (t3) micro-bias — expected threshold-overfit ----
    def fit_t3(tr_df, tr, rng):
        best = (-1, FROZEN[2])
        p1, p2, ptl, pq = base_probs({k: v[tr] for k, v in enc.items()},
                                     {k: v[tr] for k, v in llm.items()}, W[1])
        for t3 in np.arange(0.2, 0.55, 0.025):
            s = weighted_score(tr_df, assemble(ids[tr], p1, p2, ptl, pq, FROZEN[0], FROZEN[1], float(t3)), "with_na")[0]
            if s > best[0]:
                best = (s, float(t3))
        return best[1]

    def apply_t3(te, t3):
        p1, p2, ptl, pq = base_probs(enc, llm, W[1])
        # encode t3 via a tiny shift on pq channel: emulate threshold by re-scoring in nested()
        return p1, p2, ptl, pq  # placeholder; t3 handled below
    # t3 needs threshold not prob — do a dedicated nested loop
    base = score(df, ids, *base_probs(enc, llm, W[1]))
    deltas = []
    for seed in SEEDS:
        t3s = {f: fit_t3(df[fold != f], fold != f, None) for f in sorted(set(fold))}
        p1, p2, ptl, pq = base_probs(enc, llm, W[1])
        from esg.metric import TASKS
        pred = assemble(ids, p1, p2, ptl, pq, *FROZEN)
        for f in sorted(set(fold)):
            te = fold == f
            held = assemble(ids[te], p1[te], p2[te], ptl[te], pq[te], FROZEN[0], FROZEN[1], t3s[f])
            pred.loc[pred.index[te], held.columns] = held.values
        deltas.append(weighted_score(df, pred, "with_na")[0] - base)
    report("clarity-threshold(t3)", base, np.array(deltas))


if __name__ == "__main__":
    main()
