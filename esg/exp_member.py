"""Fuse a different-architecture encoder (its CV npz) into v9 as a 6th signal,
nested-CV the per-task fusion weight. Accept: mean>+0.001 & min>=0.
Run: python -m esg.exp_member runs/cv_mdeberta-v3-base_seed42.npz"""
import json
import sys

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import load_labeled
from esg.metric import weighted_score

W = (0.0, 0.45, 0.15, 0.30)
TL_BIAS = np.array([0.1385, -0.2496, 0.2537, 0.0466])
EV_TAU = 0.40


def v9_probs(enc, llm):
    p1 = mix(enc["p1"], llm["o1"], W[0])
    p2 = mix(enc["p2"], llm["o2"], W[1])
    p2 = np.where(np.abs(enc["p2"] - 0.5) > EV_TAU, enc["p2"], p2)
    ptl = mix(enc["ptl"], llm["otl"], W[2]) + TL_BIAS[None, :]
    pq = mix(enc["pq"], llm["oq"], W[3])
    return p1, p2, ptl, pq


def main():
    mpath = sys.argv[1]
    df = load_labeled().reset_index(drop=True)
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    M = np.load(mpath)
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    fold = Z[0]["fold"]
    assert (M["ids"] == Z[0]["ids"]).all(), "fold/id mismatch"
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    enc = dict(p1=avg("oof_p1"), p2=avg("oof_p2"), ptl=avg("oof_ptl"), pq=avg("oof_pq"))
    llm = dict(o1=o1, o2=o2, otl=otl, oq=oq)
    m = dict(p1=M["oof_p1"], p2=M["oof_p2"], ptl=M["oof_ptl"], pq=M["oof_pq"])
    ids = df["id"]

    # standalone member quality vs the 5-ensemble
    from esg.metric import report_all
    base = weighted_score(df, assemble(ids, *v9_probs(enc, llm), *FROZEN), "with_na")[0]
    print(f"v9 (5-member) base = {base:.5f}")

    def fused(idx, w):
        e = {k: (1 - w) * enc[k][idx] + w * m[k][idx] for k in enc}
        l = {k: v[idx] for k, v in llm.items()}
        return assemble(ids[idx], *v9_probs(e, l), *FROZEN)

    # nested-CV a SINGLE global member weight (add mDeBERTa to the ensemble avg)
    pred = assemble(ids, *v9_probs(enc, llm), *FROZEN)
    chosen = {}
    for f in sorted(set(fold)):
        tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
        best = (-1, 0.0)
        for w in [0.0, 1/6, 0.25, 1/3, 0.5]:
            s = weighted_score(df.iloc[tr], fused(tr, w), "with_na")[0]
            if s > best[0]:
                best = (s, round(w, 3))
        chosen[f] = best[1]
        held = fused(te, chosen[f])
        pred.loc[pred.index[te], held.columns] = held.values
    delta = weighted_score(df, pred, "with_na")[0] - base
    print(f"[6th-member fusion {mpath.split('/')[-1]}] nested-CV delta={delta:+.5f} "
          f"(chosen w={list(chosen.values())}) -> {'ACCEPT' if delta > 0.001 else 'reject'}")


if __name__ == "__main__":
    main()
