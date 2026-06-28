"""Untested free lever: timeline trust-gate (the robust analog of the evidence
gate that worked). Where the encoder is confident on its top timeline class
(max prob > tau), use pure encoder timeline; else use the v10 mix. nested-CV on
top of v10 (Sonnet few-shot + evidence gate, NO bias). Run: python -m esg.exp_tl_gate"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import load_labeled
from esg.metric import weighted_score

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40


def main():
    df = load_labeled().reset_index(drop=True)
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    fold = Z[0]["fold"]
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    ids = df["id"]
    enc_ptl = avg("oof_ptl")
    enc_p2 = avg("oof_p2")

    def v10_base():
        p1 = mix(avg("oof_p1"), o1, W[0])
        p2 = np.where(np.abs(enc_p2 - 0.5) > EV_TAU, enc_p2, mix(enc_p2, o2, W[1]))
        ptl = mix(enc_ptl, otl, W[2])
        pq = mix(avg("oof_pq"), oq, W[3])
        return p1, p2, ptl, pq

    p1, p2, ptl0, pq = v10_base()
    base = weighted_score(df, assemble(ids, p1, p2, ptl0, pq, *FROZEN), "with_na")[0]
    print(f"v10 base = {base:.5f}")

    # timeline gate: where encoder top-prob > tau, use pure encoder timeline
    enc_tl_norm = enc_ptl / enc_ptl.sum(1, keepdims=True)
    conf = enc_tl_norm.max(1)
    pred = assemble(ids, p1, p2, ptl0, pq, *FROZEN)
    chosen = {}
    for f in sorted(set(fold)):
        tr = fold != f; te = fold == f
        best = (-1, None)
        for tau in [0.5, 0.6, 0.7, 0.8, 0.9, 1.01]:  # 1.01 = never gate (==base)
            g = conf[tr] > tau
            ptl_g = np.where(g[:, None], enc_tl_norm[tr], ptl0[tr])
            s = weighted_score(df[tr], assemble(ids[tr], p1[tr], p2[tr], ptl_g, pq[tr], *FROZEN), "with_na")[0]
            if s > best[0]:
                best = (s, tau)
        chosen[f] = best[1]
        g = conf[te] > chosen[f]
        ptl_g = np.where(g[:, None], enc_tl_norm[te], ptl0[te])
        held = assemble(ids[te], p1[te], p2[te], ptl_g, pq[te], *FROZEN)
        pred.loc[pred.index[te], held.columns] = held.values
    delta = weighted_score(df, pred, "with_na")[0] - base
    print(f"[timeline trust-gate] nested-CV delta={delta:+.5f} (chosen tau={list(chosen.values())}) "
          f"-> {'ACCEPT' if delta > 0.001 else 'reject'}")


if __name__ == "__main__":
    main()
