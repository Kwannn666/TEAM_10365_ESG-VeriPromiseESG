"""Decide the Misleading-hunter probe with discipline: reconstruct v5 OOF
predictions, flip top-k hunter candidates to Misleading, measure with_na total.
Find whether ANY k beats baseline, and by how much. Run: python -m esg.eval_hunter_flip"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import load_labeled
from esg.metric import weighted_score

W = (0.0, 0.0, 0.15, 0.3)  # v5 few-shot mix weights


def main():
    df = load_labeled()
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]

    def avg(k):
        return np.mean([z[k] for z in Z], axis=0)

    oof_llm = json.loads(open("runs/llm_fewshot_oof_haiku.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof_llm, df["id"].tolist())
    pred = assemble(df["id"],
                    mix(avg("oof_p1"), o1, W[0]), mix(avg("oof_p2"), o2, W[1]),
                    mix(avg("oof_ptl"), otl, W[2]), mix(avg("oof_pq"), oq, W[3]),
                    *FROZEN).reset_index(drop=True)
    base, _ = weighted_score(df, pred, "with_na")

    hunter = json.loads(open("runs/hunter_oof.json", encoding="utf-8").read())
    # filter parser overflow: keep confidence in [0,100]
    cand = [(r["id"], r["misleading_confidence"]) for r in hunter
            if 0 <= r.get("misleading_confidence", -1) <= 100]
    cand.sort(key=lambda x: -x[1])
    id2pos = {str(rid): i for i, rid in enumerate(pred["id"])}
    truth = dict(zip(df["id"].astype(str), df["evidence_quality"]))

    print(f"baseline OOF(with_na) = {base:.5f}")
    print(f"{'k':>3} {'min_conf':>8} {'total':>9} {'delta':>9}  precision(real Misleading in flipped)")
    best = (base, 0)
    for k in [1, 2, 3, 4, 5, 8, 12, 20, 40, 71]:
        flip = pred.copy()
        flipped_ids = [rid for rid, _ in cand[:k]]
        n_real = sum(truth.get(rid) == "Misleading" for rid in flipped_ids)
        for rid in flipped_ids:
            if rid in id2pos:
                flip.iloc[id2pos[rid], flip.columns.get_loc("evidence_quality")] = "Misleading"
        tot, _ = weighted_score(df, flip, "with_na")
        if tot > best[0]:
            best = (tot, k)
        min_conf = cand[k - 1][1] if k <= len(cand) else 0
        print(f"{k:>3} {min_conf:>8} {tot:>9.5f} {tot - base:>+9.5f}  {n_real}/{k}")
    print(f"\nbest: k={best[1]} total={best[0]:.5f} delta={best[0] - base:+.5f}")
    if best[1] > 0:
        print(f"PROBE WORTH IT: flip top-{best[1]} hunter candidates")
    else:
        print("PROBE NET-NEGATIVE on OOF: do NOT flip; save the submission")


if __name__ == "__main__":
    main()
