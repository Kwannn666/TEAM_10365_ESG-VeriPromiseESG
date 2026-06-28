"""Build v9: v8 (v7 + bagged timeline class-bias) + evidence trust-gate.
Gate: where the encoder is confident on evidence (|p2_enc-0.5|>tau), use the
pure encoder prob (skip the LLM); else use the v7 mix. tau is fitted per-fold
on OOF and bagged. Run: python -m esg.build_v9_gate"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import SUB_DIR, load_labeled, load_split, write_submission
from esg.make_submission import norm_text
from esg.metric import report_all, weighted_score

W = (0.0, 0.45, 0.15, 0.30)
TL_BIAS = np.array([0.1385, -0.2496, 0.2537, 0.0466])
TAUS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    fold = Z[0]["fold"]
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    tst = json.loads(open("runs/llm_fewshot_test_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    t1, t2, ttl, tq = llm_arrays(tst, te["id"].tolist())

    enc_p2 = avg("oof_p2"); te_enc_p2 = avg("te_p2")

    def oof_probs(w2_mix):
        p1 = mix(avg("oof_p1"), o1, W[0]); p2 = mix(enc_p2, o2, w2_mix)
        ptl = mix(avg("oof_ptl"), otl, W[2]) + TL_BIAS[None, :]; pq = mix(avg("oof_pq"), oq, W[3])
        return p1, p2, ptl, pq

    def gated_p2(enc, mixed, tau):
        return np.where(np.abs(enc - 0.5) > tau, enc, mixed)

    # fit tau per fold on OOF, bag
    ids = df["id"]
    p1o, p2o, ptlo, pqo = oof_probs(W[1])
    chosen = []
    for f in sorted(set(fold)):
        tr = fold != f
        best = (-1, 1.0)
        for tau in TAUS:
            p2g = gated_p2(enc_p2[tr], p2o[tr], tau)
            s = weighted_score(df[tr], assemble(ids[tr], p1o[tr], p2g, ptlo[tr], pqo[tr], *FROZEN), "with_na")[0]
            if s > best[0]:
                best = (s, tau)
        chosen.append(best[1])
    tau = float(np.mean(chosen))
    print(f"per-fold tau={chosen} -> bagged tau={tau:.3f}", flush=True)

    pred_oof = assemble(ids, p1o, gated_p2(enc_p2, p2o, tau), ptlo, pqo, *FROZEN)
    report_all(df, pred_oof, "v9 OOF (v8 + evidence trust-gate)")

    tp1 = mix(avg("te_p1"), t1, W[0]); tp2 = mix(te_enc_p2, t2, W[1])
    tptl = mix(avg("te_ptl"), ttl, W[2]) + TL_BIAS[None, :]; tpq = mix(avg("te_pq"), tq, W[3])
    sub = assemble(te["id"], tp1, gated_p2(te_enc_p2, tp2, tau), tptl, tpq, *FROZEN).reset_index(drop=True)

    lab_map = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab_map.get(norm_text(d))
        if j is not None:
            for col in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v9_gate.csv")


if __name__ == "__main__":
    main()
