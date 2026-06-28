"""Build v8: v7 + bagged timeline class-bias (thresholds frozen). The bias is
fitted per-fold on OOF (5 fold-out fits) and AVERAGED (regularized deployment),
then applied to the test timeline probabilities. Expected gain ~+0.002 (nested-CV).
Run: python -m esg.build_v8_classbias"""
import json

import numpy as np

import esg.test_classbias as tcb
from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import SUB_DIR, load_labeled, load_split, write_submission
from esg.make_submission import norm_text
from esg.metric import report_all

W = (0.0, 0.45, 0.15, 0.30)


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
    p1 = mix(avg("oof_p1"), o1, W[0]); p2 = mix(avg("oof_p2"), o2, W[1])
    ptl = mix(avg("oof_ptl"), otl, W[2]); pq = mix(avg("oof_pq"), oq, W[3])
    tp1 = mix(avg("te_p1"), t1, W[0]); tp2 = mix(avg("te_p2"), t2, W[1])
    tptl = mix(avg("te_ptl"), ttl, W[2]); tpq = mix(avg("te_pq"), tq, W[3])

    # bagged timeline bias: fit on each fold-out OOF portion, average
    tcb.FREEZE_THR = True
    biases = []
    for f in sorted(set(fold)):
        tr = fold != f
        tcb.RNG = np.random.RandomState(100 + f)
        bb = tcb.search_bias(df[tr], df["id"][tr], p1[tr], p2[tr], ptl[tr], pq[tr], n_iter=1200)
        biases.append(bb[4])
    bias = np.mean(biases, axis=0)
    print(f"bagged timeline bias = {np.round(bias, 4)}", flush=True)

    # OOF report with bagged bias (sanity)
    pred_oof = assemble(df["id"], p1, p2, ptl + bias[None, :], pq, *FROZEN)
    report_all(df, pred_oof, "v8 OOF (v7 + bagged timeline bias)")

    sub = assemble(te["id"], tp1, tp2, tptl + bias[None, :], tpq, *FROZEN).reset_index(drop=True)
    lab_map = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab_map.get(norm_text(d))
        if j is not None:
            for col in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v8_classbias.csv")


if __name__ == "__main__":
    main()
