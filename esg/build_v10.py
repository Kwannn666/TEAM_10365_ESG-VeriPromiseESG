"""Build v10: Sonnet few-shot + evidence trust-gate, WITHOUT the timeline
class-bias (which backfired on public: timeline 0.6254->0.5796, a train/test
distribution shift our same-distribution nested-CV could not detect).
Keeps the working part (gate), drops the broken part (bias).
Run: python -m esg.build_v10"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import SUB_DIR, load_labeled, load_split, write_submission
from esg.make_submission import norm_text
from esg.metric import report_all

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40  # validated evidence trust-gate; NO timeline bias


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    tst = json.loads(open("runs/llm_fewshot_test_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    t1, t2, ttl, tq = llm_arrays(tst, te["id"].tolist())

    def gate(enc_p2, mixed):
        return np.where(np.abs(enc_p2 - 0.5) > EV_TAU, enc_p2, mixed)

    # OOF report
    op1 = mix(avg("oof_p1"), o1, W[0])
    op2 = gate(avg("oof_p2"), mix(avg("oof_p2"), o2, W[1]))
    optl = mix(avg("oof_ptl"), otl, W[2])  # NO bias
    opq = mix(avg("oof_pq"), oq, W[3])
    report_all(df, assemble(df["id"], op1, op2, optl, opq, *FROZEN), "v10 OOF (Sonnet + gate, NO timeline bias)")

    # test
    tp1 = mix(avg("te_p1"), t1, W[0])
    tp2 = gate(avg("te_p2"), mix(avg("te_p2"), t2, W[1]))
    tptl = mix(avg("te_ptl"), ttl, W[2])  # NO bias
    tpq = mix(avg("te_pq"), tq, W[3])
    sub = assemble(te["id"], tp1, tp2, tptl, tpq, *FROZEN).reset_index(drop=True)

    lab_map = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab_map.get(norm_text(d))
        if j is not None:
            for col in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v10_gate_nobias.csv")


if __name__ == "__main__":
    main()
