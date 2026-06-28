"""Parameterized final-submission builder: 5-model encoder blend + LLM few-shot
mix at given weights, frozen thresholds, duplicate patch.
Run: python -m esg.build_final TAG ENGINE w_promise w_evidence w_timeline w_quality
Example: python -m esg.build_final v7_sonnet sonnet 0.0 0.45 0.15 0.30"""
import json
import sys

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import SUB_DIR, load_labeled, load_split, write_submission
from esg.make_submission import norm_text
from esg.metric import report_all


def main():
    tag, engine = sys.argv[1], sys.argv[2]
    W = tuple(float(x) for x in sys.argv[3:7])
    df = load_labeled()
    te = load_split("test")
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]

    def avg(key):
        return np.mean([z[key] for z in Z], axis=0)

    oof_llm = json.loads(open(f"runs/llm_fewshot_oof_{engine}.json", encoding="utf-8").read())
    te_llm = json.loads(open(f"runs/llm_fewshot_test_{engine}.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof_llm, df["id"].tolist())
    t1, t2, ttl, tq = llm_arrays(te_llm, te["id"].tolist())

    pred_oof = assemble(df["id"], mix(avg("oof_p1"), o1, W[0]), mix(avg("oof_p2"), o2, W[1]),
                        mix(avg("oof_ptl"), otl, W[2]), mix(avg("oof_pq"), oq, W[3]), *FROZEN)
    report_all(df, pred_oof, f"{tag} OOF (engine={engine} weights={W})")

    sub = assemble(te["id"], mix(avg("te_p1"), t1, W[0]), mix(avg("te_p2"), t2, W[1]),
                   mix(avg("te_ptl"), ttl, W[2]), mix(avg("te_pq"), tq, W[3]), *FROZEN).reset_index(drop=True)

    lab_map = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    patched = 0
    for pos, d in enumerate(te["data"]):
        j = lab_map.get(norm_text(d))
        if j is not None:
            for col in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
            patched += 1
    print(f"patched {patched} duplicate test row(s)", flush=True)

    write_submission(sub, SUB_DIR / f"sub_{tag}.csv")


if __name__ == "__main__":
    main()
