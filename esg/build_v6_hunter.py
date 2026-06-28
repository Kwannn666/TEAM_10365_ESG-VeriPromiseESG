"""Build v6: v5 predictions + flip top-k hunter Misleading candidates on test.
Run: python -m esg.build_v6_hunter [k]   (default k=3)"""
import json
import sys

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import SUB_DIR, load_labeled, load_split, write_submission
from esg.make_submission import norm_text

W = (0.0, 0.0, 0.15, 0.3)  # v5 few-shot mix weights


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    df = load_labeled()
    te = load_split("test")
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]

    def avg(key):
        return np.mean([z[key] for z in Z], axis=0)

    te_llm = json.loads(open("runs/llm_fewshot_test_haiku.json", encoding="utf-8").read())
    t1, t2, ttl, tq = llm_arrays(te_llm, te["id"].tolist())
    sub = assemble(te["id"], mix(avg("te_p1"), t1, W[0]), mix(avg("te_p2"), t2, W[1]),
                   mix(avg("te_ptl"), ttl, W[2]), mix(avg("te_pq"), tq, W[3]),
                   *FROZEN).reset_index(drop=True)

    # duplicate-row patch
    lab_map = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab_map.get(norm_text(d))
        if j is not None:
            for col in ["promise_status", "verification_timeline",
                        "evidence_status", "evidence_quality"]:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]

    hunter = json.loads(open("runs/hunter_test.json", encoding="utf-8").read())
    cand = [r for r in hunter if r.get("quality") == "Misleading"
            and 0 <= r.get("misleading_confidence", -1) <= 100]
    cand.sort(key=lambda r: -r["misleading_confidence"])
    id2pos = {str(rid): i for i, rid in enumerate(sub["id"])}
    flipped = 0
    for r in cand[:k]:
        pos = id2pos.get(r["id"])
        # only flip rows that currently have evidence (quality != N/A)
        if pos is not None and sub.iloc[pos, sub.columns.get_loc("evidence_quality")] != "N/A":
            sub.iloc[pos, sub.columns.get_loc("evidence_quality")] = "Misleading"
            flipped += 1
            print(f"  flip id={r['id']} conf={r['misleading_confidence']} :: {r['reason'][:50]}",
                  flush=True)
    print(f"flipped {flipped} test rows to Misleading (k={k})", flush=True)

    write_submission(sub, SUB_DIR / f"sub_v6_hunter_k{k}.csv")


if __name__ == "__main__":
    main()
