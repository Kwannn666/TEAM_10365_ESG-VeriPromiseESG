"""GPT dependency rule-3 test: conditional timeline bias split by has-time-word.
Rules 1&2 are moot (hard hierarchy already enforces them). Nested-CV vs the v8
single-bias baseline. Accept if mean>+0.001 & min>=0. Run: python -m esg.exp_dependency"""
import json
import re

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import load_labeled
from esg.metric import weighted_score

W = (0.0, 0.45, 0.15, 0.30)
SEEDS = [0, 1, 2, 7, 13]
TIME_RE = re.compile(r"(20[2-6]\d|1[0-4]\d\s*年|年底|年內|年前|兩年|三年|五年|十年|"
                     r"季|月底|短期|中期|長期|近期|未來|預計|目標年|截至|之前|以前)")


def main():
    df = load_labeled().reset_index(drop=True)
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    fold = Z[0]["fold"]
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    p1 = mix(avg("oof_p1"), o1, W[0]); p2 = mix(avg("oof_p2"), o2, W[1])
    ptl = mix(avg("oof_ptl"), otl, W[2]); pq = mix(avg("oof_pq"), oq, W[3])
    ids = df["id"]
    has_tw = df["data"].str.contains(TIME_RE).to_numpy()
    print(f"rows with time-word: {has_tw.sum()}/{len(df)}")

    def score_bias(sub_df, idx, bias_tw, bias_no):
        b = np.where(has_tw[idx][:, None], bias_tw[None, :], bias_no[None, :])
        pred = assemble(ids[idx], p1[idx], p2[idx], ptl[idx] + b, pq[idx], *FROZEN)
        return weighted_score(sub_df, pred, "with_na")[0]

    base = weighted_score(df, assemble(ids, p1, p2, ptl, pq, *FROZEN), "with_na")[0]
    deltas = []
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        # predict held-out with conditional bias fit on train folds
        bias_full = np.zeros((len(df), 4))
        for f in sorted(set(fold)):
            tr = fold != f
            best = (score_bias(df[tr], np.where(tr)[0], np.zeros(4), np.zeros(4)), np.zeros(4), np.zeros(4))
            for _ in range(900):
                btw = rng.uniform(-0.3, 0.3, 4); bno = rng.uniform(-0.3, 0.3, 4)
                s = score_bias(df[tr], np.where(tr)[0], btw, bno)
                if s > best[0]:
                    best = (s, btw, bno)
            te = np.where(fold == f)[0]
            bias_full[te] = np.where(has_tw[te][:, None], best[1][None, :], best[2][None, :])
        pred = assemble(ids, p1, p2, ptl + bias_full, pq, *FROZEN)
        deltas.append(weighted_score(df, pred, "with_na")[0] - base)
    d = np.array(deltas)
    ok = d.mean() > 0.001 and d.min() >= 0
    print(f"[conditional-timeline-bias] base={base:.5f} nested-CV mean={d.mean():+.5f} "
          f"std={d.std():.5f} min={d.min():+.5f} max={d.max():+.5f} -> {'ACCEPT' if ok else 'reject'}")
    print(f"(compare: v8 single-bias was +0.00204; if this <= that, the split adds nothing)")


if __name__ == "__main__":
    main()
