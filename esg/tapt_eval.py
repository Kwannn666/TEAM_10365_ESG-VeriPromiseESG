"""Evaluate whether adding the TAPT-adapted encoder to the ensemble improves the
evidence / quality columns. Compares 5-model ensemble vs 6-model (+TAPT) on V18 evidence
column F1 and V12 quality column F1. Bars: evidence > 0.7101, quality > 0.4738 (>=4/5
folds not regressing). Run: python -m esg.tapt_eval"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.build_v13 import BASE_EV, BASE_PR, build_pred
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1, weighted_score

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40
TAPT = "cv_tapt_lert_seed42"


def parts_aug(df, pre, models):
    Z = [np.load(f"runs/{b}.npz") for b in models]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    eng = "oof" if pre == "oof" else "test"
    llm = json.loads(open(f"runs/llm_fewshot_{eng}_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(llm, df["id"].tolist())
    enc1, enc2 = avg(f"{pre}_p1"), avg(f"{pre}_p2")
    p1 = mix(enc1, o1, W[0])
    p2 = np.where(np.abs(enc2 - 0.5) > EV_TAU, enc2, mix(enc2, o2, W[1]))
    ptl = mix(avg(f"{pre}_ptl"), otl, W[2])
    pq = mix(avg(f"{pre}_pq"), oq, W[3])
    return p1, p2, ptl, pq, enc1, o1, enc2, o2


def cols(df, P, fsc, son, hai):
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    return v12, v18.reset_index(drop=True)


def main():
    df = load_labeled().reset_index(drop=True)
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")

    res = {}
    for tag, models in [("5-model", BLEND), ("6-model +TAPT", BLEND + [TAPT])]:
        P = parts_aug(df, "oof", models)
        v12, v18 = cols(df, P, fsc, son, hai)
        ef = task_f1(df["evidence_status"], v18["evidence_status"], "evidence_status", "with_na")
        qf = task_f1(df["evidence_quality"], v12["evidence_quality"], "evidence_quality", "with_na")
        res[tag] = (ef, qf, v18, v12)
        print(f"[{tag:14s}] evidence-F1={ef:.4f}  quality-F1={qf:.4f}")

    e5, q5 = res["5-model"][0], res["5-model"][1]
    e6, q6 = res["6-model +TAPT"][0], res["6-model +TAPT"][1]
    print(f"\nTAPT effect: evidence {e6-e5:+.4f}  quality {q6-q5:+.4f}")
    # per-fold for the improved task(s)
    for task, col, b5, b6 in [("evidence_status", "evidence_status", e5, e6), ("evidence_quality", "evidence_quality", q5, q6)]:
        v5 = res["5-model"][2] if task == "evidence_status" else res["5-model"][3]
        v6 = res["6-model +TAPT"][2] if task == "evidence_status" else res["6-model +TAPT"][3]
        folds = []
        for f in sorted(set(fold)):
            t = fold == f
            folds.append(round(task_f1(df[t][task], v6[t][col], task, "with_na")
                               - task_f1(df[t][task], v5[t][col], task, "with_na"), 4))
        print(f"  {task} per-fold TAPT delta: {folds}")
    print("\nbars: evidence>0.7101, quality>0.4738; only adopt a task column if it improves & >=4/5 folds ok.")


if __name__ == "__main__":
    main()
