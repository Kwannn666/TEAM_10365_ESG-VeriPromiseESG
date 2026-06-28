"""TAPT weight sweep on saved OOF probs (no retraining). p_blend = (1-w)*base5 + w*tapt,
separately for evidence_status (enc2) and evidence_quality (pq). Reports per-w overall +
per-fold task Macro-F1, delta vs w=0, test diff. Keep a task's blend ONLY if: (1) >=3
consecutive adjacent w beat w=0, (2) best gain >= +0.0015, (3) >=4/5 folds not regressing,
(4) test diff reasonable. Else discard TAPT. No submission. Run: python -m esg.build_tapt_sweep"""
import json

import numpy as np

from esg.build_v5 import BLEND, llm_arrays, mix
from esg.build_v13 import BASE_EV, BASE_PR, build_pred
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import load_labeled, load_split
from esg.exp_evno import feat_score
from esg.metric import task_f1

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40
TAPT = "cv_tapt_lert_seed42"
SWEEP = [0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]


def parts_blend(df, pre, w_ev, w_q):
    Zb = [np.load(f"runs/{b}.npz") for b in BLEND]
    avgb = lambda k: np.mean([z[k] for z in Zb], axis=0)
    t = np.load(f"runs/{TAPT}.npz")
    eng = "oof" if pre == "oof" else "test"
    o1, o2, otl, oq = llm_arrays(json.loads(open(f"runs/llm_fewshot_{eng}_sonnet.json", encoding="utf-8").read()),
                                 df["id"].tolist())
    enc1 = avgb(f"{pre}_p1")
    enc2 = (1 - w_ev) * avgb(f"{pre}_p2") + w_ev * t[f"{pre}_p2"]
    pqraw = (1 - w_q) * avgb(f"{pre}_pq") + w_q * t[f"{pre}_pq"]
    p1 = mix(enc1, o1, W[0])
    p2 = np.where(np.abs(enc2 - 0.5) > EV_TAU, enc2, mix(enc2, o2, W[1]))
    ptl = mix(avgb(f"{pre}_ptl"), otl, W[2])
    pq = mix(pqraw, oq, W[3])
    return p1, p2, ptl, pq, enc1, o1, enc2, o2


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    fsc = feat_score(df["data"]); tfsc = feat_score(te["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    s_t, h_t = load_lab("llm_fewshot_test_sonnet.json"), load_lab("llm_fewshot_test_haiku.json")

    def col(df, P, fsc, son, hai, task):
        v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
        if task == "evidence_status":
            v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
            return v18.reset_index(drop=True)[task].to_numpy()
        return v12[task].to_numpy()

    for task, we_wq in [("evidence_status", lambda w: (w, 0)), ("evidence_quality", lambda w: (0, w))]:
        print(f"\n===== {task} sweep =====")
        base_test = None; f0 = None; results = []
        for w in SWEEP:
            w_ev, w_q = we_wq(w)
            P = parts_blend(df, "oof", w_ev, w_q)
            pred = col(df, P, fsc, son, hai, task)
            of = task_f1(df[task], pred, task, "with_na")
            folds = [round(task_f1(df[fold == f][task], pred[fold == f], task, "with_na"), 4) for f in sorted(set(fold))]
            TP = parts_blend(te, "te", w_ev, w_q)
            tpred = col(te, TP, tfsc, s_t, h_t, task)
            if w == 0:
                f0 = of; f0folds = folds; base_test = tpred
            tdiff = int((tpred != base_test).sum())
            results.append((w, of, folds, tdiff))
            print(f"  w={w:<5} F1={of:.4f} ({of-f0:+.4f}) | folds {folds} | testdiff={tdiff}")
        # acceptance
        deltas = [(w, of - f0, folds) for w, of, folds, _ in results]
        pos = [d > 0 for w, d, f in deltas]
        consec3 = any(all(pos[i:i + 3]) for i in range(1, len(pos) - 2)) if len(pos) >= 4 else False
        best = max(deltas, key=lambda x: x[1])
        bestfoldok = sum(b >= a - 1e-9 for a, b in zip(f0folds, best[2])) >= 4
        ok = consec3 and best[1] >= 0.0015 and bestfoldok
        print(f"  -> {'KEEP' if ok else 'DISCARD'} | best w={best[0]} delta={best[1]:+.4f} consec3={consec3} 4/5folds={bestfoldok}")


if __name__ == "__main__":
    main()
