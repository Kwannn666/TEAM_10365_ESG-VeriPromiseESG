"""Test adding a LARGE encoder to the base ensemble, rebuilt as v10
(Sonnet few-shot + evidence trust-gate, NO timeline bias). Reports per-task OOF
so we see if the stronger model lifts the high-weight common classes.
Run: python -m esg.exp_large runs/cv_chinese-lert-large_seed42.npz"""
import json
import sys

import numpy as np

from esg.build_v5 import FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import load_labeled
from esg.metric import report_all, weighted_score

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40
BASE5 = ["cv_chinese-lert-base_seed42", "cv_chinese-roberta-wwm-ext_seed42",
         "cv_chinese-macbert-base_seed42", "cv_chinese-lert-base_seed1",
         "cv_chinese-roberta-wwm-ext_seed1"]


def v10_probs(members, llm):
    avg = lambda k: np.mean([z[k] for z in members], axis=0)
    p1 = mix(avg("oof_p1"), llm["o1"], W[0])
    p2m = mix(avg("oof_p2"), llm["o2"], W[1])
    p2 = np.where(np.abs(avg("oof_p2") - 0.5) > EV_TAU, avg("oof_p2"), p2m)
    ptl = mix(avg("oof_ptl"), llm["otl"], W[2])  # NO timeline bias
    pq = mix(avg("oof_pq"), llm["oq"], W[3])
    return p1, p2, ptl, pq


def main():
    lpath = sys.argv[1]
    df = load_labeled().reset_index(drop=True)
    base = [np.load(f"runs/{b}.npz") for b in BASE5]
    L = np.load(lpath)
    assert (L["ids"] == base[0]["ids"]).all(), "fold/id mismatch"
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    llm = dict(o1=o1, o2=o2, otl=otl, oq=oq)

    # standalone large-model task F1 vs base ensemble
    from sklearn.metrics import f1_score
    yes = (df["promise_status"] == "Yes").to_numpy()
    print("standalone per-task macro-F1 (large vs 5-base-ensemble):")
    for name, m in [("LARGE", L), ("BASE-ens", None)]:
        if m is None:
            pe2 = np.mean([z["oof_p2"] for z in base], axis=0)
            pq2 = np.mean([z["oof_pq"] for z in base], axis=0)
        else:
            pe2, pq2 = m["oof_p2"], m["oof_pq"]
        ev = np.where(pe2[yes] >= 0.5, "Yes", "No")
        ql = np.array(["Clear", "Not Clear"])[pq2[yes].argmax(1)]
        print(f"  {name:10s} evidence={f1_score(df['evidence_status'][yes], ev, labels=['Yes','No'], average='macro', zero_division=0):.4f} "
              f"clarity(2cls)={f1_score(df['evidence_quality'][yes].replace('Misleading','Not Clear'), ql, labels=['Clear','Not Clear'], average='macro', zero_division=0):.4f}")

    base_score = weighted_score(df, assemble(df["id"], *v10_probs(base, llm), *FROZEN), "with_na")[0]
    print(f"\nv10 5-base = {base_score:.5f}")
    report_all(df, assemble(df["id"], *v10_probs(base + [L], llm), *FROZEN), "v10 + large (6 members, equal weight)")


if __name__ == "__main__":
    main()
