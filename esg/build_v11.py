"""Build v11 PROBE: v10 + Evidence-No detector (variant 2: flip evidence Yes->No,
clarity->N/A where Sonnet says No AND encoder low-conf (<0.75) AND feature-poor
(<=1 feature type)). Borderline OOF +0.0024 (one fold negative) — INFORMATION
PROBE only; v10 must remain the final upload. Run: python -m esg.build_v11"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import report_all

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40
DET_TAU = 0.75  # encoder-confidence threshold from nested-CV


def parts(df, pre):
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    eng = "oof" if pre == "oof" else "test"
    llm = json.loads(open(f"runs/llm_fewshot_{eng}_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(llm, df["id"].tolist())
    enc2 = avg(f"{pre}_p2")
    p1 = mix(avg(f"{pre}_p1"), o1, W[0])
    p2 = np.where(np.abs(enc2 - 0.5) > EV_TAU, enc2, mix(enc2, o2, W[1]))
    ptl = mix(avg(f"{pre}_ptl"), otl, W[2])
    pq = mix(avg(f"{pre}_pq"), oq, W[3])
    return p1, p2, ptl, pq, enc2, o2


def detector(pred, enc2, o2, fsc):
    out = pred.copy()
    cand = ((out["evidence_status"].to_numpy() == "Yes") & (o2 < 0.5)
            & (enc2 < DET_TAU) & (fsc <= 1))
    out.loc[cand, "evidence_status"] = "No"
    out.loc[cand, "evidence_quality"] = NA
    return out, int(cand.sum())


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")

    # OOF sanity
    op = parts(df, "oof")
    oof_pred = assemble(df["id"], *op[:4], *FROZEN)
    oof_det, n_oof = detector(oof_pred, op[4], op[5], feat_score(df["data"]))
    report_all(df, oof_det, f"v11 OOF (flipped {n_oof} rows)")

    # test
    tp = parts(te, "te")
    sub = assemble(te["id"], *tp[:4], *FROZEN).reset_index(drop=True)
    sub, n_te = detector(sub, tp[4], tp[5], feat_score(te["data"]))
    print(f"flipped {n_te} test rows Yes->No (out of 2000)", flush=True)

    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v11_evidence_no.csv")


if __name__ == "__main__":
    main()
