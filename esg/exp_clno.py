"""Clarity Not-Clear detector, analogous to the evidence-No detector that worked
(v11). On top of v11 (v10 + evidence-No), flip evidence_quality Clear->Not Clear
where encoder Clear-confidence is low AND Sonnet says Not Clear AND text is
feature-poor (vague, no specifics). nested-CV; relaxed accept: overall>+0.001
(per v11 calibration, don't require every fold>=0). Run: python -m esg.exp_clno [build]"""
import json
import sys

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import report_all, task_f1, weighted_score

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40
DET_TAU = 0.75  # evidence-No detector (v11), kept fixed
CL_GRID = [0.45, 0.55, 0.65, 0.75]


def parts(df, pre):
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    eng = "oof" if pre == "oof" else "test"
    llm = json.loads(open(f"runs/llm_fewshot_{eng}_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(llm, df["id"].tolist())
    enc2 = avg(f"{pre}_p2"); encq = avg(f"{pre}_pq")
    p1 = mix(avg(f"{pre}_p1"), o1, W[0])
    p2 = np.where(np.abs(enc2 - 0.5) > EV_TAU, enc2, mix(enc2, o2, W[1]))
    ptl = mix(avg(f"{pre}_ptl"), otl, W[2])
    pq = mix(encq, oq, W[3])
    return p1, p2, ptl, pq, enc2, o2, encq, oq


def v11_pred(df, P, ids, fsc):
    p1, p2, ptl, pq, enc2, o2, encq, oq = P
    pred = assemble(ids, p1, p2, ptl, pq, *FROZEN)
    cand = ((pred["evidence_status"].to_numpy() == "Yes") & (o2 < 0.5)
            & (enc2 < DET_TAU) & (fsc <= 1))
    pred.loc[cand, "evidence_status"] = "No"
    pred.loc[cand, "evidence_quality"] = NA
    return pred


def clarity_flip(pred, encq, oq, fsc, tau):
    out = pred.copy()
    enc_clear = encq[:, 0] / (encq.sum(1) + 1e-9)
    sonnet_nc = oq[:, 1] > oq[:, 0]
    cand = ((out["evidence_quality"].to_numpy() == "Clear")
            & (enc_clear < tau) & sonnet_nc & (fsc <= 1))
    out.loc[cand, "evidence_quality"] = "Not Clear"
    return out, int(cand.sum())


def main():
    df = load_labeled().reset_index(drop=True)
    ids = df["id"]
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof")
    fsc = feat_score(df["data"])
    base_pred = v11_pred(df, P, ids, fsc)
    base = weighted_score(df, base_pred, "with_na")[0]
    print(f"v11 OOF base = {base:.5f}")

    encq, oq = P[6], P[7]
    pred_full = base_pred.copy()
    chosen = {}
    for f in sorted(set(fold)):
        tr = fold != f
        bp = base_pred[df.index.isin(np.where(tr)[0])]
        best = (weighted_score(df[tr], bp, "with_na")[0], None)
        for tau in CL_GRID:
            c, _ = clarity_flip(bp, encq[tr], oq[tr], fsc[tr], tau)
            s = weighted_score(df[tr], c, "with_na")[0]
            if s > best[0]:
                best = (s, tau)
        chosen[f] = best[1]
        te = fold == f
        bpt = base_pred[df.index.isin(np.where(te)[0])]
        held = clarity_flip(bpt, encq[te], oq[te], fsc[te], chosen[f])[0] if chosen[f] else bpt
        pred_full.loc[pred_full.index[te], held.columns] = held.values
    delta = weighted_score(df, pred_full, "with_na")[0] - base
    fds = []
    for f in sorted(set(fold)):
        te = fold == f
        b = weighted_score(df[te], base_pred[df.index.isin(np.where(te)[0])], "with_na")[0]
        a = weighted_score(df[te], pred_full[df.index.isin(np.where(te)[0])], "with_na")[0]
        fds.append(a - b)
    q = task_f1(df["evidence_quality"], pred_full["evidence_quality"], "evidence_quality", "with_na")
    print(f"chosen tau per fold: {list(chosen.values())}")
    print(f"nested-CV delta={delta:+.5f} per-fold={[round(x,4) for x in fds]}")
    print(f"clarity F1={q:.4f} (v11 base 0.4730)")
    ok = delta > 0.001  # relaxed criterion per v11 calibration
    print(f"-> {'ACCEPT' if ok else 'REJECT'} (relaxed: overall>+0.001)")

    if ok and len(sys.argv) > 1 and sys.argv[1] == "build":
        tau = float(np.median([t for t in chosen.values() if t]))
        te = load_split("test")
        TP = parts(te, "te")
        tf = feat_score(te["data"])
        sub = v11_pred(te, TP, te["id"], tf)
        sub, n = clarity_flip(sub, TP[6], TP[7], tf, tau)
        sub = sub.reset_index(drop=True)
        print(f"deploy tau={tau}: flipped {n} test Clear->Not Clear")
        lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
        for pos, d in enumerate(te["data"]):
            j = lab.get(norm_text(d))
            if j is not None:
                for col in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
                    sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
        write_submission(sub, SUB_DIR / "sub_v12_clarity_nc.csv")


if __name__ == "__main__":
    main()
