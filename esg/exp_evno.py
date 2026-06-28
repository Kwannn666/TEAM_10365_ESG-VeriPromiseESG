"""Evidence-No conservative detector (EDA-identified gap: evidence No recall 0.411).
Rule: where v10 predicts evidence=Yes BUT encoder evidence-confidence is low AND
the text lacks concrete-evidence features (year/number/percent/KPI/money/project/
cert), flip evidence->No and clarity->N/A. Features are computed programmatically
(no test-text human inspection). nested-CV the (tau, k_feat) params; accept if
held-out mean>+0.001 & every fold>=0. Run: python -m esg.exp_evno [build]"""
import json
import re
import sys

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import (NA, SUB_DIR, load_labeled, load_split,
                            write_submission)
from esg.make_submission import norm_text
from esg.metric import weighted_score

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40
KPI = ["目標", "減少", "降低", "提高", "達成", "減量", "增加", "比率", "百分"]
MONEY = ["億", "萬", "元", "噸", "公噸", "MW", "度", "兆", "瓩"]
PROJ = ["專案", "計畫", "制度", "委員會", "政策", "系統", "方案", "措施", "機制"]
CERT = ["ISO", "GRI", "SBTi", "TCFD", "認證", "標準", "查證"]
TAU_GRID = [0.40, 0.50, 0.60, 0.70]
K_GRID = [0, 1, 2]


def feat_score(texts):
    out = []
    for t in texts:
        t = str(t)
        s = (bool(re.search(r"20[2-6]\d", t))
             + (len(re.findall(r"\d", t)) >= 3)
             + bool(re.search(r"[%％]", t))
             + any(w in t for w in KPI)
             + any(w in t for w in MONEY)
             + any(w in t for w in PROJ)
             + any(w in t for w in CERT))
        out.append(s)
    return np.array(out)


def v10_parts(df, split_npz_key="oof"):
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    pre = "oof" if split_npz_key == "oof" else "te"
    llm_file = f"runs/llm_fewshot_{'oof' if pre=='oof' else 'test'}_sonnet.json"
    llm = json.loads(open(llm_file, encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(llm, df["id"].tolist())
    enc2 = avg(f"{pre}_p2")
    p1 = mix(avg(f"{pre}_p1"), o1, W[0])
    p2 = np.where(np.abs(enc2 - 0.5) > EV_TAU, enc2, mix(enc2, o2, W[1]))
    ptl = mix(avg(f"{pre}_ptl"), otl, W[2])
    pq = mix(avg(f"{pre}_pq"), oq, W[3])
    return p1, p2, ptl, pq, enc2, avg(f"{pre}_p2")


def apply_detector(pred, enc_p2, fscore, tau, k):
    """flip evidence Yes->No (clarity->N/A) for low-conf, feature-poor rows."""
    out = pred.copy()
    ev = out["evidence_status"].to_numpy()
    cand = (ev == "Yes") & (enc_p2 < tau) & (fscore <= k)
    out.loc[cand, "evidence_status"] = "No"
    out.loc[cand, "evidence_quality"] = NA
    return out, int(cand.sum())


def main():
    df = load_labeled().reset_index(drop=True)
    p1, p2, ptl, pq, enc2g, enc2 = v10_parts(df, "oof")
    ids = df["id"]
    fscore = feat_score(df["data"])
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    base_pred = assemble(ids, p1, p2, ptl, pq, *FROZEN)
    base = weighted_score(df, base_pred, "with_na")[0]
    print(f"v10 OOF base = {base:.5f}")

    # nested-CV: fit (tau,k) on train folds, apply to held fold
    pred_full = base_pred.copy()
    chosen = {}
    for f in sorted(set(fold)):
        tr = fold != f
        bp_tr = assemble(ids[tr], p1[tr], p2[tr], ptl[tr], pq[tr], *FROZEN)
        best = (weighted_score(df[tr], bp_tr, "with_na")[0], 0.0, -1)  # k=-1 => no flip
        for tau in TAU_GRID:
            for k in K_GRID:
                cand, _ = apply_detector(bp_tr, enc2[tr], fscore[tr], tau, k)
                s = weighted_score(df[tr], cand, "with_na")[0]
                if s > best[0]:
                    best = (s, tau, k)
        chosen[f] = (best[1], best[2])
        te = fold == f
        bp_te = assemble(ids[te], p1[te], p2[te], ptl[te], pq[te], *FROZEN)
        if best[2] >= 0:
            held, _ = apply_detector(bp_te, enc2[te], fscore[te], best[1], best[2])
        else:
            held = bp_te
        pred_full.loc[pred_full.index[te], held.columns] = held.values
    nested = weighted_score(df, pred_full, "with_na")[0]
    # per-fold deltas
    fold_deltas = []
    for f in sorted(set(fold)):
        te = fold == f
        b = weighted_score(df[te], assemble(ids[te], p1[te], p2[te], ptl[te], pq[te], *FROZEN), "with_na")[0]
        a = weighted_score(df[te], pred_full[pred_full["id"].isin(df[te]["id"])], "with_na")[0]
        fold_deltas.append(a - b)
    print(f"chosen (tau,k) per fold: {chosen}")
    print(f"nested-CV overall delta = {nested - base:+.5f}")
    print(f"per-fold deltas = {[round(d,5) for d in fold_deltas]}")
    ok = (nested - base) > 0.001 and min(fold_deltas) >= 0
    print(f"-> {'ACCEPT' if ok else 'REJECT'} (need overall>+0.001 & every fold>=0)")

    if ok and len(sys.argv) > 1 and sys.argv[1] == "build":
        # deploy with bagged params on test
        taus = [c[0] for c in chosen.values() if c[1] >= 0]
        ks = [c[1] for c in chosen.values() if c[1] >= 0]
        tau, k = float(np.median(taus)), int(np.median(ks))
        te = load_split("test")
        tp1, tp2, tptl, tpq, _, tenc2 = v10_parts(te, "test")
        tf = feat_score(te["data"])
        sub = assemble(te["id"], tp1, tp2, tptl, tpq, *FROZEN).reset_index(drop=True)
        sub, n = apply_detector(sub, tenc2, tf, tau, k)
        print(f"deploy tau={tau} k={k}: flipped {n} test rows Yes->No")
        lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
        for pos, d in enumerate(te["data"]):
            j = lab.get(norm_text(d))
            if j is not None:
                for col in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
                    sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
        write_submission(sub, SUB_DIR / "sub_v11_evidence_no.csv")


if __name__ == "__main__":
    main()
