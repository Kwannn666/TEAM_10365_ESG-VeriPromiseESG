"""v12_promise_only = v11 + LOOSE promise Yes->No detector, PROMISE-ONLY (no cascade).
Flip promise_status Yes->No where encoder promise-Yes conf low AND Sonnet says No
AND feature-poor. DO NOT touch evidence_status / evidence_quality / verification_timeline
(lower risk than cascade: worst case only hurts the 0.20-weight promise task).
nested-CV picks tau on OOF; always build the probe CSV. v11 stays the fallback.
Run: python -m esg.build_v12_promise_only"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import (NA, SUB_DIR, SUBMISSION_COLS, load_labeled,
                             load_split, validate_submission)
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40
DET_TAU = 0.75          # v11 evidence-No detector (kept fixed)
TAU_GRID = [0.5, 0.6, 0.7, 0.8]   # loose promise-No grid (same as exp_more_det flipB)


def parts(df, pre):
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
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


def v11_base(df, P, ids, fsc):
    p1, p2, ptl, pq, enc1, o1, enc2, o2 = P
    pred = assemble(ids, p1, p2, ptl, pq, *FROZEN)
    cand = ((pred["evidence_status"].to_numpy() == "Yes") & (o2 < 0.5)
            & (enc2 < DET_TAU) & (fsc <= 1))
    pred.loc[cand, "evidence_status"] = "No"
    pred.loc[cand, "evidence_quality"] = NA
    return pred


def promise_only_flip(pred, enc1, o1, fsc, tau):
    """LOOSE detector, PROMISE-ONLY: flip promise_status Yes->No, leave the other
    three columns exactly as v11 produced them (no N/A cascade)."""
    out = pred.copy()
    cand = ((out["promise_status"].to_numpy() == "Yes") & (enc1 < tau)
            & (o1 < 0.5) & (fsc <= 1))
    arr = out["promise_status"].to_numpy().copy()
    arr[cand] = "No"
    out["promise_status"] = arr
    return out, int(cand.sum())


def main():
    df = load_labeled().reset_index(drop=True)
    ids = df["id"]
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof")
    enc1, o1 = P[4], P[5]
    fsc = feat_score(df["data"])
    base_pred = v11_base(df, P, ids, fsc)
    base = weighted_score(df, base_pred, "with_na")[0]
    base_pf = task_f1(df["promise_status"], base_pred["promise_status"], "promise_status", "with_na")
    print(f"v11 OOF base = {base:.5f}  (promise F1 = {base_pf:.4f})")

    # nested-CV: pick tau on train folds, apply to held-out fold
    pred_full = base_pred.copy()
    chosen = {}
    for f in sorted(set(fold)):
        tr = fold != f
        bp = base_pred[df.index.isin(np.where(tr)[0])]
        best = (weighted_score(df[tr], bp, "with_na")[0], None)
        for tau in TAU_GRID:
            c, _ = promise_only_flip(bp, enc1[tr], o1[tr], fsc[tr], tau)
            s = weighted_score(df[tr], c, "with_na")[0]
            if s > best[0]:
                best = (s, tau)
        chosen[f] = best[1]
        te = fold == f
        bpt = base_pred[df.index.isin(np.where(te)[0])]
        held = promise_only_flip(bpt, enc1[te], o1[te], fsc[te], chosen[f])[0] if chosen[f] else bpt
        pred_full.loc[pred_full.index[te], held.columns] = held.values

    delta = weighted_score(df, pred_full, "with_na")[0] - base
    pf = task_f1(df["promise_status"], pred_full["promise_status"], "promise_status", "with_na")
    n_oof = int((pred_full["promise_status"].to_numpy() != base_pred["promise_status"].to_numpy()).sum())
    ef = task_f1(df["evidence_status"], pred_full["evidence_status"], "evidence_status", "with_na")
    qf = task_f1(df["evidence_quality"], pred_full["evidence_quality"], "evidence_quality", "with_na")
    tf = task_f1(df["verification_timeline"], pred_full["verification_timeline"], "verification_timeline", "with_na")
    print(f"chosen tau per fold = {list(chosen.values())}")
    print(f"OOF flipped {n_oof} rows (promise_status only)")
    print(f"nested-CV weighted delta = {delta:+.5f}")
    print(f"  promise  F1 {base_pf:.4f} -> {pf:.4f}  ({pf-base_pf:+.4f}, x0.20 = {0.20*(pf-base_pf):+.5f})")
    print(f"  evidence F1 {ef:.4f} | quality F1 {qf:.4f} | timeline F1 {tf:.4f}  (unchanged by design)")

    # always build the probe CSV (user decides on public; v11 is the fallback)
    tau = float(np.median([t for t in chosen.values() if t])) if any(chosen.values()) else TAU_GRID[-1]
    te = load_split("test")
    TP = parts(te, "te")
    tfsc = feat_score(te["data"])
    sub = v11_base(te, TP, te["id"], tfsc)
    sub, n = promise_only_flip(sub, TP[4], TP[5], tfsc, tau)
    sub = sub.reset_index(drop=True)
    print(f"deploy tau={tau}: flipped {n} / 2000 test rows promise Yes->No (promise_status only)")

    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]

    # Write bypassing ONLY the hierarchy check (this probe deliberately keeps
    # promise=No with evidence/quality/timeline untouched). Format/id/value-domain
    # checks are still enforced.
    out = sub[SUBMISSION_COLS].copy()
    probs = [p for p in validate_submission(out) if not p.startswith("hierarchy violations")]
    if probs:
        raise ValueError("submission invalid (non-hierarchy):\n" + "\n".join(probs))
    viol = [p for p in validate_submission(out) if p.startswith("hierarchy violations")]
    path = SUB_DIR / "sub_v12_promise_only.csv"
    out.to_csv(path, index=False, encoding="utf-8")
    print(f"wrote {path} ({len(out)} rows) -- hierarchy check INTENTIONALLY bypassed")
    print(f"  {viol[0] if viol else 'no hierarchy violations'}")


if __name__ == "__main__":
    main()
