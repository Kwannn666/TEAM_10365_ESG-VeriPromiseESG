"""V13 PROBE candidates, cascade-detector family ONLY (no new models). Base = V12
(evidence-No @0.75/feat<=1  +  promise-No cascade @tau0.7/feat<=1).

  A) Evidence-No RELAXED: relax the evidence-No threshold (enc-conf and/or feature
     budget) to flip a few MORE evidence Yes->No (quality->N/A). promise/timeline
     untouched.
  B) Promise-No cascade RELAXED: relax the promise-No threshold to flip a few MORE
     promise Yes->No, cascading evidence/quality/timeline = N/A.

nested-CV picks the relaxation per fold from a grid that INCLUDES the V12 base point
(so a fold can choose "no relaxation"). Report incremental OOF delta over V12, extra
train/test flips, per-task F1. Selection: submit only if incremental > +0.0005; if
both pass prefer A (more local); if test flips explode, don't submit; never tune on
public. Run: python -m esg.build_v13"""
import json
from collections import Counter

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40
# V12 base detector params
BASE_EV = (0.75, 1)   # evidence-No: (enc2 threshold, feat<=)
BASE_PR = (0.70, 1)   # promise-No cascade: (enc1 threshold, feat<=)
# relaxation grids (include base point so nested-CV can decline to relax)
GRID_EV = [(0.75, 1), (0.80, 1), (0.85, 1), (0.80, 2), (0.85, 2)]
GRID_PR = [(0.70, 1), (0.75, 1), (0.80, 1), (0.85, 1), (0.80, 2), (0.85, 2)]
TEST_FLIP_CAP = 40    # "too many" extra test flips -> precision-destroying, don't submit
TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]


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


def build_pred(ids, P, fsc, ev, pr):
    """Full cascade pipeline parameterized by evidence-No (ev) and promise-No (pr)."""
    p1, p2, ptl, pq, enc1, o1, enc2, o2 = P
    pred = assemble(ids, p1, p2, ptl, pq, *FROZEN)
    ev_tau, ev_feat = ev
    c1 = ((pred["evidence_status"].to_numpy() == "Yes") & (o2 < 0.5)
          & (enc2 < ev_tau) & (fsc <= ev_feat))
    pred.loc[c1, "evidence_status"] = "No"
    pred.loc[c1, "evidence_quality"] = NA
    pr_tau, pr_feat = pr
    c2 = ((pred["promise_status"].to_numpy() == "Yes") & (enc1 < pr_tau)
          & (o1 < 0.5) & (fsc <= pr_feat))
    for c, v in [("promise_status", "No"), ("evidence_status", NA),
                 ("evidence_quality", NA), ("verification_timeline", NA)]:
        arr = pred[c].to_numpy().copy(); arr[c2] = v; pred[c] = arr
    return pred.reset_index(drop=True)


def nested(df, fold, preds, base_key):
    """Per held-out fold, pick the grid point maximizing the train-fold score
    (base_key wins ties -> conservative). Return assembled held-out preds + choices."""
    full = preds[base_key].copy()
    chosen = {}
    for f in sorted(set(fold)):
        tr = fold != f
        best = (weighted_score(df[tr], preds[base_key][tr], "with_na")[0], base_key)
        for g, pr in preds.items():
            if g == base_key:
                continue
            s = weighted_score(df[tr], pr[tr], "with_na")[0]
            if s > best[0] + 1e-9:
                best = (s, g)
        chosen[f] = best[1]
        idx = np.where(fold == f)[0]
        full.iloc[idx] = preds[best[1]].iloc[idx].values
    return full, chosen


def diffs(a, b):
    return int((a[TASKS].to_numpy() != b[TASKS].to_numpy()).any(axis=1).sum())


def per_task(df, pred):
    return {t: task_f1(df[t], pred[t], t, "with_na") for t in TASKS}


def report(name, df, v12, full, chosen):
    base = weighted_score(df, v12, "with_na")[0]
    sc = weighted_score(df, full, "with_na")[0]
    inc = sc - base
    n = diffs(full, v12)
    pt0, pt1 = per_task(df, v12), per_task(df, full)
    print(f"\n[{name}] chosen per fold = {[chosen[f] for f in sorted(chosen)]}")
    print(f"  OOF incremental delta over V12 = {inc:+.5f}  (V12 {base:.5f} -> {sc:.5f})")
    print(f"  extra OOF rows changed vs V12 = {n}")
    for t in TASKS:
        d = pt1[t] - pt0[t]
        print(f"    {t:24s} {pt0[t]:.4f} -> {pt1[t]:.4f}  ({d:+.4f})")
    return inc, n


def deploy_params(chosen, base_key):
    cnt = Counter(chosen.values())
    top = cnt.most_common()
    # most-chosen; tie -> base if present else first
    best_n = top[0][1]
    cands = [g for g, c in top if c == best_n]
    return base_key if base_key in cands else cands[0]


def main():
    df = load_labeled().reset_index(drop=True)
    ids = df["id"]
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof")
    fsc = feat_score(df["data"])

    v12 = build_pred(ids, P, fsc, BASE_EV, BASE_PR)
    print(f"V12 OOF base = {weighted_score(df, v12, 'with_na')[0]:.5f}")

    # Candidate A: relax evidence-No, promise fixed at base
    predsA = {ev: build_pred(ids, P, fsc, ev, BASE_PR) for ev in GRID_EV}
    fullA, chosenA = nested(df, fold, predsA, BASE_EV)
    incA, nA = report("A Evidence-No relaxed", df, v12, fullA, chosenA)

    # Candidate B: relax promise-No cascade, evidence fixed at base
    predsB = {pr: build_pred(ids, P, fsc, BASE_EV, pr) for pr in GRID_PR}
    fullB, chosenB = nested(df, fold, predsB, BASE_PR)
    incB, nB = report("B Promise-No cascade relaxed", df, v12, fullB, chosenB)

    # selection rules
    passA = incA > 0.0005
    passB = incB > 0.0005
    print(f"\nPASS A={passA} ({incA:+.5f})  PASS B={passB} ({incB:+.5f})  bar=+0.0005")
    winner = None
    if passA:
        winner = ("A", deploy_params(chosenA, BASE_EV), BASE_PR)
    elif passB:
        winner = ("B", BASE_EV, deploy_params(chosenB, BASE_PR))
    if winner is None:
        print("-> NEITHER passes +0.0005. Do NOT submit V13; V12 stays final.")
        return

    tag, ev, pr = winner
    print(f"-> WINNER candidate {tag}: deploy ev={ev} pr={pr} (prefer A if both pass)")

    # build test, check extra test flips vs V12
    te = load_split("test")
    TP = parts(te, "te")
    tfsc = feat_score(te["data"])
    v12_te = build_pred(te["id"], TP, tfsc, BASE_EV, BASE_PR)
    sub = build_pred(te["id"], TP, tfsc, ev, pr)
    n_te = diffs(sub, v12_te)
    print(f"extra test rows changed vs V12 = {n_te} (cap {TEST_FLIP_CAP})")
    if n_te > TEST_FLIP_CAP:
        print(f"-> too many test flips ({n_te} > {TEST_FLIP_CAP}); NOT submitting. V12 stays final.")
        return

    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in TASKS:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / f"sub_v13_{tag.lower()}_relaxed.csv")


if __name__ == "__main__":
    main()
