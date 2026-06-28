"""Ultra-conservative distilled tie-breaker (per user's decree after the full-blend probe
failed public: OOF +0.0124 -> public -0.0145). NOT a global blend. Take the best hybrid
(V18 evidence) and override evidence ONLY on a tiny, high-precision set where ALL hold:
  - V18 evidence in {Yes,No} and student argmax in {Yes,No}, disagreeing  (NO N/A<->No flips)
  - student top prob >= TH_CONF (10-model avg >=0.90 == strong seed/fold consensus proxy)
  - ensemble enc2 near boundary |enc2-0.5| < TH_BND (ensemble itself low-confidence)
  - >=1 of Sonnet/Haiku agrees with the student's direction (independent voter)
  - cap MAX_FLIP rows (highest student conf first)
GATE: write a CSV only if OOF evidence F1 > base 0.7101 AND test diff <= MAX_FLIP.
promise/quality/timeline untouched; no evidence->quality cascade. The distilled-evidence
column is the only change vs sub_hybrid_best_nohier.csv. Run: python -m esg.build_distill_conservative"""
import numpy as np
import pandas as pd

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import SUB_DIR, SUBMISSION_COLS, load_labeled, load_split, validate_submission
from esg.exp_evno import feat_score
from esg.metric import task_f1

EV_CLASSES = ["Yes", "No", "N/A"]
ACTIVE = {"Yes", "No"}
TH_CONF = 0.90    # student top-prob (avg of 10 fold-seed models) -> strong consensus proxy
TH_BND = 0.20     # ensemble low-confidence: enc2 in (0.30, 0.70)
MAX_FLIP = 15
CFG = "a0.7_T2.0"  # best evidence config from the sweep
HYBRID = "sub_hybrid_best_nohier.csv"


def select_flips(v18_ev, stud, enc2, son, hai, ids):
    """Return (newcol, list of (pos,id,from,to,conf,enc2,son,hai)) for kept conservative flips."""
    cand = []
    for i, rid in enumerate(ids):
        lab = v18_ev[i]
        if lab not in ACTIVE:
            continue                      # never touch N/A rows
        s_arg = EV_CLASSES[int(stud[i].argmax())]
        if s_arg not in ACTIVE or s_arg == lab:
            continue                      # only Yes<->No disagreements
        conf = float(stud[i].max())
        if conf < TH_CONF:
            continue                      # student must be very confident
        if abs(enc2[i] - 0.5) >= TH_BND:
            continue                      # ensemble must be UNsure
        se = son.get(str(rid), {}).get("evidence_status")
        he = hai.get(str(rid), {}).get("evidence_status")
        if not (se == s_arg or he == s_arg):
            continue                      # >=1 LLM must back the student's direction
        cand.append((i, rid, lab, s_arg, conf, float(enc2[i]), se, he))
    cand.sort(key=lambda x: -x[4])        # highest student confidence first
    kept = cand[:MAX_FLIP]
    newcol = np.array(v18_ev, dtype=object).copy()
    for i, rid, lab, s_arg, *_ in kept:
        newcol[i] = s_arg
    return newcol, kept, len(cand)


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    Z = np.load("runs/distill_students.npz")

    # --- OOF side: rebuild V18 evidence OOF + enc2 OOF + LLM OOF ---
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son_o, hai_o = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son_o, hai_o, do_pro=False, do_ev=True)
    v18_ev_oof = v18.reset_index(drop=True)["evidence_status"].to_numpy()
    enc2_oof = P[6]
    e0 = task_f1(df["evidence_status"], v18_ev_oof, "evidence_status", "with_na")

    oof_new, oof_kept, oof_cand = select_flips(
        v18_ev_oof, Z[f"{CFG}_ev_oof"], enc2_oof, son_o, hai_o, df["id"].tolist())
    e1 = task_f1(df["evidence_status"], oof_new, "evidence_status", "with_na")
    gold = df["evidence_status"].to_numpy()
    prec = np.mean([gold[i] == to for i, rid, lab, to, *_ in oof_kept]) if oof_kept else float("nan")

    print(f"base V18 evidence OOF F1 = {e0:.4f}")
    print(f"OOF conservative flips: candidates={oof_cand} kept={len(oof_kept)} "
          f"(cap {MAX_FLIP}) | flip precision on OOF gold = {prec:.3f}")
    print(f"OOF evidence F1 with flips = {e1:.4f}  (delta {e1 - e0:+.4f})")

    # --- TEST side: V18 evidence = hybrid evidence column; enc2 test; LLM test ---
    hyb = pd.read_csv(SUB_DIR / HYBRID, keep_default_na=False, dtype=str)
    assert (Z["te_ids"].astype(str) == hyb["id"].to_numpy()).all()
    assert (te["id"].astype(str).to_numpy() == hyb["id"].to_numpy()).all()
    TP = parts(te, "te")
    son_t, hai_t = load_lab("llm_fewshot_test_sonnet.json"), load_lab("llm_fewshot_test_haiku.json")
    v18_ev_te = hyb["evidence_status"].to_numpy()
    te_new, te_kept, te_cand = select_flips(
        v18_ev_te, Z[f"{CFG}_ev_te"], TP[6], son_t, hai_t, te["id"].tolist())
    te_diff = int((te_new != v18_ev_te).sum())
    print(f"\nTEST conservative flips: candidates={te_cand} kept={len(te_kept)} | diff vs V18 = {te_diff}")
    for i, rid, lab, to, conf, e2, se, he in te_kept:
        print(f"  id={rid} {lab}->{to} conf={conf:.3f} enc2={e2:.3f} son={se} hai={he}")

    # --- GATE ---
    ok = (e1 > e0) and (te_diff <= MAX_FLIP) and len(te_kept) > 0
    print(f"\nGATE: OOF>{e0:.4f}? {e1 > e0} | test_diff<={MAX_FLIP}? {te_diff <= MAX_FLIP} "
          f"| has_flips? {len(te_kept) > 0}  => {'WRITE' if ok else 'NO SUBMISSION'}")
    if not ok:
        print("No conservative candidate meets the bar -> do NOT submit. "
              "Final stays sub_hybrid_best_nohier.csv (0.6325114).")
        return
    sub = hyb.copy(); sub["evidence_status"] = te_new
    out = sub[SUBMISSION_COLS]
    probs = [p for p in validate_submission(out) if not p.startswith("hierarchy")]
    if probs:
        print("format problems:", probs); return
    (SUB_DIR / "sub_distill_conservative.csv").write_text(out.to_csv(index=False), encoding="utf-8")
    print(f"wrote sub_distill_conservative.csv ({te_diff} evidence flips vs V18; all else = hybrid)")
    print("LAST upload still reserved for sub_hybrid_best_nohier.csv (0.6325114) unless this probes higher.")


if __name__ == "__main__":
    main()
