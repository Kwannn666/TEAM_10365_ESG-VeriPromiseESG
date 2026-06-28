"""Evaluate the Qwen evidence model as an INCREMENTAL signal over the current rank-4 (not V18),
per GPT's stricter gate. Steps: (1) nested LOFO blend of Qwen over V18 -> Qwen rescue-precision +
OOF gain (with the rescue DENOMINATOR shown, not just the ratio); (2) compute Qwen's test flips and
overlap them with the rank-4 mDeBERTa flips -> only NEW (non-overlapping) flips add value; (3) build
the combined candidate = rank-4 evidence + Qwen's NEW high-precision flips. Writes sub_qwen_combined.csv
only if Qwen passes (rescue>=0.60 on a non-trivial denominator, rescued>broke, 4/5 folds, >=3 NEW test
flips, no N/A drift). Run: python -m esg.build_qwen_combined [runs/qwen_evidence_out.npz]"""
import hashlib
import sys

import numpy as np
import pandas as pd

from esg.build_distill import teacher_dists
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import SUB_DIR, SUBMISSION_COLS, hierarchy_violations, load_labeled, load_split, validate_submission
from esg.exp_evno import feat_score
from esg.metric import task_f1

EV = ["Yes", "No", "N/A"]
GRID_W = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
HYBRID = "sub_hybrid_best_nohier.csv"
RANK4 = "sub_rank4_06333961_mdeberta_evidence_LOCKED.csv"
NPZ = sys.argv[1] if len(sys.argv) > 1 else "runs/qwen27b_evidence_out.npz"


def lab(p, m, w):
    return np.array(EV, dtype=object)[((1 - w) * p + w * m).argmax(1)]


def f1(gold, pred, sub=None):
    if sub is not None:
        gold, pred = gold[sub], pred[sub]
    return task_f1(gold, pred, "evidence_status", "with_na")


def main():
    df = load_labeled().reset_index(drop=True); te = load_split("test")
    Z = np.load(NPZ, allow_pickle=True)
    assert (Z["ids"].astype(str) == df["id"].astype(str).to_numpy()).all()
    fold = Z["fold"]; pm_oof, pm_te = Z["oof_probs"], Z["test_probs"]
    print(f"Qwen npz: {Z['best_config']} OOF macro3={float(Z['macro3']):.4f}")

    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18 = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)[0].reset_index(drop=True)
    pb_oof, _ = teacher_dists(df, "oof", v18["evidence_status"].tolist(), v12["evidence_quality"].tolist())
    hyb = pd.read_csv(SUB_DIR / HYBRID, keep_default_na=False, dtype=str)
    pb_te, _ = teacher_dists(te, "te", hyb["evidence_status"].tolist(), hyb["evidence_quality"].tolist())
    gold = df["evidence_status"].to_numpy()
    base = np.array(EV, dtype=object)[pb_oof.argmax(1)]; base_f1 = f1(gold, base)
    print(f"V18 base OOF F1 = {base_f1:.4f}")

    # nested w for Qwen over V18
    blended = base.copy(); wpf = {}
    for fl in sorted(set(fold)):
        oth = fold != fl; held = fold == fl
        best = (-1, 0.0)
        for w in GRID_W:
            s = f1(gold, lab(pb_oof, pm_oof, w), oth)
            if s > best[0]:
                best = (s, w)
        wpf[int(fl)] = best[1]; blended[held] = lab(pb_oof, pm_oof, best[1])[held]
    bf1 = f1(gold, blended); w_final = float(np.median(list(wpf.values())))
    flips = blended != base
    resc = int((flips & (base != gold) & (blended == gold)).sum())
    broke = int((flips & (base == gold) & (blended != gold)).sum())
    rp = resc / max(int(flips.sum()), 1)
    perfold = [round(f1(gold, blended, fold == fl) - f1(gold, base, fold == fl), 4) for fl in sorted(set(fold))]
    npos = sum(d >= 0 for d in perfold)
    print(f"Qwen-over-V18: w={w_final} OOF {base_f1:.4f}->{bf1:.4f} ({bf1-base_f1:+.4f}) | "
          f"flips={int(flips.sum())} rescued={resc} broke={broke} rescue-prec={rp:.2f} (denom={int(flips.sum())}) | folds {perfold} ({npos}/5)")

    # --- test side: overlap Qwen flips with the rank-4 mDeBERTa flips ---
    r4 = pd.read_csv(SUB_DIR / RANK4, keep_default_na=False, dtype=str)
    r4_ev = r4["evidence_status"].to_numpy(); hyb_ev = hyb["evidence_status"].to_numpy()
    mdeberta_flips = set(np.where(r4_ev != hyb_ev)[0])           # rank-4's evidence flips vs hybrid
    qwen_te = lab(pb_te, pm_te, w_final)
    qwen_flips = set(np.where(qwen_te != hyb_ev)[0])
    overlap = qwen_flips & mdeberta_flips
    new = qwen_flips - mdeberta_flips
    print(f"\ntest: mDeBERTa(rank4) flips={len(mdeberta_flips)} | Qwen flips={len(qwen_flips)} | "
          f"overlap={len(overlap)} | NEW(Qwen-only)={len(new)}")

    # combined = rank-4 evidence + Qwen's NEW flips
    comb = r4_ev.copy()
    for i in new:
        comb[i] = qwen_te[i]
    n_na = (comb == "N/A").mean() - (r4_ev == "N/A").mean()

    gates = {
        "Qwen rescue>=0.60": rp >= 0.60,
        "rescued>broke": resc > broke,
        "denom>=6 (not tiny)": int(flips.sum()) >= 6,
        "Qwen OOF>V18": bf1 > base_f1,
        "4/5 folds non-neg": npos >= 4,
        ">=3 NEW test flips": len(new) >= 3,
        "N/A drift<0.5% vs rank4": abs(n_na) < 0.005,
    }
    print("\n=== GATES (Qwen incremental over rank-4) ===")
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("NOTE: 1 seed only -> 'both seeds' robustness UNVERIFIED; if borderline, re-run with seed 2026 before trusting.")
    if not all(gates.values()):
        print("\n-> Qwen does NOT clear the stricter gate. KEEP rank-4 (sub_rank4_06333961...). Do not submit Qwen.")
        return
    sub = hyb.copy(); sub["evidence_status"] = comb
    out = sub[SUBMISSION_COLS]
    if [p for p in validate_submission(out) if not p.startswith("hierarchy")]:
        print("format problems"); return
    path = SUB_DIR / "sub_qwen_combined.csv"
    path.write_text(out.to_csv(index=False), encoding="utf-8")
    tot_diff = int((comb != hyb_ev).sum())
    print(f"\nwrote sub_qwen_combined.csv | combined evidence flips vs hybrid={tot_diff} "
          f"(rank4 {len(mdeberta_flips)} + Qwen-new {len(new)}) | hierViol {sum(hierarchy_violations(sub).values())} "
          f"| MD5 {hashlib.md5(path.read_bytes()).hexdigest()}")
    print("compare public to rank-4 0.6333961; if <= , revert to sub_rank4_06333961...")


if __name__ == "__main__":
    main()
