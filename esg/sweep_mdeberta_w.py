"""Aggressive-blend w-sweep for a rank-3 push: given the WINNING ep3 mDeBERTa npz, report for
each blend weight w the OOF gain, flips, and rescue-precision -- so we pick the HIGHEST w that
still keeps rescue-precision >= 0.65 (more high-precision flips = more evidence gain, betting the
over-transfer that gave +0.0017 OOF -> +0.0030 public holds). With a 2nd arg it WRITES that w's
submission. Run: python -m esg.sweep_mdeberta_w runs/mdeberta_evidence_out.npz [w_to_write]"""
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
HYBRID = "sub_hybrid_best_nohier.csv"
WS = [0.10, 0.14, 0.16, 0.17, 0.18, 0.19, 0.20, 0.21, 0.22, 0.23, 0.24, 0.25, 0.27, 0.30]
NPZ = sys.argv[1] if len(sys.argv) > 1 else "runs/mdeberta_evidence_out.npz"
W_WRITE = float(sys.argv[2]) if len(sys.argv) > 2 else None


def lab(p, m, w):
    return np.array(EV, dtype=object)[((1 - w) * p + w * m).argmax(1)]


def main():
    df = load_labeled().reset_index(drop=True); te = load_split("test")
    Z = np.load(NPZ, allow_pickle=True)
    assert (Z["ids"].astype(str) == df["id"].astype(str).to_numpy()).all()
    pm_oof, pm_te = Z["oof_probs"], Z["test_probs"]
    print(f"mDeBERTa npz: best={Z['best_config']} OOF macro3={float(Z['macro3']):.4f}")

    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18 = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)[0].reset_index(drop=True)
    pb_oof, _ = teacher_dists(df, "oof", v18["evidence_status"].tolist(), v12["evidence_quality"].tolist())
    hyb = pd.read_csv(SUB_DIR / HYBRID, keep_default_na=False, dtype=str)
    pb_te, _ = teacher_dists(te, "te", hyb["evidence_status"].tolist(), hyb["evidence_quality"].tolist())
    gold = df["evidence_status"].to_numpy()
    base_lab = np.array(EV, dtype=object)[pb_oof.argmax(1)]
    base_f1 = task_f1(df["evidence_status"], base_lab, "evidence_status", "with_na")
    hyb_ev = hyb["evidence_status"].to_numpy()
    print(f"V18 base OOF evidence F1 = {base_f1:.4f}\n")
    print(f"  {'w':>5s} {'oofF1':>7s} {'dOOF':>8s} {'flips':>5s} {'resc':>4s} {'broke':>5s} {'rprec':>5s} {'testdiff':>8s}")
    for w in WS:
        bl = lab(pb_oof, pm_oof, w)
        f1 = task_f1(df["evidence_status"], bl, "evidence_status", "with_na")
        flips = bl != base_lab
        resc = int((flips & (base_lab != gold) & (bl == gold)).sum())
        broke = int((flips & (base_lab == gold) & (bl != gold)).sum())
        rp = resc / max(int(flips.sum()), 1)
        td = int((lab(pb_te, pm_te, w) != hyb_ev).sum())
        mark = " <= pick? (rprec>=0.65)" if rp >= 0.65 and f1 > base_f1 else ""
        print(f"  {w:>5.2f} {f1:>7.4f} {f1-base_f1:>+8.4f} {int(flips.sum()):>5d} {resc:>4d} {broke:>5d} {rp:>5.2f} {td:>8d}{mark}")

    if W_WRITE is not None:
        test_lab = lab(pb_te, pm_te, W_WRITE)
        sub = hyb.copy(); sub["evidence_status"] = test_lab
        out = sub[SUBMISSION_COLS]
        if [p for p in validate_submission(out) if not p.startswith("hierarchy")]:
            print("format problems"); return
        path = SUB_DIR / "sub_mdeberta_evidence_aggressive.csv"
        path.write_text(out.to_csv(index=False), encoding="utf-8")
        nd = int((test_lab != hyb_ev).sum())
        print(f"\nwrote sub_mdeberta_evidence_aggressive.csv at w={W_WRITE} | {nd} evidence flips vs rank-4 | "
              f"hierViol {sum(hierarchy_violations(sub).values())} | MD5 {hashlib.md5(path.read_bytes()).hexdigest()}")
        print("(compare to rank-4 0.6333961; only probe if you judge the extra flips high-precision)")


if __name__ == "__main__":
    main()
