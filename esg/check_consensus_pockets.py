"""GPT probe (highest-EV, proven mechanism): Evidence N/A->Yes high-purity pocket via STRICT
2-seed mDeBERTa consensus. Flip base=N/A -> Yes ONLY when BOTH mDeBERTa seeds' blended argmax
= Yes AND the base is low-confidence (top1-top2 margin small). Sweep (w, margin); report rescue
-precision(+denom), nested evidence dF1, per-fold, OOF/test flips and how many test flips are NEW
vs the deployed 4. No training; uses runs/mdeberta_evidence_out.npz. Gate (GPT): dF1>=+0.002,
4/5 folds non-neg, rescue>=0.65, +2..10 NEW test flips. Run: python -m esg.check_consensus_pockets"""
import numpy as np
import pandas as pd

from esg.build_distill import teacher_dists
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import SUB_DIR, load_labeled, load_split
from esg.exp_evno import feat_score
from esg.metric import task_f1

EV = ["Yes", "No", "N/A"]
HYB = "sub_hybrid_best_nohier.csv"
SAFE = "sub_mdeberta_evidence_blend.csv"
WS = [0.10, 0.15, 0.20, 0.25, 0.30]
MARGINS = [0.15, 0.30, 0.50, 1.0]   # base top1-top2 margin <= thr := "low-confidence"


def f1(gold, pred, sub=None):
    if sub is not None:
        gold, pred = gold[sub], pred[sub]
    return task_f1(gold, pred, "evidence_status", "with_na")


def pocket(pb, seeds, w, margin):
    """N/A->Yes only, gated by (base low-conf) AND (both seeds' blend -> Yes)."""
    base = pb.argmax(1)
    s = np.sort(pb, 1)
    lowconf = (s[:, -1] - s[:, -2]) <= margin
    agree_yes = np.ones(len(pb), bool)
    for sp in seeds:
        agree_yes &= (((1 - w) * pb + w * sp).argmax(1) == 0)
    flip = lowconf & agree_yes & (base == 2)           # base N/A -> Yes
    out = base.copy(); out[flip] = 0
    return np.array(EV, dtype=object)[out], flip


def main():
    df = load_labeled().reset_index(drop=True); te = load_split("test")
    Z = np.load("runs/mdeberta_evidence_out.npz", allow_pickle=True)
    assert (Z["ids"].astype(str) == df["id"].astype(str).to_numpy()).all()
    fold = Z["fold"]; oof_s = Z["oof_by_seed"]; te_s = Z["test_by_seed"]
    ns = oof_s.shape[0]

    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18 = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)[0].reset_index(drop=True)
    pb_oof, _ = teacher_dists(df, "oof", v18["evidence_status"].tolist(), v12["evidence_quality"].tolist())
    hyb = pd.read_csv(SUB_DIR / HYB, keep_default_na=False, dtype=str)
    pb_te, _ = teacher_dists(te, "te", hyb["evidence_status"].tolist(), hyb["evidence_quality"].tolist())
    gold = df["evidence_status"].to_numpy()
    base_lab = np.array(EV, dtype=object)[pb_oof.argmax(1)]; base_f1 = f1(gold, base_lab)

    safe = pd.read_csv(SUB_DIR / SAFE, keep_default_na=False, dtype=str)
    deployed = set(np.where(safe["evidence_status"].to_numpy() != hyb["evidence_status"].to_numpy())[0])
    so, st = [oof_s[i] for i in range(ns)], [te_s[i] for i in range(ns)]
    print(f"base OOF evidence F1 = {base_f1:.4f} | mDeBERTa seeds = {ns} | deployed test flips = {len(deployed)}")
    print(f"{'w':>5}{'margin':>7}{'OOF dF1':>9}{'flips':>6}{'resc':>5}{'broke':>6}{'rprec':>6}  {'per-fold':>28}  {'testNEW':>8}")
    any_pass = False
    for w in WS:
        for mg in MARGINS:
            lab_o, flip = pocket(pb_oof, so, w, mg)
            fo = f1(gold, lab_o)
            resc = int((flip & (base_lab != gold) & (lab_o == gold)).sum())
            broke = int((flip & (base_lab == gold) & (lab_o != gold)).sum())
            rp = resc / max(int(flip.sum()), 1)
            pf = [round(f1(gold, lab_o, fold == fl) - f1(gold, base_lab, fold == fl), 4) for fl in sorted(set(fold))]
            npos = sum(d >= 0 for d in pf)
            _, flip_te = pocket(pb_te, st, w, mg)
            new_te = set(np.where(flip_te)[0]) - deployed
            ok = (fo - base_f1) >= 0.002 and npos >= 4 and rp >= 0.65 and 2 <= len(new_te) <= 10 and resc > broke
            any_pass = any_pass or ok
            mark = "  <== PASS" if ok else ""
            print(f"{w:>5}{mg:>7}{fo-base_f1:>+9.4f}{int(flip.sum()):>6}{resc:>5}{broke:>6}{rp:>6.2f}  {str(pf):>28}  {len(new_te):>8}{mark}")
    print(f"\nGPT gate (dF1>=+0.002, 4/5 folds, rescue>=0.65, +2..10 NEW test flips, resc>broke): "
          f"{'SOME CONFIG PASSES -> worth a nested confirm' if any_pass else 'NO CONFIG PASSES -> pocket exhausted, keep 0.6334'}")


if __name__ == "__main__":
    main()
