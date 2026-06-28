"""Blend sweep + acceptance for the cross-fitted distillation student.

For evidence and quality SEPARATELY, sweep p_blend = (1-beta)*p_teacher + beta*p_student
over beta in {0.1,0.2,0.3,0.5,1.0} and every (alpha,T) config, argmax -> label, score
OOF Macro-F1 vs V18 evidence 0.7101 / V12 quality 0.4738. Report overall + per-fold F1,
delta, best (alpha,T,beta), test prediction diff count.

ACCEPT a task only if best OOF delta >= +0.004 AND >= 4/5 folds non-negative (the standing
conservative-detector bar; class-frequency/low-precision shifts do NOT transfer).
  evidence pass -> sub_distill_evidence_only.csv   (swap evidence col into the best file)
  + quality pass -> sub_distill_evidence_quality.csv (swap evidence AND quality cols)
The LAST upload always stays sub_hybrid_best_nohier.csv (0.6325114). Run:
  python -m esg.build_distill_eval"""
import numpy as np
import pandas as pd

from esg.build_distill import EV_CLASSES, GRID, Q_CLASSES, teacher_dists
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import SUB_DIR, SUBMISSION_COLS, load_labeled, load_split, validate_submission
from esg.exp_evno import feat_score
from esg.metric import task_f1

BETAS = [0.1, 0.2, 0.3, 0.5, 1.0]
BAR = 0.004
HYBRID = "sub_hybrid_best_nohier.csv"


def f1col(gold, pred, task):
    return task_f1(gold, pred, task, "with_na")


def sweep(task, classes, gold, fold, teacher, student, base_col, base_f1):
    """Return best (alpha,T,beta,f1,delta,folds) over the grid x betas for one task."""
    best = None
    cls = np.array(classes, dtype=object)
    base_arr = np.array(base_col, dtype=object)
    print(f"\n=== {task}  (baseline V-col F1 = {base_f1:.4f}) ===")
    for (alpha, T) in GRID:
        st = student[f"a{alpha}_T{T}"]
        for beta in BETAS:
            blend = (1 - beta) * teacher + beta * st
            pred = cls[blend.argmax(1)]
            f1 = f1col(gold, pred, task)
            folds = [round(f1col(gold[fold == ff], pred[fold == ff], task)
                           - f1col(gold[fold == ff], base_arr[fold == ff], task), 4)
                     for ff in sorted(set(fold))]
            nonneg = sum(d >= -1e-9 for d in folds)
            rec = (alpha, T, beta, f1, f1 - base_f1, folds, nonneg)
            if best is None or f1 > best[3]:
                best = rec
        # compact per-config line at its best beta
        bb = max(BETAS, key=lambda b: f1col(gold, cls[((1-b)*teacher + b*st).argmax(1)], task))
        bf = f1col(gold, cls[((1-bb)*teacher + bb*st).argmax(1)], task)
        print(f"  a{alpha} T{T}: best beta={bb} F1={bf:.4f} ({bf-base_f1:+.4f})")
    a, T, beta, f1, dlt, folds, nonneg = best
    print(f"  -> BEST a{a} T{T} beta={beta}: F1={f1:.4f} delta={dlt:+.4f} "
          f"folds={folds} nonneg={nonneg}/5")
    ok = dlt >= BAR and nonneg >= 4
    print(f"  -> {task}: {'PASS' if ok else 'discard'} (bar +{BAR}, >=4/5 folds)")
    return best, ok


def write_raw(df, name):
    out = df[SUBMISSION_COLS].copy()
    probs = [p for p in validate_submission(out) if not p.startswith("hierarchy")]
    if probs:
        print(f"  !! {name} format problems: {probs}"); return
    (SUB_DIR / name).write_text(out.to_csv(index=False), encoding="utf-8")
    print(f"  wrote {name}")


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    Z = np.load("runs/distill_students.npz")
    fold = Z["fold"]
    cfgs = {f"a{a}_T{T}": None for (a, T) in GRID}

    # --- baselines: V18 evidence OOF (0.7101) / V12 quality OOF (0.4738) ---
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    v18 = v18.reset_index(drop=True)
    ev_col = v18["evidence_status"].tolist()
    q_col = v12["evidence_quality"].tolist()
    e0 = f1col(df["evidence_status"], v18["evidence_status"], "evidence_status")
    q0 = f1col(df["evidence_quality"], v12["evidence_quality"], "evidence_quality")
    print(f"baselines: evidence {e0:.4f}  quality {q0:.4f}")

    # --- teacher OOF dists (forced to deployed labels) ---
    ev_t_oof, q_t_oof = teacher_dists(df, "oof", ev_col, q_col)
    stud_ev = {c: Z[f"{c}_ev_oof"] for c in cfgs}
    stud_q = {c: Z[f"{c}_q_oof"] for c in cfgs}

    gev = df["evidence_status"].to_numpy()
    gq = df["evidence_quality"].to_numpy()
    best_ev, ok_ev = sweep("evidence_status", EV_CLASSES, gev, fold, ev_t_oof, stud_ev, ev_col, e0)
    best_q, ok_q = sweep("evidence_quality", Q_CLASSES, gq, fold, q_t_oof, stud_q, q_col, q0)

    if not ok_ev and not ok_q:
        print("\nNEITHER task passes the bar -> DISCARD distillation. "
              "Final upload stays sub_hybrid_best_nohier.csv (0.6325114).")
        return

    # --- build test columns at the winning (alpha,T,beta) and the submission(s) ---
    # NOTE: the swap is intentionally hierarchy-RAW (per-column scoring) — re-applying the
    # cascade would recouple evidence/quality and lose the per-column gain (cf. build_hybrid).
    hyb = pd.read_csv(SUB_DIR / HYBRID, keep_default_na=False, dtype=str)
    assert (Z["te_ids"].astype(str) == hyb["id"].to_numpy()).all(), "te_ids != hybrid ids"
    assert (te["id"].astype(str).to_numpy() == hyb["id"].to_numpy()).all(), "test split != hybrid ids"
    ev_t_te, q_t_te = teacher_dists(te, "te", hyb["evidence_status"].tolist(),
                                    hyb["evidence_quality"].tolist())
    evc = np.array(EV_CLASSES, dtype=object); qc = np.array(Q_CLASSES, dtype=object)

    def ev_test_col():
        a, T, beta = best_ev[0], best_ev[1], best_ev[2]
        pred = evc[((1 - beta) * ev_t_te + beta * Z[f"a{a}_T{T}_ev_te"]).argmax(1)]
        nd = int((pred != hyb["evidence_status"].to_numpy()).sum())
        print(f"\nevidence test column: a{a} T{T} beta={beta}, {nd} rows differ from V18")
        return pred

    def q_test_col():
        a, T, beta = best_q[0], best_q[1], best_q[2]
        pred = qc[((1 - beta) * q_t_te + beta * Z[f"a{a}_T{T}_q_te"]).argmax(1)]
        nd = int((pred != hyb["evidence_quality"].to_numpy()).sum())
        print(f"quality test column: a{a} T{T} beta={beta}, {nd} rows differ from V12")
        return pred

    if ok_ev:
        sub = hyb.copy(); sub["evidence_status"] = ev_test_col()
        write_raw(sub, "sub_distill_evidence_only.csv")
        if ok_q:
            sub2 = sub.copy(); sub2["evidence_quality"] = q_test_col()
            write_raw(sub2, "sub_distill_evidence_quality.csv")
    elif ok_q:
        sub = hyb.copy(); sub["evidence_quality"] = q_test_col()
        write_raw(sub, "sub_distill_quality_only.csv")
    print("\nLAST upload remains sub_hybrid_best_nohier.csv (0.6325114) regardless.")


if __name__ == "__main__":
    main()
