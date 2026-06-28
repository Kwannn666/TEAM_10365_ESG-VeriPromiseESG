"""Per-column independent optimization (enabled by the per-task-independent scoring
discovery). Now that quality is taken from a SEPARATE column (V12), the evidence column
can be optimized for evidence-macro-F1 ALONE (more aggressive evidence-No, no quality
cascade penalty). Same for promise. Measure per-task OOF macro-F1 across aggressiveness
levels; the column maximizing its OWN task F1 may beat V18's evidence(0.7083)/promise.
Run: python -m esg.build_percol_opt"""
import numpy as np

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import NA, load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1


def main():
    df = load_labeled().reset_index(drop=True)
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    ids = df["id"].tolist()
    enc2 = P[6]; enc1 = P[4]
    s_e = np.array([son.get(str(i), {}).get("evidence_status") == "No" for i in ids])
    h_e = np.array([hai.get(str(i), {}).get("evidence_status") == "No" for i in ids])
    s_p = np.array([son.get(str(i), {}).get("promise_status") == "No" for i in ids])
    h_p = np.array([hai.get(str(i), {}).get("promise_status") == "No" for i in ids])

    # ---- EVIDENCE column: vary evidence-No aggressiveness, measure evidence-macro-F1 alone ----
    v18, _, _ = committee_flip(v12, ids, enc1, enc2, son, hai, do_pro=False, do_ev=True)
    base_ev = task_f1(df["evidence_status"], v18["evidence_status"], "evidence_status", "with_na")
    print(f"V18 evidence-macro-F1 (OOF) = {base_ev:.4f}  (public 0.7083)")
    cand = v12["evidence_status"].to_numpy() == "Yes"
    votes = (enc2 < 0.5).astype(int) + s_e.astype(int) + h_e.astype(int)
    print("evidence column aggressiveness (evidence-F1 alone, quality cascade IGNORED):")
    for rule, tag in [(votes >= 3, ">=3 (strict)"), (votes >= 2, ">=2 (=V18)"), (votes >= 1, ">=1 (union)"),
                      (s_e, "Sonnet-No"), (s_e | h_e, "S or H No"), ((s_e | h_e) & (enc2 < 0.65), "S|H No & enc<0.65")]:
        E = v12["evidence_status"].to_numpy().copy()
        E[cand & rule] = "No"
        f = task_f1(df["evidence_status"], E, "evidence_status", "with_na")
        print(f"  {tag:22s} flips={int((cand&rule).sum()):3d}  evidence-F1={f:.4f}  ({f-base_ev:+.4f})")

    # ---- PROMISE column: vary promise-No aggressiveness, measure promise-macro-F1 alone ----
    base_pr = task_f1(df["promise_status"], v12["promise_status"], "promise_status", "with_na")
    print(f"\nV18/V12 promise-macro-F1 (OOF) = {base_pr:.4f}  (public 0.8077)")
    pcand = v12["promise_status"].to_numpy() == "Yes"
    pvotes = (enc1 < 0.5).astype(int) + s_p.astype(int) + h_p.astype(int)
    print("promise column aggressiveness (promise-F1 alone, cascade IGNORED):")
    for rule, tag in [(pvotes >= 2, ">=2"), (pvotes >= 1, ">=1 (union)"), (s_p & h_p, "S&H No"),
                      (s_p | h_p, "S|H No"), ((s_p | h_p) & (enc1 < 0.6), "S|H No & enc<0.6")]:
        Pr = v12["promise_status"].to_numpy().copy()
        Pr[pcand & rule] = "No"
        f = task_f1(df["promise_status"], Pr, "promise_status", "with_na")
        print(f"  {tag:22s} flips={int((pcand&rule).sum()):3d}  promise-F1={f:.4f}  ({f-base_pr:+.4f})")

    print("\n-> any column with per-task F1 clearly above base could lift the hybrid past 0.6325 "
          "(weighted: evidence x0.30, promise x0.20). Probe the best on public.")


if __name__ == "__main__":
    main()
