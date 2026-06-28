"""V29 = V18 flip auditor / rollback (free, local). V18 added evidence Yes->No committee
flips on top of V12. Rank those flips by WEAKNESS (encoder still leans Yes / fewer
No-votes) and roll back the weakest k (restore V12 evidence=Yes + V12 quality). Tests
k=5/10/15. Only touches the V18-flipped rows; nothing else. Accept iff OOF over V18 >
+0.0020. Run: python -m esg.build_v29_rollback"""
import numpy as np

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1, weighted_score

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]


def main():
    df = load_labeled().reset_index(drop=True)
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    v18 = v18.reset_index(drop=True)
    base = weighted_score(df, v18, "with_na")[0]

    flip = np.where((v12["evidence_status"].to_numpy() == "Yes") &
                    (v18["evidence_status"].to_numpy() == "No"))[0]
    ids = df["id"].tolist()
    enc2 = P[6]
    s_no = np.array([son.get(str(ids[i]), {}).get("evidence_status") == "No" for i in flip])
    h_no = np.array([hai.get(str(ids[i]), {}).get("evidence_status") == "No" for i in flip])
    novotes = (enc2[flip] < 0.5).astype(int) + s_no.astype(int) + h_no.astype(int)
    # weakness: fewer No-votes, and higher enc2 (encoder leans Yes) = weaker flip
    weakness = -novotes + enc2[flip]  # higher = weaker
    order = flip[np.argsort(-weakness)]  # weakest first
    print(f"V18 OOF base = {base:.5f} | V18 evidence flips on OOF = {len(flip)}")

    g = df["evidence_status"].to_numpy()
    print("flip precision (gold=No):", f"{int((g[flip]=='No').sum())}/{len(flip)} = {(g[flip]=='No').mean():.1%}")

    for k in (5, 10, 15, 20):
        full = v18.copy()
        E = full["evidence_status"].to_numpy().copy(); Q = full["evidence_quality"].to_numpy().copy()
        roll = order[:k]
        E[roll] = v12["evidence_status"].to_numpy()[roll]   # back to Yes
        Q[roll] = v12["evidence_quality"].to_numpy()[roll]  # restore clarity
        full["evidence_status"], full["evidence_quality"] = E, Q
        inc = weighted_score(df, full, "with_na")[0] - base
        # how many of the rolled-back flips were actually WRONG (gold=Yes) = good to roll back
        wrong_rolled = int((g[roll] != "No").sum())
        print(f"rollback weakest {k:2d}: OOF over V18 = {inc:+.5f} | of these {k}, "
              f"{wrong_rolled} were wrong flips (good to undo), {k-wrong_rolled} were correct (bad to undo)")

    print("\n-> rollback only helps if the weakest flips are the WRONG ones. If best inc <= +0.0020, "
          "the weak/strong ranking doesn't separate wrong from correct flips -> V18 stays.")


if __name__ == "__main__":
    main()
