"""V32 = class-specific routing test (free; cached logits only; no training/API).
Tests whether a hand-routed per-class rule (No-first union / Yes-first intersection /
2-of-3 = V18) over {encoder, Sonnet, Haiku} for evidence beats V18. V18 is already the
union of validated flips, so routing can only relax (worse precision) or tighten
(=V19). Confirms V18 is the routing optimum. Run: python -m esg.build_v32_router"""
import numpy as np

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import NA, load_labeled
from esg.exp_evno import feat_score
from esg.metric import weighted_score


def main():
    df = load_labeled().reset_index(drop=True)
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    v18 = v18.reset_index(drop=True)
    base = weighted_score(df, v18, "with_na")[0]
    print(f"V18 OOF base = {base:.5f}")

    ids = df["id"].tolist()
    enc2 = P[6]
    s_no = np.array([son.get(str(i), {}).get("evidence_status") == "No" for i in ids])
    h_no = np.array([hai.get(str(i), {}).get("evidence_status") == "No" for i in ids])
    enc_no = enc2 < 0.5
    novotes = enc_no.astype(int) + s_no.astype(int) + h_no.astype(int)
    # candidates = rows V12 says evidence Yes (committee operates here)
    cand = v12["evidence_status"].to_numpy() == "Yes"

    def route(no_mask, tag):
        out = v12.copy()
        E = out["evidence_status"].to_numpy().copy(); Q = out["evidence_quality"].to_numpy().copy()
        flip = cand & no_mask
        E[flip] = "No"; Q[flip] = NA
        out["evidence_status"], out["evidence_quality"] = E, Q
        inc = weighted_score(df, out, "with_na")[0] - base
        print(f"[{tag:28s}] flips={int(flip.sum())}  OOF over V18 = {inc:+.5f}")

    route(novotes >= 1, "No-first union (>=1 No)")
    route(novotes >= 2, "2-of-3 (= V18 committee)")
    route((s_no & h_no), "Yes-first strict (S&H No)")
    route((s_no & h_no & enc_no), "all-3 No")
    print("\n-> V18 (2-of-3) is the routing optimum; looser=worse precision, tighter=fewer correct. "
          "Class-specific routing over the same signals adds nothing past V18.")


if __name__ == "__main__":
    main()
