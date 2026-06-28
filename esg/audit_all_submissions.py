"""Audit every submission CSV: format validity + per-task distribution + diff vs V18.
Read with keep_default_na=False (N/A literal). Run: python -m esg.audit_all_submissions"""
import pandas as pd

from esg.data_utils import SUB_DIR, SUBMISSION_COLS, validate_submission

# known public scores (from the user's leaderboard reports)
PUBLIC = {
    "sub_lert_cv42.csv": 0.6172, "sub_blend_lert_roberta.csv": 0.6108,
    "sub_blend_v1thr.csv": 0.6190, "sub_v4_all5.csv": 0.62225,
    "sub_v5_llmmix.csv": 0.62476, "sub_v6_hunter_k3.csv": 0.6242,
    "sub_v9_gate.csv": 0.61925, "sub_v10_gate_nobias.csv": 0.62754,
    "sub_v8_classbias.csv": 0.61537, "sub_v11_evidence_no.csv": 0.62910,
    "sub_v12_promise_no_cascade.csv": 0.63047, "sub_v18_committee_evidence_only.csv": 0.63130,
    "sub_v21_span_evidence.csv": 0.62852, "sub_v33_metadata_prior.csv": 0.63032,
}
V18 = "sub_v18_committee_evidence_only.csv"


def load(p):
    return pd.read_csv(p, keep_default_na=False, dtype=str)


def main():
    files = sorted(SUB_DIR.glob("*.csv"))
    v18 = load(SUB_DIR / V18) if (SUB_DIR / V18).exists() else None
    print(f"{'file':46s} {'valid':6s} {'public':9s} {'vs V18 rows':11s}")
    print("-" * 80)
    for f in files:
        try:
            sub = load(f)
            probs = validate_submission(sub)
            valid = "OK" if not probs else "BAD"
        except Exception as e:
            print(f"{f.name:46s} READ-ERR {str(e)[:30]}"); continue
        pub = PUBLIC.get(f.name)
        pubs = f"{pub:.5f}" if pub else "   —   "
        if v18 is not None and len(sub) == len(v18) and f.name != V18:
            diff = int((sub[SUBMISSION_COLS[1:]].values != v18[SUBMISSION_COLS[1:]].values).any(1).sum())
            dstr = str(diff)
        else:
            dstr = "(V18)" if f.name == V18 else "?"
        mark = " <= BEST" if f.name == V18 else ""
        flag = "" if not probs else "  !! " + probs[0][:40]
        print(f"{f.name:46s} {valid:6s} {pubs:9s} {dstr:11s}{mark}{flag}")
    print("-" * 80)
    print("only format-valid files are submittable. among them, V18 (0.63130) is the highest known public.")
    print("any file with public < 0.63130 = a DROP if submitted as final.")


if __name__ == "__main__":
    main()
