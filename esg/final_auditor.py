"""Final submission auditor — zero-risk rank protection. Validates the V18 submission
against every official format rule so a malformed file can't zero your score. Checks:
read-back with keep_default_na=False, columns, 2000 rows, ids 12001-14000 in order,
legal class values, hierarchy consistency, no empties, per-task distribution sanity,
and the file md5. Run: python -m esg.final_auditor"""
import hashlib

import pandas as pd

from esg.data_utils import ACTIVE_CLASSES, NA, SUB_DIR, SUBMISSION_COLS, validate_submission

FINAL = SUB_DIR / "sub_v18_committee_evidence_only.csv"


def main():
    print(f"=== FINAL SUBMISSION AUDIT: {FINAL.name} ===")
    if not FINAL.exists():
        print("!! FILE MISSING — rebuild V18 (python -m esg.build_v18_committee) before submitting.")
        return
    # read EXACTLY as a scorer would, with N/A kept literal (the bug we hit before)
    sub = pd.read_csv(FINAL, keep_default_na=False, dtype=str)
    problems = validate_submission(sub)

    print(f"rows = {len(sub)} (need 2000)")
    print(f"columns = {list(sub.columns)}")
    ids_ok = [str(x) for x in sub['id']] == [str(i) for i in range(12001, 14001)]
    print(f"ids 12001..14000 in order: {ids_ok}")
    # NaN / empty scan (the keep_default_na trap)
    n_empty = int((sub.astype(str).apply(lambda c: c.str.strip().eq('')).sum().sum()))
    n_nan = int(sub.isna().sum().sum())
    print(f"empty cells = {n_empty} | NaN cells = {n_nan} (both must be 0; N/A must be literal 'N/A')")

    print("\nper-task value counts:")
    for c in SUBMISSION_COLS[1:]:
        vc = sub[c].value_counts().to_dict()
        allowed = (set(ACTIVE_CLASSES.get(c, [])) | {NA, 'Yes', 'No'})
        bad = set(sub[c].unique()) - allowed
        print(f"  {c:24s} {vc}{'  !! illegal: ' + str(bad) if bad else ''}")

    # hierarchy spot-check
    pno = sub['promise_status'] == 'No'
    eno = sub['evidence_status'] == 'No'
    h1 = int(((pno) & (sub['evidence_status'] != NA)).sum())
    h2 = int(((pno) & (sub['evidence_quality'] != NA)).sum())
    h3 = int(((pno) & (sub['verification_timeline'] != NA)).sum())
    h4 = int(((eno) & (sub['evidence_quality'] != NA)).sum())
    print(f"\nhierarchy violations: promise=No w/ evidence set={h1}, quality set={h2}, timeline set={h3}; "
          f"evidence=No w/ quality set={h4}")

    md5 = hashlib.md5(FINAL.read_bytes()).hexdigest()
    print(f"\nfile md5 = {md5}")
    if problems:
        print("RESULT: ✗ NOT SUBMISSION-READY:\n  " + "\n  ".join(problems))
    else:
        print("RESULT: ✓ SUBMISSION-READY — valid per official format. This is the file to keep as your"
              " LAST upload before 6/17 (it decides your Private LB rank).")


if __name__ == "__main__":
    main()
