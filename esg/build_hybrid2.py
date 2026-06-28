"""Column-level hybrid round 2 (no model/GPT/RAG/prior). Step1: audit current best
hybrid. Step2: candidate1 soft-hierarchy (promise cascade only). Step3: candidate2
no-hier best-columns. Report diff vs current best + violations + hash for each.
Best public per-task columns: promise=0.8077(V18/V12), evidence=V18(0.7083),
quality=V12(0.466), timeline=0.6358(V18). Run: python -m esg.build_hybrid2"""
import hashlib

import pandas as pd

from esg.data_utils import SUB_DIR, SUBMISSION_COLS, NA, validate_submission

COLS = SUBMISSION_COLS
DOWN = ["evidence_status", "evidence_quality", "verification_timeline"]


def load(name):
    return pd.read_csv(SUB_DIR / name, keep_default_na=False, dtype=str)


def h(df):
    return hashlib.md5(df[COLS].to_csv(index=False).encode()).hexdigest()[:12]


def hviol(df):
    pno = df["promise_status"] == "No"; eno = df["evidence_status"] == "No"
    return dict(
        ev_no_qual_set=int((eno & (df["evidence_quality"] != NA)).sum()),
        pro_no_down_set=int((pno & ((df["evidence_status"] != NA) | (df["evidence_quality"] != NA)
                                    | (df["verification_timeline"] != NA))).sum()),
        total=int((eno & (df["evidence_quality"] != NA)).sum()
                  + (pno & (df["evidence_status"] != NA)).sum()
                  + (pno & (df["evidence_quality"] != NA)).sum()
                  + (pno & (df["verification_timeline"] != NA)).sum()))


def diff(a, b):
    return int((a[list(COLS[1:])].values != b[list(COLS[1:])].values).any(1).sum())


def writeraw(df, name):
    probs = [p for p in validate_submission(df[COLS]) if not p.startswith("hierarchy")]
    if probs:
        print(f"  !! format problems {probs}"); return
    (SUB_DIR / name).write_text(df[COLS].to_csv(index=False), encoding="utf-8")
    print(f"  wrote {name}")


def main():
    cur = load("sub_hybrid_best_nohier.csv")
    v18 = load("sub_v18_committee_evidence_only.csv")
    v12 = load("sub_v12_promise_no_cascade.csv")

    print("=== STEP 1: audit current best hybrid (sub_hybrid_best_nohier.csv) ===")
    nan = int(cur.isna().sum().sum()); empty = int((cur.apply(lambda c: c.str.strip().eq("")).sum().sum()))
    print(f"  N/A is string: {'YES' if nan==0 and (cur=='N/A').values.any() else 'CHECK'} (NaN cells={nan}, empty={empty})")
    print(f"  hierarchy violations: {hviol(cur)}")
    print(f"  current hybrid md5={h(cur)}  public=0.6325114")

    # STEP 2: candidate 1 — soft hierarchy (promise cascade only, NO evidence cascade)
    print("\n=== STEP 2: candidate1 hybrid_soft_hierarchy ===")
    c1 = v18.copy()
    c1["evidence_quality"] = v12["evidence_quality"].values   # public-best quality column
    pno = c1["promise_status"] == "No"                        # apply promise cascade only
    for col in DOWN:
        c1.loc[pno, col] = NA
    print(f"  diff vs current best = {diff(c1, cur)} | violations={hviol(c1)} | md5={h(c1)}")
    writeraw(c1, "sub_hybrid_soft_hierarchy.csv")

    # STEP 3: candidate 2 — no hierarchy, best columns per task
    print("\n=== STEP 3: candidate2 hybrid_nohier_best_columns ===")
    c2 = v18.copy()                                           # promise/evidence/timeline best = V18
    c2["evidence_quality"] = v12["evidence_quality"].values   # quality best = V12
    print(f"  diff vs current best = {diff(c2, cur)} | violations={hviol(c2)} | md5={h(c2)}")
    writeraw(c2, "sub_hybrid_nohier_best_columns.csv")

    print("\n=== verdict ===")
    d1, d2 = diff(c1, cur), diff(c2, cur)
    if d1 == 0 and d2 == 0:
        print("Both candidates are IDENTICAL to the current best hybrid (0.6325) — the current file ALREADY")
        print("is best-per-column with promise-cascade applied + evidence-cascade off. Uploading either =")
        print("uploading the same 0.6325 again. No new score possible from column recombination. Keep current.")
    else:
        print(f"candidate1 differs by {d1} rows, candidate2 by {d2} rows — see counts above to decide.")


if __name__ == "__main__":
    main()
