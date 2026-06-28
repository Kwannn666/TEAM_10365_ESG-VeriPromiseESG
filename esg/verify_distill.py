"""Quick integrity check of sub_distill_evidence_only.csv vs the hybrid best:
confirm ONLY evidence_status changed, ids aligned, format legal. Run: python -m esg.verify_distill"""
import pandas as pd

from esg.data_utils import SUB_DIR, SUBMISSION_COLS, validate_submission

h = pd.read_csv(SUB_DIR / "sub_hybrid_best_nohier.csv", keep_default_na=False, dtype=str)
d = pd.read_csv(SUB_DIR / "sub_distill_evidence_only.csv", keep_default_na=False, dtype=str)
print("rows:", len(d), "| ids match:", bool((d["id"].values == h["id"].values).all()))
for c in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
    print(f"  {c:24s} changed vs hybrid = {int((d[c].values != h[c].values).sum())}")
print("evidence dist hybrid(V18):", dict(h["evidence_status"].value_counts()))
print("evidence dist distill   :", dict(d["evidence_status"].value_counts()))
probs = [p for p in validate_submission(d[SUBMISSION_COLS]) if not p.startswith("hierarchy")]
print("format problems (non-hier):", probs if probs else "NONE - valid")
