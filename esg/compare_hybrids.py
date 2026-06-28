"""Identify the per-column source of each hybrid/candidate file, compute its expected
per-column public weighted score, flag hierarchy violations, and diff vs the 0.6325 best.
Decides which (if any) un-uploaded file could match/beat sub_hybrid_best_nohier.csv.
Run: python -m esg.compare_hybrids"""
import hashlib

import pandas as pd

from esg.data_utils import SUB_DIR, hierarchy_violations

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]
W = {"promise_status": 0.20, "evidence_status": 0.30, "evidence_quality": 0.35, "verification_timeline": 0.15}
# known public per-task scores per source version
PUB = {
    "v18": dict(promise_status=0.8077, evidence_status=0.7083, evidence_quality=0.4626, verification_timeline=0.6358),
    "v12": dict(promise_status=0.8077, evidence_status=0.7015, evidence_quality=0.4660, verification_timeline=0.6358),
    "v33": dict(promise_status=0.8077, evidence_status=0.7063, evidence_quality=0.4615, verification_timeline=0.6358),
}
REF = {"v18": "sub_v18_committee_evidence_only.csv", "v12": "sub_v12_promise_no_cascade.csv",
       "v33": "sub_v33_metadata_prior.csv", "v10": "sub_v10_gate_nobias.csv", "v11": "sub_v11_evidence_no.csv"}
FILES = ["sub_lert_cv42.csv", "sub_lert_cv42_wna.csv", "sub_hybrid_best_hier.csv",
         "sub_hybrid_best_nohier.csv", "sub_hybrid_h1_v33ev_hier.csv", "sub_hybrid_h1_v33ev_nohier.csv",
         "sub_hybrid_nohier_best_columns.csv", "sub_hybrid_soft_hierarchy.csv"]


def load(n):
    return pd.read_csv(SUB_DIR / n, keep_default_na=False, dtype=str)


def md5(n):
    return hashlib.md5((SUB_DIR / n).read_bytes()).hexdigest()[:12]


def main():
    refs = {k: load(v) for k, v in REF.items()}
    best = load("sub_hybrid_best_nohier.csv"); best_md5 = md5("sub_hybrid_best_nohier.csv")
    print(f"BEST = sub_hybrid_best_nohier.csv  public 0.6325114  md5 {best_md5}\n")
    for n in FILES:
        try:
            d = load(n)
        except FileNotFoundError:
            print(f"{n:40s} <MISSING>"); continue
        hv = sum(hierarchy_violations(d).values())
        m = md5(n)
        # identify per-column source
        srcs = {}
        for t in TASKS:
            match = [k for k, r in refs.items() if (d[t].values == r[t].values).all()]
            srcs[t] = match[0] if match else "?"
        diff_best = int((d[TASKS].values != best[TASKS].values).any(1).sum())
        # expected per-column public weighted (only if every column maps to a PUB source)
        if all(srcs[t] in PUB for t in TASKS):
            exp = round(sum(W[t] * PUB[srcs[t]][t] for t in TASKS), 5)
            exp_s = f"{exp:.5f}"
        else:
            exp_s = "n/a"
        dup = " ==BEST" if m == best_md5 else ""
        cols = " ".join(f"{t.split('_')[0][:4]}={srcs[t]}" for t in TASKS)
        print(f"{n:40s} hv={hv} diffBest={diff_best:4d} exp={exp_s:>9s}{dup}")
        print(f"    {cols}")


if __name__ == "__main__":
    main()
