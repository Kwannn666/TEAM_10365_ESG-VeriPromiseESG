"""Compare the candidate submission files: per-column diffs vs the hybrid best, hierarchy
validity, and the V19<=V18 evidence-subset check, to decide which (if any) un-uploaded file
could beat the 0.6325 hybrid. Run: python -m esg.compare_subs"""
import pandas as pd

from esg.data_utils import SUB_DIR, hierarchy_violations

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]
FILES = [
    "sub_v10_gate_nobias.csv", "sub_v11_evidence_no.csv", "sub_v12_promise_no_cascade.csv",
    "sub_v12_promise_only.csv", "sub_v18_committee_evidence_only.csv",
    "sub_v19_strict_evidence.csv", "sub_v21_span_evidence.csv", "sub_v33_metadata_prior.csv",
]
# known public weighted scores (None = never uploaded)
PUBLIC = {
    "sub_v10_gate_nobias.csv": 0.6275, "sub_v11_evidence_no.csv": 0.6290976,
    "sub_v12_promise_no_cascade.csv": 0.6304699, "sub_v12_promise_only.csv": None,
    "sub_v18_committee_evidence_only.csv": 0.6313020, "sub_v19_strict_evidence.csv": None,
    "sub_v21_span_evidence.csv": 0.6285164, "sub_v33_metadata_prior.csv": 0.6303,
}


def load(n):
    return pd.read_csv(SUB_DIR / n, keep_default_na=False, dtype=str)


def main():
    hyb = load("sub_hybrid_best_nohier.csv")
    v18 = load("sub_v18_committee_evidence_only.csv")
    print(f"HYBRID best = 0.6325114 (V18 evidence + V12 quality, per-column recombination)\n")
    print(f"{'file':42s} {'public':>9s} {'hierViol':>8s}  diff-vs-hybrid per task")
    for n in FILES:
        try:
            d = load(n)
        except FileNotFoundError:
            print(f"{n:42s}  <MISSING>"); continue
        hv = sum(hierarchy_violations(d).values())
        diffs = {t: int((d[t].values != hyb[t].values).sum()) for t in TASKS}
        pub = PUBLIC.get(n)
        ps = f"{pub:.4f}" if pub is not None else "NOT-UP"
        short = " ".join(f"{t.split('_')[0][:4]}{t.split('_')[-1][:3] if '_' in t else ''}={diffs[t]}" for t in TASKS)
        print(f"{n:42s} {ps:>9s} {hv:>8d}  {short}")

    # V19 vs V18 evidence-No flip subset check
    v19 = load("sub_v19_strict_evidence.csv")
    e18_no = set(v18.loc[v18.evidence_status == "No", "id"])
    e19_no = set(v19.loc[v19.evidence_status == "No", "id"])
    print(f"\nevidence=No ids: V18={len(e18_no)} V19={len(e19_no)} "
          f"| V19 subset of V18? {e19_no.issubset(e18_no)} "
          f"| V19-only (not in V18)={len(e19_no - e18_no)}")

    # promise-only vs cascade: promise col identical? downstream differences?
    po = load("sub_v12_promise_only.csv"); casc = load("sub_v12_promise_no_cascade.csv")
    print(f"promise_only vs cascade: promise diff={int((po.promise_status.values!=casc.promise_status.values).sum())} "
          f"| evidence diff={int((po.evidence_status.values!=casc.evidence_status.values).sum())} "
          f"| hierViol(promise_only)={sum(hierarchy_violations(po).values())}")


if __name__ == "__main__":
    main()
