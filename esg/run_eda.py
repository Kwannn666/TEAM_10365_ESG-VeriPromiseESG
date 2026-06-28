"""Verify every assumption the pipeline rests on. Run: python -m esg.run_eda"""
import re

import pandas as pd

from esg.data_utils import (NA, TASKS, apply_hierarchy, hierarchy_violations,
                            load_split)
from esg.metric import report_all

pd.set_option("display.width", 200)


def norm_text(s: str) -> str:
    return "".join(str(s).split())


def main():
    tr, va, te = load_split("train"), load_split("val"), load_split("test")

    print("## shapes / ids")
    for name, df in [("train", tr), ("val", va), ("test", te)]:
        ids = df["id"].astype(int)
        print(f"{name}: {df.shape}, id {ids.min()}..{ids.max()}, "
              f"monotonic={bool(ids.is_monotonic_increasing)}, cols={list(df.columns)}")

    print("\n## label distributions (after '' -> N/A normalization)")
    for task in TASKS:
        t_c = tr[task].value_counts().to_dict()
        v_c = va[task].value_counts().to_dict()
        print(f"{task:24s} train={t_c}")
        print(f"{'':24s}   val={v_c}")

    print("\n## conditional distributions")
    for name, df in [("train", tr), ("val", va)]:
        yes_p = df[df.promise_status == "Yes"]
        yes_e = df[df.evidence_status == "Yes"]
        print(f"{name}: timeline|promise=Yes {yes_p.verification_timeline.value_counts().to_dict()}")
        print(f"{name}: quality |evidence=Yes {yes_e.evidence_quality.value_counts().to_dict()}")

    print("\n## hierarchy violations (should all be 0)")
    for name, df in [("train", tr), ("val", va)]:
        print(name, hierarchy_violations(df))

    print("\n## esg_type")
    print("train:", tr.esg_type.value_counts().to_dict())
    print("val  :", va.esg_type.value_counts().to_dict())

    print("\n## text length (chars)")
    for name, df in [("train", tr), ("val", va), ("test", te)]:
        L = df["data"].str.len()
        print(f"{name}: median={L.median():.0f} p95={L.quantile(0.95):.0f} max={L.max()}")

    print("\n## company overlap")
    c_tr, c_va, c_te = set(tr.company), set(va.company), set(te.company)
    print(f"train={len(c_tr)} val={len(c_va)} test={len(c_te)} | "
          f"train==val: {c_tr == c_va} | test-only companies: {sorted(c_te - (c_tr | c_va))[:10]}")

    print("\n## exact duplicate paragraphs (normalized)")
    n_tr = {norm_text(x): i for x, i in zip(tr["data"], tr["id"])}
    n_va = {norm_text(x): i for x, i in zip(va["data"], va["id"])}
    n_labeled = {**n_tr, **n_va}
    te_norm = te["data"].map(norm_text)
    dup_in_labeled = te_norm.isin(n_labeled.keys())
    print(f"within-train dups={1000 - len(n_tr)}, within-val dups={1000 - len(n_va)}, "
          f"train∩val={len(set(n_tr) & set(n_va))}, test rows found in labeled={int(dup_in_labeled.sum())}")
    dup_within_test = int(len(te) - te_norm.nunique())
    print(f"within-test dups={dup_within_test}")

    print("\n## years mentioned (rule potential for timeline)")
    year_re = re.compile(r"(20[2-6]\d)")
    has_year = pd.concat([tr, va])["data"].str.contains(year_re)
    print(f"labeled rows containing a 202x-206x year: {int(has_year.sum())}/2000")
    print("pdf_url years:", pd.concat([tr, va, te])["pdf_url"].str.extract(r"(20\d\d)")[0].value_counts().to_dict())

    print("\n## metric self-check (truth vs truth must be 1.0 everywhere)")
    report_all(va, va, "val vs val")

    print("\n## trivial baselines on val (compare to LB cluster 0.2983782)")
    def constant(df, p, t, e, q):
        out = df[["id"]].copy()
        out["promise_status"], out["verification_timeline"] = p, t
        out["evidence_status"], out["evidence_quality"] = e, q
        return apply_hierarchy(out)

    combos = {
        "majority Yes/already/Yes/Clear": ("Yes", "already", "Yes", "Clear"),
        "all No (everything N/A)": ("No", NA, NA, NA),
        "Yes/already/No/NA": ("Yes", "already", "No", NA),
    }
    for name, (p, t, e, q) in combos.items():
        report_all(va, constant(va, p, t, e, q), name)
        both = pd.concat([load_split("train"), va], ignore_index=True)
        report_all(both, constant(both, p, t, e, q), name + " [train+val]")


if __name__ == "__main__":
    main()
