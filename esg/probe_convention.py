"""Grid all hierarchy-consistent constant submissions x conventions;
find which (pattern, convention) lands nearest the LB cluster 0.2983782."""
import pandas as pd

from esg.data_utils import ACTIVE_CLASSES, NA, apply_hierarchy, load_split
from esg.metric import CONVENTIONS, weighted_score

TARGET = 0.2983782


def patterns():
    yield ("No", NA, NA, NA)
    for t in ACTIVE_CLASSES["verification_timeline"]:
        yield ("Yes", t, "No", NA)
        for q in ACTIVE_CLASSES["evidence_quality"]:
            yield ("Yes", t, "Yes", q)


def main():
    va = load_split("val")
    both = pd.concat([load_split("train"), va], ignore_index=True)
    rows = []
    for ref_name, ref in [("val", va), ("train+val", both)]:
        for p, t, e, q in patterns():
            pred = ref[["id"]].copy()
            pred["promise_status"] = p
            pred["verification_timeline"] = t
            pred["evidence_status"] = e
            pred["evidence_quality"] = q
            pred = apply_hierarchy(pred)
            for conv in CONVENTIONS:
                total, _ = weighted_score(ref, pred, conv)
                rows.append((abs(total - TARGET), total, conv, f"{p}/{t}/{e}/{q}", ref_name))
    rows.sort()
    print(f"target = {TARGET}")
    for d, total, conv, pat, ref in rows[:12]:
        print(f"diff={d:.7f} total={total:.7f} [{conv:>11}] {pat:55s} on {ref}")


if __name__ == "__main__":
    main()
