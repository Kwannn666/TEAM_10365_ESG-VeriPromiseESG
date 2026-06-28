"""Evaluate equal-weight probability blends at FROZEN thresholds (with_na).
Run: python -m esg.eval_blends"""
import itertools

import numpy as np

from esg.cascade import assemble
from esg.data_utils import load_labeled
from esg.metric import weighted_score

FROZEN = (0.5625, 0.2, 0.3375)
FILES = {
    "L42": "runs/cv_chinese-lert-base_seed42.npz",
    "R42": "runs/cv_chinese-roberta-wwm-ext_seed42.npz",
    "M42": "runs/cv_chinese-macbert-base_seed42.npz",
    "L1": "runs/cv_chinese-lert-base_seed1.npz",
    "R1": "runs/cv_chinese-roberta-wwm-ext_seed1.npz",
}


def main():
    df = load_labeled()
    Z = {k: np.load(p) for k, p in FILES.items()}
    ids0 = Z["L42"]["ids"]
    for z in Z.values():
        assert (z["ids"] == ids0).all()

    results = []
    names = list(FILES)
    for r in range(1, len(names) + 1):
        for combo in itertools.combinations(names, r):
            p1 = np.mean([Z[k]["oof_p1"] for k in combo], axis=0)
            p2 = np.mean([Z[k]["oof_p2"] for k in combo], axis=0)
            ptl = np.mean([Z[k]["oof_ptl"] for k in combo], axis=0)
            pq = np.mean([Z[k]["oof_pq"] for k in combo], axis=0)
            pred = assemble(df["id"], p1, p2, ptl, pq, *FROZEN)
            tot, _ = weighted_score(df, pred, "with_na")
            results.append((tot, "+".join(combo), len(combo)))

    results.sort(reverse=True)
    print(f"frozen thresholds {FROZEN}, convention with_na, OOF n={len(df)}")
    for tot, name, k in results[:15]:
        print(f"{tot:.5f}  ({k}) {name}")
    v3 = next(t for t, n, _ in results if n == "L42+R42")
    print(f"\nanchor v3 (L42+R42): {v3:.5f}")


if __name__ == "__main__":
    main()
