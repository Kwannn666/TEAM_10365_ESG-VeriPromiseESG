"""Equal-weight blend of given npz files at frozen thresholds; OOF report.
Run: python -m esg.eval_files runs/a.npz runs/b.npz ..."""
import sys

import numpy as np

from esg.cascade import assemble
from esg.data_utils import load_labeled
from esg.metric import report_all

FROZEN = (0.5625, 0.2, 0.3375)


def main():
    paths = sys.argv[1:]
    df = load_labeled()
    Z = [np.load(p) for p in paths]
    ids0 = Z[0]["ids"]
    for z in Z[1:]:
        assert (z["ids"] == ids0).all()

    def avg(key):
        return np.mean([z[key] for z in Z], axis=0)

    pred = assemble(df["id"], avg("oof_p1"), avg("oof_p2"),
                    avg("oof_ptl"), avg("oof_pq"), *FROZEN)
    report_all(df, pred, f"blend of {len(paths)} files @ frozen {FROZEN}")


if __name__ == "__main__":
    main()
