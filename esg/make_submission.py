"""Build a validated submission from one or more CV prob files (averaged).
Run: python -m esg.make_submission TAG runs/cv_a.npz [runs/cv_b.npz ...] [--conv with_na]"""
import sys

import numpy as np

from esg.boosters import apply_w2y, tune_w2y, w2y_rule_fires
from esg.cascade import assemble, tune_thresholds
from esg.data_utils import (SUB_DIR, load_labeled, load_split,
                            write_submission)
from esg.metric import report_all, weighted_score


def norm_text(s: str) -> str:
    return "".join(str(s).split())


def main():
    tag = sys.argv[1]
    args = sys.argv[2:]
    conv = "with_na"
    if "--conv" in args:
        i = args.index("--conv")
        conv = args[i + 1]
        del args[i:i + 2]
    fixed = None
    if "--thresholds" in args:
        i = args.index("--thresholds")
        fixed = tuple(float(x) for x in args[i + 1].split(","))
        del args[i:i + 2]
    paths = args
    assert paths, "give at least one runs/cv_*.npz"
    print(f"optimizing for convention: {conv}; fixed thresholds: {fixed}", flush=True)
    df = load_labeled()
    te = load_split("test")

    P = [np.load(p) for p in paths]
    ids0 = P[0]["ids"]
    for z in P[1:]:
        assert (z["ids"] == ids0).all(), "prob files have different row order"

    def avg(key):
        return np.mean([z[key] for z in P], axis=0)

    oof_p1, oof_p2, oof_ptl, oof_pq = avg("oof_p1"), avg("oof_p2"), avg("oof_ptl"), avg("oof_pq")
    te_p1, te_p2, te_ptl, te_pq = avg("te_p1"), avg("te_p2"), avg("te_ptl"), avg("te_pq")

    if fixed is not None:
        pred_fixed = assemble(df["id"], oof_p1, oof_p2, oof_ptl, oof_pq, *fixed)
        total_fixed, _ = weighted_score(df, pred_fixed, conv)
        best = (total_fixed, *fixed)
        print(f"  fixed thresholds OOF[{conv}]: {total_fixed:.5f}", flush=True)
    else:
        best = tune_thresholds(df, df["id"], oof_p1, oof_p2, oof_ptl, oof_pq, conv)
    pred_oof = assemble(df["id"], oof_p1, oof_p2, oof_ptl, oof_pq, best[1], best[2], best[3])

    fires_oof = w2y_rule_fires(df["data"], df["pdf_url"])
    boost_total, tau_a = tune_w2y(df, pred_oof, fires_oof, oof_ptl[:, 0], convention=conv)
    if tau_a is not None:
        pred_oof = apply_w2y(pred_oof, fires_oof, oof_ptl[:, 0], tau_a)
    oof_report = report_all(df, pred_oof, f"{tag} OOF tuned (w2y tau_a={tau_a})")

    sub = assemble(te["id"], te_p1, te_p2, te_ptl, te_pq, best[1], best[2], best[3])
    if tau_a is not None:
        fires_te = w2y_rule_fires(te["data"], te["pdf_url"])
        sub = apply_w2y(sub, fires_te, te_ptl[:, 0], tau_a)

    # free labels: test rows whose paragraph is an exact duplicate of a labeled row
    lab_map = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    patched = 0
    for pos, d in enumerate(te["data"]):
        j = lab_map.get(norm_text(d))
        if j is not None:
            for col in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
            patched += 1
    print(f"patched {patched} duplicate test row(s) with known labels", flush=True)

    SUB_DIR.mkdir(exist_ok=True)
    out_csv = SUB_DIR / f"sub_{tag}.csv"
    write_submission(sub, out_csv)
    (SUB_DIR / f"sub_{tag}.meta.txt").write_text(
        f"sources: {paths}\nconvention: {conv}\nthresholds: t1={best[1]} t2={best[2]} t3={best[3]}\n"
        f"OOF({conv}) total={best[0]:.7f}\n{oof_report}\n"
        f"test label counts:\n"
        f"{sub.promise_status.value_counts().to_dict()}\n"
        f"{sub.verification_timeline.value_counts().to_dict()}\n"
        f"{sub.evidence_status.value_counts().to_dict()}\n"
        f"{sub.evidence_quality.value_counts().to_dict()}\n",
        encoding="utf-8",
    )
    print(f"meta written; OOF({conv})={best[0]:.5f}", flush=True)


if __name__ == "__main__":
    main()
