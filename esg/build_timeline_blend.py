"""LOCAL nested blend + gates for the Colab mDeBERTa Timeline model (Tier-2).
Blends the 4-class timeline probs with V18's ptl (leave-one-fold-out w selection), keeps N/A
from the promise gate, scores verification_timeline with_na, measures rescue-precision, and ONLY
on passing all gates writes sub_timeline_blend.csv (timeline column only; all else from hybrid).
Run: python -m esg.build_timeline_blend [runs/mdeberta_timeline_out.npz]"""
import hashlib
import sys

import numpy as np
import pandas as pd

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.cascade import TIMELINE_CLASSES as TL
from esg.data_utils import SUB_DIR, SUBMISSION_COLS, hierarchy_violations, load_labeled, load_split, validate_submission
from esg.exp_evno import feat_score
from esg.metric import task_f1

GRID_W = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
BAR = 0.004                     # timeline OOF must beat base by >= +0.004
HYBRID = "sub_hybrid_best_nohier.csv"
NPZ = sys.argv[1] if len(sys.argv) > 1 else "runs/mdeberta_timeline_out.npz"
TLA = np.array(TL, dtype=object)


def f1(gold, pred, sub=None):
    if sub is not None:
        gold, pred = gold[sub], pred[sub]
    return task_f1(gold, pred, "verification_timeline", "with_na")


def blend_tl(base_tl, active, ptl, pm, w):
    out = np.array(base_tl, dtype=object).copy()
    idx = np.where(active)[0]
    out[idx] = TLA[((1 - w) * ptl[idx] + w * pm[idx]).argmax(1)]
    return out


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    Z = np.load(NPZ, allow_pickle=True)
    assert (Z["ids"].astype(str) == df["id"].astype(str).to_numpy()).all()
    fold = Z["fold"]; pm_oof = Z["oof_probs"]; pm_te = Z["test_probs"]
    print(f"mDeBERTa-timeline: best={Z['best_config']} active OOF macro4={float(Z['macro4']):.4f}")

    P = parts(df, "oof"); fsc = feat_score(df["data"])
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    base_tl = v12["verification_timeline"].to_numpy()          # = V18 timeline column (OOF)
    active = v12["promise_status"].to_numpy() == "Yes"
    ptl_oof = P[2]
    gold = df["verification_timeline"].to_numpy()
    base_f1 = f1(gold, base_tl)
    print(f"V18 timeline base OOF F1 = {base_f1:.4f} (gate needs blended > {base_f1 + BAR:.4f})")

    # nested leave-one-fold-out w
    blended = base_tl.copy(); w_per = {}
    for fl in sorted(set(fold)):
        others = fold != fl; held = fold == fl
        best = (-1, 0.0)
        for w in GRID_W:
            s = f1(gold, blend_tl(base_tl, active & others, ptl_oof, pm_oof, w), others)
            if s > best[0]:
                best = (s, w)
        w_per[int(fl)] = best[1]
        bl = blend_tl(base_tl, active & held, ptl_oof, pm_oof, best[1])
        blended[held] = bl[held]
    blended_f1 = f1(gold, blended); w_final = float(np.median(list(w_per.values())))
    print(f"nested w per fold = {w_per} | final w = {w_final}")
    print(f"blended timeline OOF F1 = {blended_f1:.4f}  (delta {blended_f1 - base_f1:+.4f})")

    flipped = (blended != base_tl)
    rescued = int((flipped & (base_tl != gold) & (blended == gold)).sum())
    broke = int((flipped & (base_tl == gold) & (blended != gold)).sum())
    rprec = rescued / max(int(flipped.sum()), 1)
    print(f"rescue: {int(flipped.sum())} flips | rescued={rescued} broke={broke} net={rescued-broke:+d} | rescue-prec={rprec:.2f}")
    perfold = [f1(gold, blended, fold == fl) - f1(gold, base_tl, fold == fl) for fl in sorted(set(fold))]
    n_pos = sum(d >= 0 for d in perfold)
    print(f"per-fold delta = {[round(d,4) for d in perfold]} ({n_pos}/5 non-neg)")

    seed_ok = True; sds = {}
    if "oof_by_seed" in Z.files:
        for si, sd in enumerate(Z["seeds"]):
            d = f1(gold, blend_tl(base_tl, active, ptl_oof, Z["oof_by_seed"][si], w_final)) - base_f1
            sds[int(sd)] = round(d, 4); seed_ok = seed_ok and d >= 0
    print(f"per-seed delta @w={w_final}: {sds}")
    tick = df["ticker"].to_numpy() if "ticker" in df.columns else df["company"].to_numpy()
    gd = [(int((tick == t).sum()), f1(gold, blended, tick == t) - f1(gold, base_tl, tick == t))
          for t in set(tick) if (tick == t).sum() >= 10]
    wmean = sum(n * d for n, d in gd) / max(sum(n for n, d in gd), 1)
    group_ok = wmean >= 0

    hyb = pd.read_csv(SUB_DIR / HYBRID, keep_default_na=False, dtype=str)
    assert (te["id"].astype(str).to_numpy() == hyb["id"].to_numpy()).all()
    TP = parts(te, "te")
    base_tl_te = hyb["verification_timeline"].to_numpy()
    active_te = hyb["promise_status"].to_numpy() == "Yes"
    test_blend = blend_tl(base_tl_te, active_te, TP[2], pm_te, w_final)
    tdiff = int((test_blend != base_tl_te).sum())
    na_drift = (test_blend == "N/A").mean() - (base_tl_te == "N/A").mean()
    print(f"ticker wmean {wmean:+.4f} | test diff {tdiff} (gate 8..60) | N/A drift {na_drift:+.4%}")

    gates = {"OOF>base+0.004": blended_f1 > base_f1 + BAR, "4/5 folds": n_pos >= 4,
             "both seeds": seed_ok, "ticker group": group_ok, "test diff 8..60": 8 <= tdiff <= 60,
             "N/A drift <0.5%": abs(na_drift) < 0.005, "rescue-prec >0.55": rprec > 0.55}
    print("\n=== GATES ===")
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    if not all(gates.values()):
        print("\n-> NOT all gates pass. DO NOT submit. Final stays sub_hybrid_best_nohier.csv (0.6325114).")
        return
    sub = hyb.copy(); sub["verification_timeline"] = test_blend
    out = sub[SUBMISSION_COLS]
    if [p for p in validate_submission(out) if not p.startswith("hierarchy")]:
        print("format problems"); return
    path = SUB_DIR / "sub_timeline_blend.csv"
    path.write_text(out.to_csv(index=False), encoding="utf-8")
    print(f"\nwrote sub_timeline_blend.csv | timeline diff {tdiff} | hierViol {sum(hierarchy_violations(sub).values())} "
          f"| MD5 {hashlib.md5(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
