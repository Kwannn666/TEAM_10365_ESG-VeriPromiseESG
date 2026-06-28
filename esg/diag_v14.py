"""Diagnostic 2: similarity distribution + unanimity surface with NO sim/conf gates.
Determines whether V14's +0.000 is 'no surface' (near-dups confirm V12) or a gate bug."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.data_utils import load_labeled
from esg.exp_evno import feat_score
from esg.build_v14 import topk_fold_safe


def main():
    df = load_labeled().reset_index(drop=True)
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof")
    fsc = feat_score(df["data"])
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    X = vec.fit_transform(list(df["data"]))
    idx, sim = topk_fold_safe(X, X, fold, fold, 5)

    s1, s3 = sim[:, 0], sim[:, 2]
    print("top-1 sim percentiles:", {p: round(float(np.percentile(s1, p)), 3) for p in [50, 75, 90, 95, 99]})
    print("top-3 sim percentiles:", {p: round(float(np.percentile(s3, p)), 3) for p in [50, 75, 90, 95, 99]})

    prom_v12 = v12["promise_status"].to_numpy()
    ev_v12 = v12["evidence_status"].to_numpy()
    tl_v12 = v12["verification_timeline"].to_numpy()
    Lp, Le, Lt = (df["promise_status"].to_numpy(), df["evidence_status"].to_numpy(),
                  df["verification_timeline"].to_numpy())
    nb3 = idx[:, :3]

    # NO gates at all: where do top-3 neighbors UNANIMOUSLY disagree with V12?
    prom_unanim_no = np.array([np.all(Lp[nb] == "No") for nb in nb3])
    p_surf = int((prom_unanim_no & (prom_v12 == "Yes")).sum())
    ev_unanim_no = np.array([np.all(Le[nb] == "No") for nb in nb3])
    e_surf = int((ev_unanim_no & (prom_v12 == "Yes") & (ev_v12 == "Yes")).sum())
    tl_unanim = np.array([(Lt[nb][0] != "N/A") and np.all(Lt[nb] == Lt[nb][0]) for nb in nb3])
    tl_diff = np.array([Lt[nb][0] != tl_v12[i] for i, nb in enumerate(nb3)])
    t_surf = int((tl_unanim & tl_diff & (prom_v12 == "Yes")).sum())
    print(f"\nUNANIMITY SURFACE (no sim/conf gate, k=3):")
    print(f"  promise V12=Yes but 3 nbrs all No : {p_surf}")
    print(f"  evidence V12=Yes but 3 nbrs all No: {e_surf}")
    print(f"  timeline 3 nbrs unanimous != V12  : {t_surf}")

    # of those, how many also have top-3 sim >= 0.4 (the loosest grid gate)?
    g = s3 >= 0.4
    print(f"\n  ... AND top-3 sim>=0.4:  promise={int((prom_unanim_no&(prom_v12=='Yes')&g).sum())}"
          f"  evidence={int((ev_unanim_no&(prom_v12=='Yes')&(ev_v12=='Yes')&g).sum())}"
          f"  timeline={int((tl_unanim&tl_diff&(prom_v12=='Yes')&g).sum())}")


if __name__ == "__main__":
    main()
