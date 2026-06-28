"""V28 = legal-path meta-decoder (offline; existing logits only; no GPU/API). Predict
one of 4 legal (promise,evidence,quality) paths per row from encoder/Sonnet/Haiku/V18
features; timeline taken from V18; Misleading excluded; hierarchy enforced. Base = V18.
Build iff OOF over V18 > +0.0030 AND every fold stable (no fold drops). Run:
python -m esg.build_v28_metadecoder"""
import numpy as np

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.cascade import QUALITY_CLASSES
from esg.data_utils import NA, apply_hierarchy, load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1, weighted_score
from sklearn.linear_model import LogisticRegression
try:
    from lightgbm import LGBMClassifier
    HAVE_LGB = True
except Exception:
    HAVE_LGB = False

CI, NCI = QUALITY_CLASSES.index("Clear"), QUALITY_CLASSES.index("Not Clear")
TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]


def path_of(p, e, q):
    if p != "Yes":
        return 0
    if e != "Yes":
        return 1
    if q == "Clear":
        return 2
    if q == "Not Clear":
        return 3
    return -1  # Misleading / other -> excluded


def v18_of(df, P, fsc, son, hai):
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    return v18.reset_index(drop=True)


def feats(df, P, fsc, son, hai, v18):
    ids = df["id"].tolist()
    enc1, o1, enc2, o2, pq = P[4], P[5], P[6], P[7], P[3]
    g = lambda src, f, val: np.array([src.get(str(i), {}).get(f) == val for i in ids], float)
    v18path = np.array([path_of(*v18.loc[i, ["promise_status", "evidence_status", "evidence_quality"]])
                        for i in range(len(df))])
    oh = np.zeros((len(df), 4))
    for i, p in enumerate(v18path):
        if p >= 0:
            oh[i, p] = 1
    X = np.column_stack([
        enc1, np.abs(enc1 - 0.5), o1, g(son, "promise_status", "Yes"), g(hai, "promise_status", "Yes"),
        enc2, np.abs(enc2 - 0.5), o2, g(son, "evidence_status", "No"), g(hai, "evidence_status", "No"),
        pq[:, CI], pq[:, NCI], pq[:, CI] - pq[:, NCI],
        g(son, "evidence_quality", "Clear"), g(son, "evidence_quality", "Not Clear"),
        g(hai, "evidence_quality", "Clear"), g(hai, "evidence_quality", "Not Clear"),
        fsc.astype(float), oh])
    return np.nan_to_num(X, nan=0.5), v18path


def main():
    df = load_labeled().reset_index(drop=True)
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v18 = v18_of(df, P, fsc, son, hai)
    base = weighted_score(df, v18, "with_na")[0]
    X, _ = feats(df, P, fsc, son, hai, v18)
    ypath = np.array([path_of(df.loc[i, "promise_status"], df.loc[i, "evidence_status"],
                              df.loc[i, "evidence_quality"]) for i in range(len(df))])
    legal = ypath >= 0
    print(f"V18 OOF base = {base:.5f}  | trainable (legal, non-Misleading) = {int(legal.sum())}/{len(df)}")

    def run(make):
        pred_path = np.full(len(df), -1)
        for f in sorted(set(fold)):
            tr = (fold != f) & legal
            clf = make(); clf.fit(X[tr], ypath[tr])
            te = fold == f
            pred_path[te] = clf.predict(X[te])
        full = v18.copy()
        cols = {t: full[t].to_numpy().copy() for t in TASKS}
        for i in range(len(df)):
            p = pred_path[i]
            if p == 0:
                cols["promise_status"][i] = "No"
            elif p == 1:
                cols["promise_status"][i] = "Yes"; cols["evidence_status"][i] = "No"
            elif p == 2:
                cols["promise_status"][i] = "Yes"; cols["evidence_status"][i] = "Yes"; cols["evidence_quality"][i] = "Clear"
            elif p == 3:
                cols["promise_status"][i] = "Yes"; cols["evidence_status"][i] = "Yes"; cols["evidence_quality"][i] = "Not Clear"
        for t in TASKS:
            full[t] = cols[t]
        full = apply_hierarchy(full)
        inc = weighted_score(df, full, "with_na")[0] - base
        folds = []
        for f in sorted(set(fold)):
            te = fold == f
            a = weighted_score(df[te], full[df.index.isin(np.where(te)[0])], "with_na")[0]
            b = weighted_score(df[te], v18[df.index.isin(np.where(te)[0])], "with_na")[0]
            folds.append(round(a - b, 4))
        return inc, folds

    models = [("LogReg", lambda: LogisticRegression(max_iter=3000, class_weight="balanced"))]
    if HAVE_LGB:
        models.append(("LightGBM", lambda: LGBMClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, verbose=-1)))
    best = -9
    for name, make in models:
        inc, folds = run(make)
        best = max(best, inc)
        stable = all(f > -0.001 for f in folds)
        print(f"[{name:9s}] OOF over V18 = {inc:+.5f} | per-fold {folds} | stable={stable}")

    print()
    if best <= 0.0030:
        print(f"-> best {best:+.5f} <= +0.0030. legal-path meta-decoder does not beat V18 "
              f"(stacking overfit, same as the V26 LightGBM −0.0098). Reject; V18 stays best.")
    else:
        print(f"-> best {best:+.5f} > +0.0030. check per-fold stability before any submission.")


if __name__ == "__main__":
    main()
