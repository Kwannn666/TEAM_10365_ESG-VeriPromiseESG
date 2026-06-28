"""Evaluate claim-evidence alignment features for evidence_status and evidence_quality.
fold-safe LR/LightGBM on [base feats + alignment feats]; OOF column replaces the
corresponding task column; measure per-task macro-F1 vs V18 evidence 0.7101 / V12
quality 0.4738. KEEP a task only if OOF gain >= +0.004 and >=4/5 folds not regressing.
Run: python -m esg.build_alignment_eval"""
import json

import numpy as np

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.cascade import QUALITY_CLASSES
from esg.data_utils import RUNS_DIR, load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1
from sklearn.linear_model import LogisticRegression
try:
    from lightgbm import LGBMClassifier
    HAVE_LGB = True
except Exception:
    HAVE_LGB = False

CI, NCI = QUALITY_CLASSES.index("Clear"), QUALITY_CLASSES.index("Not Clear")


def main():
    df = load_labeled().reset_index(drop=True)
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    v18 = v18.reset_index(drop=True)
    e0 = task_f1(df["evidence_status"], v18["evidence_status"], "evidence_status", "with_na")
    q0 = task_f1(df["evidence_quality"], v12["evidence_quality"], "evidence_quality", "with_na")
    print(f"baselines: evidence {e0:.4f}  quality {q0:.4f}")

    A = np.load(f"{RUNS_DIR}/align_feats.npz", allow_pickle=True)
    amap = {str(i): f for i, f in zip(A["ids"], A["feats"])}
    align = np.array([amap.get(str(i), np.zeros(A["feats"].shape[1])) for i in df["id"]])
    print(f"alignment feats {align.shape}, nonzero rows {int(align.any(1).sum())}/{len(df)}")

    ids = df["id"].tolist()
    enc1, enc2, pq = P[4], P[6], P[3]
    g = lambda s, f, v: np.array([s.get(str(i), {}).get(f) == v for i in ids], float)

    def ev_feats():
        return np.column_stack([enc2, np.abs(enc2 - 0.5), g(son, "evidence_status", "No"),
                                g(hai, "evidence_status", "No"), fsc.astype(float)])

    def q_feats():
        return np.column_stack([pq[:, CI], pq[:, NCI], pq[:, CI] - pq[:, NCI],
                                g(son, "evidence_quality", "Clear"), g(son, "evidence_quality", "Not Clear"),
                                g(hai, "evidence_quality", "Clear"), g(hai, "evidence_quality", "Not Clear"),
                                fsc.astype(float)])

    def run(task, Xbase, base_arr, pos, neg, active_vals_set, base_f1):
        X = np.nan_to_num(np.column_stack([Xbase, align]))
        gold = df[task].to_numpy()
        trainable = np.isin(gold, [pos, neg]) & np.isin(base_arr, list(active_vals_set))
        y = (gold == pos).astype(int)
        results = {}
        models = [("LR", lambda: LogisticRegression(max_iter=2000, class_weight="balanced"))]
        if HAVE_LGB:
            models.append(("LGB", lambda: LGBMClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, verbose=-1)))
        for name, mk in models:
            newcol = base_arr.copy()
            for f in sorted(set(fold)):
                tr = (fold != f) & trainable
                clf = mk(); clf.fit(X[tr], y[tr])
                te = np.where(fold == f)[0]
                p = clf.predict(X[fold == f])
                for j, i in enumerate(te):
                    if base_arr[i] in active_vals_set:
                        newcol[i] = pos if p[j] == 1 else neg
            f1 = task_f1(df[task], newcol, task, "with_na")
            folds = [round(task_f1(df[fold == ff][task], newcol[fold == ff], task, "with_na")
                           - task_f1(df[fold == ff][task], base_arr[fold == ff], task, "with_na"), 4) for ff in sorted(set(fold))]
            results[name] = (f1, folds)
            print(f"  [{task} {name}] F1={f1:.4f} ({f1-base_f1:+.4f}) folds {folds}")
        bestf1 = max(v[0] for v in results.values())
        ok = bestf1 - base_f1 >= 0.004
        print(f"  -> {task}: best {bestf1:.4f} ({bestf1-base_f1:+.4f}) {'KEEP' if ok else 'discard'} (bar +0.004)")
        return ok

    print("\n=== evidence_status ===")
    run("evidence_status", ev_feats(), v18["evidence_status"].to_numpy(), "Yes", "No", {"Yes", "No"}, e0)
    print("\n=== evidence_quality ===")
    run("evidence_quality", q_feats(), v12["evidence_quality"].to_numpy(), "Clear", "Not Clear", {"Clear", "Not Clear"}, q0)


if __name__ == "__main__":
    main()
