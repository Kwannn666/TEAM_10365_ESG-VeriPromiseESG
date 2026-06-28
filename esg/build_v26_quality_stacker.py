"""V26 = quality-only STACKER upper-bound test (free; no GPU/API). Tests the entire
V25-V30 'better quality classifier' family's ceiling: can a fold-safe learned classifier
over ALL signals we already have beat V18's Clear-vs-NotClear on evidence=Yes rows?
Features: encoder quality probs, Sonnet/Haiku quality votes, evidence prob, feat_score,
text length. Target: gold Clear(1)/NotClear(0) on evidence=Yes rows (Misleading & N/A
excluded). Fold-safe. Apply to V18 evidence=Yes rows only; never touch evidence_status/
promise/timeline. If even this can't beat V18 by +0.0020, Qwen embedding/QLoRA (just
another feature/model) won't either. Run: python -m esg.build_v26_quality_stacker"""
import numpy as np

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.cascade import QUALITY_CLASSES
from esg.data_utils import load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1, weighted_score
from sklearn.linear_model import LogisticRegression

CI, NCI = QUALITY_CLASSES.index("Clear"), QUALITY_CLASSES.index("Not Clear")
try:
    from lightgbm import LGBMClassifier
    HAVE_LGB = True
except Exception:
    HAVE_LGB = False


def v18_of(df, P, fsc, son, hai):
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    return v18.reset_index(drop=True)


def feats(df, P, fsc, son, hai):
    ids = df["id"].tolist()
    pq = P[3]
    s_c = np.array([son.get(str(i), {}).get("evidence_quality") == "Clear" for i in ids], float)
    s_n = np.array([son.get(str(i), {}).get("evidence_quality") == "Not Clear" for i in ids], float)
    h_c = np.array([hai.get(str(i), {}).get("evidence_quality") == "Clear" for i in ids], float)
    h_n = np.array([hai.get(str(i), {}).get("evidence_quality") == "Not Clear" for i in ids], float)
    tlen = np.array([len(str(x)) for x in df["data"]], float) / 500.0
    X = np.column_stack([pq[:, CI], pq[:, NCI], pq[:, CI] - pq[:, NCI],
                         s_c, s_n, h_c, h_n, P[6], fsc.astype(float), tlen])
    return X


def main():
    df = load_labeled().reset_index(drop=True)
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v18 = v18_of(df, P, fsc, son, hai)
    base = weighted_score(df, v18, "with_na")[0]
    X = feats(df, P, fsc, son, hai)
    gq = df["evidence_quality"].to_numpy()
    # training mask: gold evidence=Yes & quality in Clear/NotClear
    trainable = (df["evidence_status"].to_numpy() == "Yes") & np.isin(gq, ["Clear", "Not Clear"])
    y = (gq == "Clear").astype(int)

    def run(make):
        pred_clear = np.zeros(len(df), int) - 1
        for f in sorted(set(fold)):
            tr = (fold != f) & trainable
            clf = make()
            clf.fit(X[tr], y[tr])
            te = fold == f
            pred_clear[te] = clf.predict(X[te])
        full = v18.copy()
        Q = full["evidence_quality"].to_numpy().copy()
        E = full["evidence_status"].to_numpy()
        # apply only where V18 evidence=Yes and V18 quality is Clear/NotClear
        m = (E == "Yes") & np.isin(Q, ["Clear", "Not Clear"])
        newq = np.where(pred_clear == 1, "Clear", "Not Clear")
        Q[m] = newq[m]
        full["evidence_quality"] = Q
        inc = weighted_score(df, full, "with_na")[0] - base
        q1 = task_f1(df["evidence_quality"], full["evidence_quality"], "evidence_quality", "with_na")
        nchg = int((full["evidence_quality"].to_numpy() != v18["evidence_quality"].to_numpy()).sum())
        return inc, q1, nchg

    q0 = task_f1(df["evidence_quality"], v18["evidence_quality"], "evidence_quality", "with_na")
    print(f"V18 OOF base = {base:.5f}  | V18 quality F1 = {q0:.4f}")
    print(f"trainable rows (gold ev=Yes, Clear/NotClear) = {int(trainable.sum())}\n")

    models = [("LogReg", lambda: LogisticRegression(max_iter=2000, class_weight="balanced"))]
    if HAVE_LGB:
        models.append(("LightGBM", lambda: LGBMClassifier(n_estimators=200, max_depth=4,
                                                          learning_rate=0.05, verbose=-1)))
    best = -9
    for name, make in models:
        inc, q1, nchg = run(make)
        best = max(best, inc)
        print(f"[{name:9s}] OOF over V18 = {inc:+.5f} | quality F1 {q0:.4f}->{q1:.4f} | changed {nchg}")

    print()
    if best <= 0.0020:
        print(f"-> best {best:+.5f} <= +0.0020. The Clear/NotClear signal is NOT extractable from any "
              f"feature we have. Qwen embedding/QLoRA (just another feature/model) won't beat this -> "
              f"the entire V25-V30 'better quality classifier' family is doomed; only report-local RAG "
              f"(V27, genuinely new context) could differ, and it is not 6/17-feasible. Lock V18.")
    else:
        print(f"-> best {best:+.5f} > +0.0020. Quality signal IS extractable; a Qwen embedding "
              f"upgrade (V25) may add more — worth the Colab pipeline.")


if __name__ == "__main__":
    main()
