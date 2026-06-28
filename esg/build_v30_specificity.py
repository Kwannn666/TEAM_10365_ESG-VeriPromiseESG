"""V30 = greenwashing-motif 'commitment specificity' clarity features (from the
greenwashing-detection literature: a Clear commitment has quantity + deadline + baseline
+ owner + frequency + assurance; a Not-Clear/greenwashing one has vague motifs and lacks
specifics). Compute these on the SENTENCE, add to the V26 quality features, fold-safe
Clear-vs-NotClear on V18 evidence=Yes rows, apply only to V18 quality. Base=V18.
Accept iff OOF over V18 > +0.0020. Run: python -m esg.build_v30_specificity"""
import re

import numpy as np

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.build_v26_quality_stacker import feats as base_feats
from esg.cascade import QUALITY_CLASSES
from esg.data_utils import load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1, weighted_score
from sklearn.linear_model import LogisticRegression

VAGUE = ["致力", "持續", "推動", "落實", "秉持", "重視", "關注", "努力", "期待", "願景", "理念", "強化", "精進"]
OWNER = ["委員會", "負責", "權責", "專責", "部門", "主管", "董事會", "小組", "單位"]
FREQ = ["每年", "每季", "每月", "定期", "年度", "逐年", "季度"]
ASSUR = ["查核", "查證", "驗證", "認證", "第三方", "ISO", "GRI", "SBTi", "TCFD", "稽核"]


def spec_feats(texts):
    out = []
    for t in texts:
        c = str(t)
        has_q = int(bool(re.search(r"\d+(?:\.\d+)?\s*[%％]", c)) or bool(re.search(r"\d", c)))
        has_dl = int(bool(re.search(r"20[2-5]\d", c)))
        has_base = int("基準" in c or "相較" in c or "較.*年" in c)
        has_own = int(any(w in c for w in OWNER))
        has_freq = int(any(w in c for w in FREQ))
        has_assur = int(any(w in c for w in ASSUR))
        vague = sum(c.count(w) for w in VAGUE)
        spec = has_q + has_dl + has_base + has_own + has_freq + has_assur
        out.append([has_q, has_dl, has_base, has_own, has_freq, has_assur, vague, spec, spec - vague])
    return np.array(out, float)


def main():
    df = load_labeled().reset_index(drop=True)
    fold = np.load("runs/cv_chinese-lert-base_seed42.npz")["fold"] if False else \
        np.load(f"runs/{__import__('esg.build_v5', fromlist=['BLEND']).BLEND[0]}.npz")["fold"]
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    v18 = v18.reset_index(drop=True)
    base = weighted_score(df, v18, "with_na")[0]

    Xb = base_feats(df, P, fsc, son, hai)
    Xs = spec_feats(df["data"])
    gq = df["evidence_quality"].to_numpy()
    trainable = (df["evidence_status"].to_numpy() == "Yes") & np.isin(gq, ["Clear", "Not Clear"])
    y = (gq == "Clear").astype(int)
    q0 = task_f1(df["evidence_quality"], v18["evidence_quality"], "evidence_quality", "with_na")

    def evaluate(X, tag):
        pred = np.zeros(len(df), int)
        for f in sorted(set(fold)):
            tr = (fold != f) & trainable
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr], y[tr])
            pred[fold == f] = clf.predict(X[fold == f])
        full = v18.copy(); Q = full["evidence_quality"].to_numpy().copy()
        m = (full["evidence_status"].to_numpy() == "Yes") & np.isin(Q, ["Clear", "Not Clear"])
        Q[m] = np.where(pred == 1, "Clear", "Not Clear")[m]
        full["evidence_quality"] = Q
        inc = weighted_score(df, full, "with_na")[0] - base
        q1 = task_f1(df["evidence_quality"], full["evidence_quality"], "evidence_quality", "with_na")
        print(f"[{tag:26s}] OOF over V18 = {inc:+.5f} | quality F1 {q0:.4f}->{q1:.4f}")
        return inc

    print(f"V18 OOF base = {base:.5f} | V18 quality F1 = {q0:.4f}")
    ib = evaluate(Xb, "V26 base feats")
    isf = evaluate(np.column_stack([Xb, Xs]), "+ greenwashing specificity")
    print(f"\nspecificity marginal = {isf - ib:+.5f}")
    if isf > 0.0020:
        print("-> > +0.0020. greenwashing-specificity features lift quality; build submission.")
    else:
        print(f"-> {isf:+.5f} <= +0.0020. Structured commitment-specificity (from the greenwashing "
              f"literature) does NOT separate Clear/NotClear past V18 either. Ceiling holds. Lock V18.")


if __name__ == "__main__":
    main()
