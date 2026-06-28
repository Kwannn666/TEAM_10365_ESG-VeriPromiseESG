"""GPT experiment 2: linguistic-feature model (LR/LightGBM) on data-only features
as a different signal, fused into v9 for evidence & timeline. 5-fold OOF + nested-CV
fusion weight. Accept: mean>+0.001 & min>=0. Run: python -m esg.exp_lingfeat"""
import json
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import TIMELINE_CLASSES, assemble
from esg.data_utils import load_labeled
from esg.metric import weighted_score

W = (0.0, 0.45, 0.15, 0.30)
TL_BIAS = np.array([0.1385, -0.2496, 0.2537, 0.0466])
EV_TAU = 0.40
VAGUE = ["持續", "推動", "深化", "落實", "致力", "努力", "積極", "強化", "提升", "完善", "優化"]
KPI = ["目標", "減少", "降低", "提高", "達成", "減量", "增加", "比率", "百分", "％", "%"]
CERT = ["ISO", "認證", "標準", "GRI", "SBTi", "TCFD", "CDP"]
PROJ = ["部門", "委員會", "專案", "計畫", "方案", "制度", "政策", "系統"]


def feats(texts):
    rows = []
    for t in texts:
        t = str(t)
        rows.append([
            len(t),
            len(re.findall(r"20[2-6]\d", t)),
            len(re.findall(r"\d", t)),
            len(re.findall(r"[%％]", t)),
            len(re.findall(r"(億|萬|元|噸|公噸|kg|MW|度)", t)),
            sum(t.count(w) for w in VAGUE),
            sum(t.count(w) for w in KPI),
            sum(t.count(w) for w in CERT),
            sum(t.count(w) for w in PROJ),
            len(re.findall(r"[，。；]", t)),
        ])
    return np.array(rows, dtype=float)


def v9_probs(enc, llm):
    p1 = mix(enc["p1"], llm["o1"], W[0])
    p2 = mix(enc["p2"], llm["o2"], W[1])
    p2 = np.where(np.abs(enc["p2"] - 0.5) > EV_TAU, enc["p2"], p2)
    ptl = mix(enc["ptl"], llm["otl"], W[2]) + TL_BIAS[None, :]
    pq = mix(enc["pq"], llm["oq"], W[3])
    return p1, p2, ptl, pq


def main():
    df = load_labeled().reset_index(drop=True)
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    fold = Z[0]["fold"]
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    enc = dict(p1=avg("oof_p1"), p2=avg("oof_p2"), ptl=avg("oof_ptl"), pq=avg("oof_pq"))
    llm = dict(o1=o1, o2=o2, otl=otl, oq=oq)
    ids = df["id"]

    X = feats(df["data"].tolist())
    yes = (df["promise_status"] == "Yes").to_numpy()
    aux_p2 = np.full(len(df), 0.5); aux_ptl = np.full((len(df), 4), 0.25)
    from sklearn.metrics import f1_score
    for f in sorted(set(fold)):
        tr = (fold != f) & yes; te = (fold == f)
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(max_iter=2000, class_weight="balanced")
        lr.fit(sc.transform(X[tr]), (df["evidence_status"][tr] == "Yes").astype(int))
        aux_p2[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
        lrt = LogisticRegression(max_iter=2000, class_weight="balanced")
        ytl = df["verification_timeline"][tr].map({c: i for i, c in enumerate(TIMELINE_CLASSES)})
        lrt.fit(sc.transform(X[tr]), ytl)
        proba = lrt.predict_proba(sc.transform(X[te]))
        full = np.zeros((te.sum(), 4)); full[:, lrt.classes_] = proba
        aux_ptl[te] = full

    yp = np.where(aux_p2[yes] >= 0.5, "Yes", "No")
    print(f"ling evidence F1 = {f1_score(df['evidence_status'][yes], yp, labels=['Yes','No'], average='macro', zero_division=0):.4f}")
    yt = np.array(TIMELINE_CLASSES)[aux_ptl[yes].argmax(1)]
    print(f"ling timeline F1 = {f1_score(df['verification_timeline'][yes], yt, labels=TIMELINE_CLASSES, average='macro', zero_division=0):.4f}")

    base = weighted_score(df, assemble(ids, *v9_probs(enc, llm), *FROZEN), "with_na")[0]
    print(f"v9 base = {base:.5f}")

    def fused(idx, w):
        p1, p2, ptl, pq = v9_probs({k: v[idx] for k, v in enc.items()}, {k: v[idx] for k, v in llm.items()})
        return assemble(ids[idx], p1, (1 - w) * p2 + w * aux_p2[idx], (1 - w) * ptl + w * aux_ptl[idx], pq, *FROZEN)
    pred = assemble(ids, *v9_probs(enc, llm), *FROZEN)
    chosen = {}
    for f in sorted(set(fold)):
        tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
        best = (-1, 0.0)
        for w in [0.0, 0.1, 0.2, 0.3, 0.4]:
            s = weighted_score(df.iloc[tr], fused(tr, w), "with_na")[0]
            if s > best[0]:
                best = (s, w)
        chosen[f] = best[1]
        held = fused(te, chosen[f])
        pred.loc[pred.index[te], held.columns] = held.values
    delta = weighted_score(df, pred, "with_na")[0] - base
    print(f"[ling-feat fusion] nested-CV delta={delta:+.5f} (chosen w={list(chosen.values())}) "
          f"-> {'ACCEPT' if delta > 0.001 else 'reject'}")


if __name__ == "__main__":
    main()
