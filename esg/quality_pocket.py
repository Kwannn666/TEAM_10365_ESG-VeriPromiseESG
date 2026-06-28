"""Quality SELECTIVE pocket (GPT route B): NOT a whole-column re-predict (that failed 8x),
but a nested-OOF meta-gate that overrides V12's Clear<->NotClear ONLY where a meta-classifier is
HIGHLY confident AND disagrees with V12 -- abstaining everywhere else. If a high-precision pocket
exists (rescue>=0.65 on >=15 rows), it is a candidate; else STOP (quality is noise-bound).
Run: python -m esg.quality_pocket"""
import re

import numpy as np
from sklearn.linear_model import LogisticRegression

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import load_lab
from esg.data_utils import load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1

Q = ["Clear", "Not Clear"]
NUM = lambda s: bool(re.search(r"\d", s))
PCT = lambda s: bool(re.search(r"\d+(?:\.\d+)?\s*[%％]", s))
BASEYR = lambda s: bool(re.search(r"基準年|相較\d{0,4}|較\d{4}年|對比", s))
DONE = lambda s: bool(re.search(r"已(達成|完成|減少|降低|提高|實現)|達成率|實績|累計", s))
VAGUE = lambda s: bool(re.search(r"致力|持續推動|積極(落實|推動)|努力|不遺餘力|戮力", s))


def main():
    df = load_labeled().reset_index(drop=True)
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    fold = np.load("runs/cv_chinese-lert-base_seed42.npz")["fold"]
    ids = df["id"].tolist()
    pq = P[3]            # (n,2) [Clear, NotClear]
    gold = df["evidence_quality"].to_numpy()

    # active = V12 predicts evidence=Yes (quality Clear/NotClear) AND gold is Clear/NotClear (drop Misleading/N/A)
    act = (v12["evidence_status"].to_numpy() == "Yes") & np.isin(gold, Q)
    g = lambda s, v: np.array([s.get(str(i), {}).get("evidence_quality") == v for i in ids], float)
    feats = np.column_stack([
        pq[:, 0], pq[:, 1], np.abs(pq[:, 0] - pq[:, 1]),
        g(son, "Clear"), g(son, "Not Clear"), g(hai, "Clear"), g(hai, "Not Clear"),
        fsc.astype(float), df["data"].str.len().to_numpy() / 200.0,
        df["data"].map(NUM).astype(float), df["data"].map(PCT).astype(float),
        df["data"].map(BASEYR).astype(float), df["data"].map(DONE).astype(float),
        df["data"].map(VAGUE).astype(float)])
    feats = np.nan_to_num(feats, nan=0.0)
    y = (gold == "Not Clear").astype(int)        # 0=Clear, 1=NotClear

    base_q = v12["evidence_quality"].to_numpy()
    base_f1 = task_f1(df["evidence_quality"], base_q, "evidence_quality", "with_na")
    print(f"V12 quality base OOF F1(with_na) = {base_f1:.4f} | active(Clear/NotClear) rows = {int(act.sum())}")

    for TH in [0.85, 0.80, 0.75, 0.70]:
        newq = base_q.copy(); over = np.zeros(len(df), bool)
        for f in sorted(set(fold)):
            tr = (fold != f) & act; te = (fold == f) & act
            if tr.sum() < 20:
                continue
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5)
            clf.fit(feats[tr], y[tr])
            p = clf.predict_proba(feats[te])[:, 1]
            idx = np.where(te)[0]
            for j, i in enumerate(idx):
                pred = "Not Clear" if p[j] >= TH else ("Clear" if p[j] <= 1 - TH else None)
                if pred is not None and pred != base_q[i]:
                    newq[i] = pred; over[i] = True
        resc = int((over & (base_q != gold) & (newq == gold)).sum())
        broke = int((over & (base_q == gold) & (newq != gold)).sum())
        rp = resc / max(int(over.sum()), 1)
        new_f1 = task_f1(df["evidence_quality"], newq, "evidence_quality", "with_na")
        print(f"  TH={TH}: overrides={int(over.sum()):3d} rescued={resc} broke={broke} "
              f"rescue-prec={rp:.2f} | qF1 {base_f1:.4f}->{new_f1:.4f} ({new_f1-base_f1:+.4f})")
    print("\nverdict: a pocket is usable only if some TH gives overrides>=15, rescue-prec>=0.65, qF1 delta>0.")


if __name__ == "__main__":
    main()
