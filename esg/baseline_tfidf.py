"""Cheap reference baseline: char n-gram TF-IDF + LogisticRegression cascade.
Train on train_1000, evaluate on val_1000. Run: python -m esg.baseline_tfidf"""
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from esg.data_utils import NA, RUNS_DIR, apply_hierarchy, load_split
from esg.metric import report_all


def fit_clf(texts, labels, seed=42):
    pipe = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=seed),
    )
    pipe.fit(texts, labels)
    return pipe


def main():
    tr, va = load_split("train"), load_split("val")

    m_promise = fit_clf(tr["data"], tr["promise_status"])

    tr_yes = tr[tr.promise_status == "Yes"]
    m_evidence = fit_clf(tr_yes["data"], tr_yes["evidence_status"])
    m_timeline = fit_clf(tr_yes["data"], tr_yes["verification_timeline"])

    tr_ev = tr[(tr.evidence_status == "Yes") & (tr.evidence_quality != "Misleading")]
    m_quality = fit_clf(tr_ev["data"], tr_ev["evidence_quality"])

    pred = va[["id"]].copy()
    pred["promise_status"] = m_promise.predict(va["data"])
    pred["verification_timeline"] = NA
    pred["evidence_status"] = NA
    pred["evidence_quality"] = NA

    yes_mask = pred["promise_status"] == "Yes"
    if yes_mask.any():
        texts = va.loc[yes_mask, "data"]
        pred.loc[yes_mask, "evidence_status"] = m_evidence.predict(texts)
        pred.loc[yes_mask, "verification_timeline"] = m_timeline.predict(texts)
    ev_mask = yes_mask & (pred["evidence_status"] == "Yes")
    if ev_mask.any():
        pred.loc[ev_mask, "evidence_quality"] = m_quality.predict(va.loc[ev_mask, "data"])
    pred = apply_hierarchy(pred)

    out = report_all(va, pred, "01_tfidf_lr (train->val)")
    RUNS_DIR.mkdir(exist_ok=True)
    Path(RUNS_DIR / "01_tfidf_lr.txt").write_text(out, encoding="utf-8")


if __name__ == "__main__":
    main()
