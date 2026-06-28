"""5-fold CV on train+val (2000 labeled rows): OOF probs + fold-averaged test probs.
Run: python -m esg.run_cv [model_name] [seed]"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from esg.cascade import (QUALITY_CLASSES, TIMELINE_CLASSES, assemble,
                         tune_thresholds)
from esg.data_utils import RUNS_DIR, load_labeled, load_split
from esg.encoder_lib import free, predict_proba, train_task
from esg.metric import report_all


def strat_key(df: pd.DataFrame) -> pd.Series:
    q = df.evidence_quality.replace({"Misleading": "Not Clear"})
    t = df.verification_timeline.replace({"within_2_years": "between_2_and_5_years"})
    key = df.promise_status + "|" + df.evidence_status + "|" + q + "|" + t
    counts = key.value_counts()
    rare = key.map(counts) < 5
    key[rare] = df.promise_status[rare] + "|" + df.evidence_status[rare]
    counts = key.value_counts()
    rare = key.map(counts) < 5
    key[rare] = df.promise_status[rare]
    return key


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "hfl/chinese-lert-base"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    bs = int(sys.argv[3]) if len(sys.argv) > 3 else 16  # smaller for large models
    short = model_name.split("/")[-1]
    tag = f"cv_{short}_seed{seed}"
    t0 = time.time()

    df = load_labeled()
    te = load_split("test")
    n, nt = len(df), len(te)

    oof_p1 = np.zeros(n)
    oof_p2 = np.zeros(n)
    oof_ptl = np.zeros((n, len(TIMELINE_CLASSES)))
    oof_pq = np.zeros((n, len(QUALITY_CLASSES)))
    te_p1 = np.zeros(nt)
    te_p2 = np.zeros(nt)
    te_ptl = np.zeros((nt, len(TIMELINE_CLASSES)))
    te_pq = np.zeros((nt, len(QUALITY_CLASSES)))
    fold_of = np.full(n, -1)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, strat_key(df))):
        ft0 = time.time()
        tr = df.iloc[tr_idx]
        va_texts = df.iloc[va_idx]["data"]
        fold_of[va_idx] = fold
        print(f"### fold {fold}: train={len(tr_idx)} oof={len(va_idx)}", flush=True)

        m, tok = train_task(model_name, tr["data"], tr["promise_status"],
                            ["No", "Yes"], epochs=4, seed=seed + fold, verbose=False, batch_size=bs)
        oof_p1[va_idx] = predict_proba(m, tok, va_texts)[:, 1]
        te_p1 += predict_proba(m, tok, te["data"])[:, 1] / 5
        free(m)

        tr_yes = tr[tr.promise_status == "Yes"]
        m, tok = train_task(model_name, tr_yes["data"], tr_yes["evidence_status"],
                            ["No", "Yes"], epochs=5, seed=seed + fold, verbose=False, batch_size=bs)
        oof_p2[va_idx] = predict_proba(m, tok, va_texts)[:, 1]
        te_p2 += predict_proba(m, tok, te["data"])[:, 1] / 5
        free(m)

        m, tok = train_task(model_name, tr_yes["data"], tr_yes["verification_timeline"],
                            TIMELINE_CLASSES, epochs=6, seed=seed + fold, verbose=False, batch_size=bs)
        oof_ptl[va_idx] = predict_proba(m, tok, va_texts)
        te_ptl += predict_proba(m, tok, te["data"]) / 5
        free(m)

        tr_ev = tr[(tr.evidence_status == "Yes") & (tr.evidence_quality != "Misleading")]
        m, tok = train_task(model_name, tr_ev["data"], tr_ev["evidence_quality"],
                            QUALITY_CLASSES, epochs=5, seed=seed + fold, verbose=False, batch_size=bs)
        oof_pq[va_idx] = predict_proba(m, tok, va_texts)
        te_pq += predict_proba(m, tok, te["data"]) / 5
        free(m)
        print(f"### fold {fold} done in {time.time() - ft0:.0f}s", flush=True)

    pred = assemble(df["id"], oof_p1, oof_p2, oof_ptl, oof_pq)
    out1 = report_all(df, pred, f"{tag} OOF default")
    best = tune_thresholds(df, df["id"], oof_p1, oof_p2, oof_ptl, oof_pq, "no_na")
    pred_t = assemble(df["id"], oof_p1, oof_p2, oof_ptl, oof_pq, best[1], best[2], best[3])
    out2 = report_all(df, pred_t, f"{tag} OOF tuned t1={best[1]} t2={best[2]} t3={best[3]}")

    RUNS_DIR.mkdir(exist_ok=True)
    np.savez(RUNS_DIR / f"{tag}.npz",
             ids=df["id"].astype(int).to_numpy(), fold=fold_of,
             oof_p1=oof_p1, oof_p2=oof_p2, oof_ptl=oof_ptl, oof_pq=oof_pq,
             te_ids=te["id"].astype(int).to_numpy(),
             te_p1=te_p1, te_p2=te_p2, te_ptl=te_ptl, te_pq=te_pq,
             thresholds=np.array(best[1:]))
    (RUNS_DIR / f"{tag}.txt").write_text(out1 + "\n" + out2, encoding="utf-8")
    print(f"total {time.time() - t0:.0f}s -> runs/{tag}.npz", flush=True)


if __name__ == "__main__":
    main()
