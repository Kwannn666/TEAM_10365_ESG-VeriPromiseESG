"""Self-training probe: add high-confidence test pseudo-labels (from the v4
blend's test probs) to each fold's training set, retrain all 4 heads, patch npz.
Run: python -m esg.run_pseudo <model_name> <seed>"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from esg.cascade import QUALITY_CLASSES, TIMELINE_CLASSES
from esg.data_utils import RUNS_DIR, load_labeled, load_split
from esg.encoder_lib import free, predict_proba, train_task
from esg.run_cv import strat_key

BLEND = ["cv_chinese-lert-base_seed42", "cv_chinese-roberta-wwm-ext_seed42",
         "cv_chinese-macbert-base_seed42", "cv_chinese-lert-base_seed1",
         "cv_chinese-roberta-wwm-ext_seed1"]
CONF_BIN, CONF_TL, CONF_Q = 0.92, 0.85, 0.85


def main():
    model_name, seed = sys.argv[1], int(sys.argv[2])
    short = model_name.split("/")[-1]
    src = RUNS_DIR / f"cv_{short}_seed{seed}.npz"
    dst = RUNS_DIR / f"cv_{short}_seed{seed}_pseudo.npz"

    Z = [np.load(RUNS_DIR / f"{n}.npz") for n in BLEND]
    te_p1 = np.mean([z["te_p1"] for z in Z], axis=0)
    te_p2 = np.mean([z["te_p2"] for z in Z], axis=0)
    te_ptl = np.mean([z["te_ptl"] for z in Z], axis=0)
    te_pq = np.mean([z["te_pq"] for z in Z], axis=0)

    te = load_split("test").reset_index(drop=True)
    t = te["data"]

    p1_lab = np.where(te_p1 >= 0.5625, "Yes", "No")
    p1_conf = np.maximum(te_p1, 1 - te_p1) >= CONF_BIN
    ps_promise = pd.DataFrame({"data": t[p1_conf], "y": p1_lab[p1_conf]})

    yes = p1_lab == "Yes"
    p2_lab = np.where(te_p2 >= 0.2, "Yes", "No")
    p2_conf = yes & p1_conf & (np.maximum(te_p2, 1 - te_p2) >= CONF_BIN)
    ps_evidence = pd.DataFrame({"data": t[p2_conf], "y": p2_lab[p2_conf]})

    tl_idx = te_ptl.argmax(1)
    tl_conf = yes & p1_conf & (te_ptl.max(1) >= CONF_TL)
    ps_timeline = pd.DataFrame({"data": t[tl_conf],
                                "y": np.array(TIMELINE_CLASSES)[tl_idx[tl_conf]]})

    ev_yes = yes & (p2_lab == "Yes")
    q_lab = np.where(te_pq[:, 1] >= 0.3375, "Not Clear", "Clear")
    q_conf = ev_yes & p2_conf & (np.maximum(te_pq[:, 1], 1 - te_pq[:, 1]) >= CONF_Q)
    ps_quality = pd.DataFrame({"data": t[q_conf], "y": q_lab[q_conf]})

    for name, ps in [("promise", ps_promise), ("evidence", ps_evidence),
                     ("timeline", ps_timeline), ("quality", ps_quality)]:
        print(f"pseudo {name}: {len(ps)} rows | {ps['y'].value_counts().to_dict()}",
              flush=True)

    df = load_labeled()
    z = dict(np.load(src))
    n = len(df)
    oof_p1, oof_p2 = np.zeros(n), np.zeros(n)
    oof_ptl = np.zeros((n, len(TIMELINE_CLASSES)))
    oof_pq = np.zeros((n, len(QUALITY_CLASSES)))
    tep1 = np.zeros(len(te))
    tep2 = np.zeros(len(te))
    teptl = np.zeros((len(te), len(TIMELINE_CLASSES)))
    tepq = np.zeros((len(te), len(QUALITY_CLASSES)))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    t0 = time.time()
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, strat_key(df))):
        tr = df.iloc[tr_idx]
        va_texts = df.iloc[va_idx]["data"]

        texts = pd.concat([tr["data"], ps_promise["data"]], ignore_index=True)
        labels = pd.concat([tr["promise_status"], ps_promise["y"]], ignore_index=True)
        m, tok = train_task(model_name, texts, labels, ["No", "Yes"],
                            epochs=4, seed=seed + fold, verbose=False)
        oof_p1[va_idx] = predict_proba(m, tok, va_texts)[:, 1]
        tep1 += predict_proba(m, tok, te["data"])[:, 1] / 5
        free(m)

        tr_yes = tr[tr.promise_status == "Yes"]
        texts = pd.concat([tr_yes["data"], ps_evidence["data"]], ignore_index=True)
        labels = pd.concat([tr_yes["evidence_status"], ps_evidence["y"]],
                           ignore_index=True)
        m, tok = train_task(model_name, texts, labels, ["No", "Yes"],
                            epochs=5, seed=seed + fold, verbose=False)
        oof_p2[va_idx] = predict_proba(m, tok, va_texts)[:, 1]
        tep2 += predict_proba(m, tok, te["data"])[:, 1] / 5
        free(m)

        texts = pd.concat([tr_yes["data"], ps_timeline["data"]], ignore_index=True)
        labels = pd.concat([tr_yes["verification_timeline"], ps_timeline["y"]],
                           ignore_index=True)
        m, tok = train_task(model_name, texts, labels, TIMELINE_CLASSES,
                            epochs=6, seed=seed + fold, verbose=False)
        oof_ptl[va_idx] = predict_proba(m, tok, va_texts)
        teptl += predict_proba(m, tok, te["data"]) / 5
        free(m)

        tr_ev = tr[(tr.evidence_status == "Yes") & (tr.evidence_quality != "Misleading")]
        texts = pd.concat([tr_ev["data"], ps_quality["data"]], ignore_index=True)
        labels = pd.concat([tr_ev["evidence_quality"], ps_quality["y"]],
                           ignore_index=True)
        m, tok = train_task(model_name, texts, labels, QUALITY_CLASSES,
                            epochs=5, seed=seed + fold, verbose=False)
        oof_pq[va_idx] = predict_proba(m, tok, va_texts)
        tepq += predict_proba(m, tok, te["data"]) / 5
        free(m)
        print(f"fold {fold} done ({time.time() - t0:.0f}s)", flush=True)

    z.update(oof_p1=oof_p1, oof_p2=oof_p2, oof_ptl=oof_ptl, oof_pq=oof_pq,
             te_p1=tep1, te_p2=tep2, te_ptl=teptl, te_pq=tepq)
    np.savez(dst, **z)
    print(f"wrote {dst}", flush=True)


if __name__ == "__main__":
    main()
