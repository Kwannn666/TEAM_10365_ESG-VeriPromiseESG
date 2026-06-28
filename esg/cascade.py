"""Assemble cascade predictions from per-task probabilities + tune thresholds."""
import numpy as np
import pandas as pd

from esg.data_utils import ACTIVE_CLASSES, NA, TASKS
from esg.metric import weighted_score

TIMELINE_CLASSES = ACTIVE_CLASSES["verification_timeline"]
QUALITY_CLASSES = ["Clear", "Not Clear"]  # Misleading handled by a later layer


def assemble(ids, p_promise_yes, p_evidence_yes, p_timeline, p_quality,
             t1=0.5, t2=0.5, t3=0.5) -> pd.DataFrame:
    """p_promise_yes/(n,), p_evidence_yes/(n,), p_timeline/(n,4), p_quality/(n,2)."""
    n = len(ids)
    promise = np.where(p_promise_yes >= t1, "Yes", "No")
    timeline = np.full(n, NA, dtype=object)
    evidence = np.full(n, NA, dtype=object)
    quality = np.full(n, NA, dtype=object)

    yes = promise == "Yes"
    tl_idx = p_timeline.argmax(axis=1)
    timeline[yes] = np.array(TIMELINE_CLASSES, dtype=object)[tl_idx[yes]]
    evidence[yes] = np.where(p_evidence_yes[yes] >= t2, "Yes", "No")

    ev_yes = yes & (evidence == "Yes")
    quality[ev_yes] = np.where(p_quality[ev_yes, 1] >= t3, "Not Clear", "Clear")

    return pd.DataFrame({
        "id": ids,
        "promise_status": promise,
        "verification_timeline": timeline,
        "evidence_status": evidence,
        "evidence_quality": quality,
    })


def tune_thresholds(truth: pd.DataFrame, ids, p1, p2, ptl, pq,
                    convention="no_na", verbose=True):
    """Joint grid search of (t1, t2, t3) maximizing the weighted total.
    Coarse 0.05..0.95 step .05, then fine step .0125 around the optimum."""
    from sklearn.metrics import f1_score

    tt = truth.set_index(truth["id"].astype(str)).loc[[str(i) for i in ids]]
    y_true = {t: tt[t].to_numpy() for t in TASKS}
    active_mask = {t: y_true[t] != NA for t in TASKS}

    def task_score(task, y_pred):
        if task == "promise_status" or convention == "no_na":
            return f1_score(y_true[task], y_pred, labels=ACTIVE_CLASSES[task],
                            average="macro", zero_division=0)
        if convention == "with_na":
            return f1_score(y_true[task], y_pred, labels=ACTIVE_CLASSES[task] + [NA],
                            average="macro", zero_division=0)
        m = active_mask[task]
        return f1_score(y_true[task][m], y_pred[m], labels=ACTIVE_CLASSES[task],
                        average="macro", zero_division=0)

    from esg.data_utils import WEIGHTS

    def score(t1, t2, t3):
        pred = assemble(ids, p1, p2, ptl, pq, t1, t2, t3)
        return sum(WEIGHTS[t] * task_score(t, pred[t].to_numpy()) for t in TASKS)

    def grid(c1, c2, c3, start=(-1.0, 0.5, 0.5, 0.5)):
        best = start
        for t1 in c1:
            for t2 in c2:
                for t3 in c3:
                    s = score(t1, t2, t3)
                    if s > best[0]:
                        best = (s, float(t1), float(t2), float(t3))
        return best

    coarse = np.arange(0.05, 0.951, 0.05)
    b = grid(coarse, coarse, coarse)
    fine = [np.clip(np.arange(c - 0.05, c + 0.0501, 0.0125), 0.01, 0.99)
            for c in b[1:]]
    b = grid(fine[0], fine[1], fine[2], start=b)
    best = (b[0], round(b[1], 4), round(b[2], 4), round(b[3], 4))
    if verbose:
        print(f"  tuned [{convention}]: total={best[0]:.5f} t1={best[1]} t2={best[2]} t3={best[3]}",
              flush=True)
    return best
