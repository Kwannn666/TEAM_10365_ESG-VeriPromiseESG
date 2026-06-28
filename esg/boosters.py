"""Post-assembly boosters for rare classes. Each is tuned on OOF and only
applied if it improves the OOF weighted total."""
import numpy as np
import pandas as pd

from esg.analyze_timeline_rules import report_year, rule_label
from esg.metric import weighted_score


def w2y_rule_fires(texts, urls) -> np.ndarray:
    return np.array([
        rule_label(t, report_year(u)) == "within_2_years"
        for t, u in zip(texts, urls)
    ])


def apply_w2y(pred: pd.DataFrame, fires: np.ndarray, p_already: np.ndarray,
              tau_a: float) -> pd.DataFrame:
    out = pred.copy()
    mask = fires & (out["promise_status"].to_numpy() == "Yes") & (p_already < tau_a)
    out.loc[mask, "verification_timeline"] = "within_2_years"
    return out


def tune_w2y(truth: pd.DataFrame, pred_oof: pd.DataFrame, fires: np.ndarray,
             p_already: np.ndarray, convention: str = "no_na"):
    """Return (best_total, tau_a or None). tau_a=None means booster off."""
    base, _ = weighted_score(truth, pred_oof, convention)
    best = (base, None)
    for tau in np.arange(0.30, 1.001, 0.05):
        cand = apply_w2y(pred_oof, fires, p_already, float(tau))
        total, _ = weighted_score(truth, cand, convention)
        if total > best[0]:
            best = (total, round(float(tau), 3))
    print(f"  w2y booster: base={base:.5f} best={best[0]:.5f} tau_a={best[1]}", flush=True)
    return best
