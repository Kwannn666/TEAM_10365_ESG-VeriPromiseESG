"""Weighted Macro-F1 under the candidate N/A conventions.

The official formula: total = 0.20*F1(promise) + 0.30*F1(evidence)
                            + 0.35*F1(clarity) + 0.15*F1(timeline)
What is unknown is whether each task's Macro-F1 averages over the N/A class
too. We therefore score every prediction under three conventions:

  with_na     - N/A counts as a class in the macro average (promise has no N/A)
  no_na       - all rows kept, but only the active classes enter the average
  active_rows - rows whose true label is N/A are dropped, active classes only
"""
import pandas as pd
from sklearn.metrics import f1_score

from esg.data_utils import ACTIVE_CLASSES, NA, TASKS, WEIGHTS

CONVENTIONS = ["with_na", "no_na", "active_rows"]


def task_f1(y_true, y_pred, task: str, convention: str) -> float:
    yt = list(map(str, y_true))
    yp = list(map(str, y_pred))
    if task == "promise_status" or convention == "no_na":
        labels = ACTIVE_CLASSES[task][:]
    elif convention == "with_na":
        labels = ACTIVE_CLASSES[task] + [NA]
    elif convention == "active_rows":
        keep = [i for i, t in enumerate(yt) if t != NA]
        yt = [yt[i] for i in keep]
        yp = [yp[i] for i in keep]
        labels = ACTIVE_CLASSES[task][:]
    else:
        raise ValueError(convention)
    return f1_score(yt, yp, labels=labels, average="macro", zero_division=0)


def weighted_score(df_true: pd.DataFrame, df_pred: pd.DataFrame, convention: str = "with_na"):
    m = df_true[["id"] + TASKS].merge(
        df_pred[["id"] + TASKS], on="id", suffixes=("_true", "_pred")
    )
    if len(m) != len(df_true):
        raise ValueError(f"id mismatch: truth {len(df_true)} rows, merged {len(m)}")
    per = {t: task_f1(m[f"{t}_true"], m[f"{t}_pred"], t, convention) for t in TASKS}
    total = sum(WEIGHTS[t] * per[t] for t in TASKS)
    return total, per


def report_all(df_true: pd.DataFrame, df_pred: pd.DataFrame, name: str = "") -> str:
    lines = [f"== {name} =="] if name else []
    for conv in CONVENTIONS:
        total, per = weighted_score(df_true, df_pred, conv)
        per_s = " ".join(
            f"{t.replace('_status','').replace('verification_','').replace('evidence_','ev_')}"
            f"={per[t]:.4f}"
            for t in TASKS
        )
        lines.append(f"[{conv:>11}] total={total:.7f} | {per_s}")
    out = "\n".join(lines)
    print(out, flush=True)
    return out
