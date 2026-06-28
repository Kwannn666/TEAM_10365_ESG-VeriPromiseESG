"""V23 = explicit-date timeline correction (NO class-prior bias; offline; no GPT).
Base = V18. ONLY change verification_timeline when the sentence contains an EXPLICIT
target year / relative time phrase that maps to a different class than V18; no explicit
time -> no change. Base year = 2024 (report year). Touches ONLY timeline, only on
promise=Yes rows. Build iff OOF over V18 > +0.0015. Run: python -m esg.build_v23_timeline"""
import re

import numpy as np

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]
BASE_YEAR = 2024


def v18_of(df, P, fsc, son, hai):
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    return v18


def timeline_from_text(t):
    t = str(t)
    yrs = [int(y) for y in re.findall(r"(20[2-5]\d)", t) if 2024 <= int(y) <= 2055]
    for m in re.findall(r"民國\s*(\d{2,3})\s*年", t):
        y = int(m) + 1911
        if 2024 <= y <= 2055:
            yrs.append(y)
    rel = [int(x) for x in re.findall(r"(\d{1,2})\s*年(?:內|前|後)", t)]
    cls = None
    if yrs:
        d = max(yrs) - BASE_YEAR
        cls = ("already" if d <= 0 else "within_2_years" if d <= 2
               else "between_2_and_5_years" if d <= 5 else "more_than_5_years")
    elif rel:
        r = min(rel)
        cls = ("within_2_years" if r <= 2 else "between_2_and_5_years" if r <= 5 else "more_than_5_years")
    return cls


def apply_tl(v18, texts):
    out = v18.reset_index(drop=True).copy()
    P = out["promise_status"].to_numpy()
    T = out["verification_timeline"].to_numpy().copy()
    n = 0
    for i, t in enumerate(texts):
        if P[i] != "Yes":
            continue
        c = timeline_from_text(t)
        if c and c != T[i]:
            T[i] = c
            n += 1
    out["verification_timeline"] = T
    return out, n


def main():
    df = load_labeled().reset_index(drop=True)
    P = parts(df, "oof")
    fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v18 = v18_of(df, P, fsc, son, hai)
    base = weighted_score(df, v18, "with_na")[0]
    full, n_oof = apply_tl(v18, df["data"].tolist())
    inc = weighted_score(df, full, "with_na")[0] - base
    t0 = task_f1(df["verification_timeline"], v18["verification_timeline"], "verification_timeline", "with_na")
    t1 = task_f1(df["verification_timeline"], full["verification_timeline"], "verification_timeline", "with_na")
    # precision of the changes vs gold
    g = df["verification_timeline"].to_numpy()
    ch = full["verification_timeline"].to_numpy() != v18["verification_timeline"].to_numpy()
    prec = (g[ch] == full["verification_timeline"].to_numpy()[ch]).mean() if ch.sum() else 0
    print(f"V18 OOF base = {base:.5f}")
    print(f"explicit-date timeline changes: {n_oof}  | timeline F1 {t0:.4f}->{t1:.4f}  | change precision {prec:.1%}")
    print(f"OOF incremental over V18 = {inc:+.5f}")
    if inc <= 0.0015:
        print("-> <= +0.0015. Do NOT produce submission; V18 stays best.")
        return
    te = load_split("test")
    TP = parts(te, "te")
    s_t, h_t = load_lab("llm_fewshot_test_sonnet.json"), load_lab("llm_fewshot_test_haiku.json")
    v18_te = v18_of(te, TP, feat_score(te["data"]), s_t, h_t)
    sub, n_te = apply_tl(v18_te, te["data"].tolist())
    sub = sub.reset_index(drop=True)
    print(f"-> PASS. test timeline changes = {n_te}. building...")
    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in TASKS:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v23_timeline_explicit.csv")


if __name__ == "__main__":
    main()
