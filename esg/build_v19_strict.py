"""V19_strict_evidence_committee = V12 base + STRICT evidence-only committee.
Higher-precision subset of V18: flip evidence Yes->No ONLY when BOTH Sonnet=No AND
Haiku=No (drop V18's single-LLM+encoder 2/3 flips that likely didn't transfer:
V18 OOF +0.00171 -> public only +0.00083). Hypothesis: the both-LLM-agree subset
transfers closer to 1:1 and may beat V18.

Rules: only evidence_status==Yes rows; flip iff Sonnet=No AND Haiku=No; on flip set
evidence_quality=N/A; do NOT touch promise_status or verification_timeline. Build iff
OOF incremental over V12 > +0.0005 and test flips reasonable. If public <= V18
(0.6313020), revert to V18. Run: python -m esg.build_v19_strict"""
import json

import numpy as np

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.data_utils import NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]
TEST_FLIP_MAX = 50


def load_lab(path):
    return {str(r["id"]): r for r in json.load(open(f"runs/{path}", encoding="utf-8"))}


def strict_evidence_flip(base, ids, sonnet, haiku):
    out = base.reset_index(drop=True).copy()
    Pr = out["promise_status"].to_numpy()
    E = out["evidence_status"].to_numpy().copy()
    Q = out["evidence_quality"].to_numpy().copy()
    n = 0
    for i, rid in enumerate(ids):
        if Pr[i] == "Yes" and E[i] == "Yes":
            s, h = sonnet.get(str(rid), {}), haiku.get(str(rid), {})
            if s.get("evidence_status") == "No" and h.get("evidence_status") == "No":
                E[i] = "No"; Q[i] = NA; n += 1
    out["evidence_status"], out["evidence_quality"] = E, Q
    return out, n


def main():
    df = load_labeled().reset_index(drop=True)
    ids = df["id"].tolist()
    P = parts(df, "oof")
    fsc = feat_score(df["data"])
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    base = weighted_score(df, v12, "with_na")[0]
    sonnet, haiku = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")

    full, n_oof = strict_evidence_flip(v12, ids, sonnet, haiku)
    inc = weighted_score(df, full, "with_na")[0] - base
    e0 = task_f1(df["evidence_status"], v12["evidence_status"], "evidence_status", "with_na")
    e1 = task_f1(df["evidence_status"], full["evidence_status"], "evidence_status", "with_na")
    q0 = task_f1(df["evidence_quality"], v12["evidence_quality"], "evidence_quality", "with_na")
    q1 = task_f1(df["evidence_quality"], full["evidence_quality"], "evidence_quality", "with_na")
    print(f"V12 OOF base = {base:.5f}   (V18 evidence_only OOF was +0.00171 for comparison)")
    print(f"OOF incremental over V12 = {inc:+.5f}")
    print(f"  evidence_status  F1 {e0:.4f} -> {e1:.4f}  ({e1-e0:+.4f})")
    print(f"  evidence_quality F1 {q0:.4f} -> {q1:.4f}  ({q1-q0:+.4f})")
    print(f"  OOF flipped rows = {n_oof}")
    # precision of the flips vs gold
    g = df["evidence_status"].to_numpy()
    ch = (full["evidence_status"].to_numpy() == "No") & (v12["evidence_status"].to_numpy() == "Yes")
    if ch.sum():
        ok = int((g[ch] == "No").sum())
        print(f"  flip precision (gold=No): {ok}/{int(ch.sum())} = {ok/ch.sum():.1%}  (V18 2/3 was ~68%)")

    te = load_split("test")
    TP = parts(te, "te")
    v12_te = build_pred(te["id"], TP, feat_score(te["data"]), BASE_EV, BASE_PR)
    s_t, h_t = load_lab("llm_fewshot_test_sonnet.json"), load_lab("llm_fewshot_test_haiku.json")
    sub, n_te = strict_evidence_flip(v12_te, te["id"].tolist(), s_t, h_t)
    print(f"  test flipped rows = {n_te}")

    if inc <= 0.0005:
        print(f"\n-> OOF incremental {inc:+.5f} <= +0.0005. Do NOT submit V19; V18 stays best.")
        return
    if n_te > TEST_FLIP_MAX:
        print(f"\n-> test flips {n_te} > {TEST_FLIP_MAX}; too many. V18 stays best.")
        return

    sub = sub.reset_index(drop=True)
    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in TASKS:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v19_strict_evidence.csv")
    print("\n-> PROBE built: sub_v19_strict_evidence.csv")
    print("UPLOAD: if public > V18 0.6313020 keep V19, else re-upload sub_v18_committee_evidence_only.csv.")


if __name__ == "__main__":
    main()
