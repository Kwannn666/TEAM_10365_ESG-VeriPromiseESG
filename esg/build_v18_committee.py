"""V18 PROBE (deliberate slot-spend) = V12 + cached LLM committee, best DIRECTION only.
V17 full committee was +0.0003 with 62%-wrong flips because the promise direction hurt
(promise -0.0017, quality -0.0028) while only the evidence direction helped (+0.0051,
the v11 evidence-No family that DOES transfer). Here we test promise-only / evidence-only
/ full and DEPLOY the best-OOF variant as a probe.

NOTE: this is an information probe to use a daily slot; it is NOT expected to beat V12
in expectation. v12 (sub_v12_promise_no_cascade.csv) MUST be the final upload before the
6/17 close (private = last upload). Run: python -m esg.build_v18_committee"""
import json

import numpy as np

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.data_utils import NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]
ENC_NO = 0.5  # encoder No-vote threshold (prob of Yes < 0.5)


def load_lab(path):
    return {str(r["id"]): r for r in json.load(open(f"runs/{path}", encoding="utf-8"))}


def committee_flip(v12, ids, enc1, enc2, sonnet, haiku, do_pro, do_ev):
    out = v12.reset_index(drop=True).copy()
    Pr = out["promise_status"].to_numpy().copy()
    E = out["evidence_status"].to_numpy().copy()
    Q = out["evidence_quality"].to_numpy().copy()
    T = out["verification_timeline"].to_numpy().copy()
    npro = nev = 0
    for i, rid in enumerate(ids):
        s, h = sonnet.get(str(rid), {}), haiku.get(str(rid), {})
        if do_pro and Pr[i] == "Yes":
            no = int(enc1[i] < ENC_NO) + int(s.get("promise_status") == "No") + int(h.get("promise_status") == "No")
            if no >= 2:
                Pr[i] = "No"; E[i] = NA; Q[i] = NA; T[i] = NA; npro += 1
                continue
        if do_ev and Pr[i] == "Yes" and E[i] == "Yes":
            no = int(enc2[i] < ENC_NO) + int(s.get("evidence_status") == "No") + int(h.get("evidence_status") == "No")
            if no >= 2:
                E[i] = "No"; Q[i] = NA; nev += 1
    out["promise_status"], out["evidence_status"] = Pr, E
    out["evidence_quality"], out["verification_timeline"] = Q, T
    return out, npro, nev


def main():
    df = load_labeled().reset_index(drop=True)
    ids = df["id"].tolist()
    P = parts(df, "oof")
    fsc = feat_score(df["data"])
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    base = weighted_score(df, v12, "with_na")[0]
    sonnet, haiku = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    print(f"V12 OOF base = {base:.5f}\n")

    variants = {"promise_only": (True, False), "evidence_only": (False, True), "full": (True, True)}
    scored = {}
    for name, (dp, de) in variants.items():
        full, npro, nev = committee_flip(v12, ids, P[4], P[6], sonnet, haiku, dp, de)
        inc = weighted_score(df, full, "with_na")[0] - base
        fl = {t: task_f1(df[t], full[t], t, "with_na") for t in TASKS}
        scored[name] = (inc, dp, de, npro, nev)
        print(f"[{name:13s}] inc={inc:+.5f}  flips(pro={npro},ev={nev})  "
              f"P{fl['promise_status']:.3f} E{fl['evidence_status']:.3f} "
              f"Q{fl['evidence_quality']:.3f} T{fl['verification_timeline']:.3f}")

    best = max(scored, key=lambda k: scored[k][0])
    inc, dp, de, npro, nev = scored[best]
    print(f"\nbest OOF variant = {best} (inc {inc:+.5f})")
    if inc <= 0:
        print("WARNING: best variant is net-negative on OOF — probe likely LOWERS public. "
              "Building anyway per explicit slot-spend request; do NOT leave as final upload.")

    te = load_split("test")
    TP = parts(te, "te")
    v12_te = build_pred(te["id"], TP, feat_score(te["data"]), BASE_EV, BASE_PR)
    s_t, h_t = load_lab("llm_fewshot_test_sonnet.json"), load_lab("llm_fewshot_test_haiku.json")
    sub, tpro, tev = committee_flip(v12_te, te["id"].tolist(), TP[4], TP[6], s_t, h_t, dp, de)
    sub = sub.reset_index(drop=True)
    print(f"test flips: promise={tpro} evidence={tev}")
    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in TASKS:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    out = SUB_DIR / f"sub_v18_committee_{best}.csv"
    write_submission(sub, out)
    print(f"\nPROBE built: {out.name}")
    print("UPLOAD PROTOCOL: spend a slot on this today for public signal; "
          "RE-UPLOAD sub_v12_promise_no_cascade.csv before the 6/17 close (private = last upload).")


if __name__ == "__main__":
    main()
