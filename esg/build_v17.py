"""V17 PROBE (cheap-first) = V12 + LLM-COMMITTEE on structural cascade candidates.
GPT's plan B wants a GPT-5.5 / Opus / Claude committee. Cost-discipline: FIRST test
the mechanism with the committee members we ALREADY have cached (zero API): the
encoder, Sonnet, and Haiku. Only if this cached 3-way committee shows a net-positive
OOF surface (> +0.001) is it worth spending on a GPT-5.5/Opus committee.

Committee rule (fold-safe; all votes are OOF predictions, no gold used):
- promise candidate = V12 predicts promise Yes. No-votes = [enc1<0.5, Sonnet=No, Haiku=No];
  >=2/3 No -> flip promise->No + cascade (evidence/quality/timeline = N/A).
- evidence candidate = V12 promise Yes AND evidence Yes. No-votes = [enc2<0.5, Sonnet=No,
  Haiku=No]; >=2/3 No -> evidence->No, quality=N/A.
Does NOT touch Misleading / clarity / full-timeline. No nested-CV needed (the 2/3 rule
has no gold-fit hyperparameter). Reports OOF delta + flip correctness vs gold.
Run: python -m esg.build_v17"""
import json

import numpy as np

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.data_utils import NA, load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1, weighted_score

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]


def load_lab(path):
    return {str(r["id"]): r for r in json.load(open(f"runs/{path}", encoding="utf-8"))}


def committee_flip(v12, ids, enc1, enc2, sonnet, haiku):
    out = v12.reset_index(drop=True).copy()
    P = out["promise_status"].to_numpy().copy()
    E = out["evidence_status"].to_numpy().copy()
    Q = out["evidence_quality"].to_numpy().copy()
    T = out["verification_timeline"].to_numpy().copy()
    npro = nev = 0
    pro_cand = ev_cand = 0
    for i, rid in enumerate(ids):
        s, h = sonnet.get(str(rid), {}), haiku.get(str(rid), {})
        if P[i] == "Yes":
            pro_cand += 1
            no = int(enc1[i] < 0.5) + int(s.get("promise_status") == "No") + int(h.get("promise_status") == "No")
            if no >= 2:
                P[i] = "No"; E[i] = NA; Q[i] = NA; T[i] = NA; npro += 1
                continue
        if P[i] == "Yes" and E[i] == "Yes":
            ev_cand += 1
            no = int(enc2[i] < 0.5) + int(s.get("evidence_status") == "No") + int(h.get("evidence_status") == "No")
            if no >= 2:
                E[i] = "No"; Q[i] = NA; nev += 1
    out["promise_status"], out["evidence_status"] = P, E
    out["evidence_quality"], out["verification_timeline"] = Q, T
    return out, dict(promise=npro, evidence=nev, pro_cand=pro_cand, ev_cand=ev_cand)


def main():
    df = load_labeled().reset_index(drop=True)
    ids = df["id"].tolist()
    P = parts(df, "oof")
    fsc = feat_score(df["data"])
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    base = weighted_score(df, v12, "with_na")[0]
    sonnet, haiku = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")

    full, c = committee_flip(v12, ids, P[4], P[6], sonnet, haiku)
    inc = weighted_score(df, full, "with_na")[0] - base
    print(f"V12 OOF base = {base:.5f}")
    print(f"candidates: promise={c['pro_cand']} evidence={c['ev_cand']}")
    print(f"committee (>=2/3 No) flipped: promise={c['promise']} evidence={c['evidence']}")
    print(f"OOF incremental over V12 = {inc:+.5f}")
    for t in TASKS:
        a, b = task_f1(df[t], v12[t], t, "with_na"), task_f1(df[t], full[t], t, "with_na")
        print(f"  {t:24s} {a:.4f} -> {b:.4f}  ({b-a:+.4f})")

    # correctness of the fired flips vs gold (is the committee right?)
    for col, name in [("promise_status", "promise"), ("evidence_status", "evidence")]:
        ch = full[col].to_numpy() != v12[col].to_numpy()
        ch = ch & (v12["promise_status"].to_numpy() == "Yes")  # restrict to direct flips
        n = int(ch.sum())
        if n:
            g = df[col].to_numpy()
            new_ok = int((full[col].to_numpy()[ch] == g[ch]).sum())
            old_ok = int((v12[col].to_numpy()[ch] == g[ch]).sum())
            print(f"  [{name}] fired={n} new-correct={new_ok} v12-was-correct-there={old_ok} net={new_ok-old_ok:+d}")

    print(f"\n-> {'ESCALATE to paid GPT-5.5/Opus committee' if inc > 0.001 else 'cached committee shows no surface; paid committee NOT worth the API spend; V12 stays final'}")


if __name__ == "__main__":
    main()
