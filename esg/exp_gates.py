"""Paper-grounded next directions, nested-CV tested on top of v9:
 (A) extend the selective trust-gate (Geifman&El-Yaniv) to CLARITY (35% wt) and
     COMMITMENT — v9 only gated evidence.
 (B) Ding et al. (NeurIPS'23): use ENSEMBLE DISAGREEMENT (std across 5 encoders)
     as the gate signal for evidence instead of mean-confidence.
Accept: 5-fold nested-CV mean>+0.001 & min>=0. Run: python -m esg.exp_gates"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import load_labeled
from esg.metric import weighted_score

W = (0.0, 0.45, 0.15, 0.30)
TL_BIAS = np.array([0.1385, -0.2496, 0.2537, 0.0466])
EV_TAU = 0.40


def load():
    df = load_labeled().reset_index(drop=True)
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    enc = dict(p1=avg("oof_p1"), p2=avg("oof_p2"), ptl=avg("oof_ptl"), pq=avg("oof_pq"))
    # per-model evidence probs for disagreement signal
    ev_stack = np.stack([z["oof_p2"] for z in Z], axis=0)  # (5, n)
    return df, enc, dict(o1=o1, o2=o2, otl=otl, oq=oq), Z[0]["fold"], ev_stack


def v9_probs(enc, llm, clarity_tau=None, commit_tau=None):
    p1 = mix(enc["p1"], llm["o1"], W[0])
    p2 = mix(enc["p2"], llm["o2"], W[1])
    p2 = np.where(np.abs(enc["p2"] - 0.5) > EV_TAU, enc["p2"], p2)  # evidence gate (v9)
    ptl = mix(enc["ptl"], llm["otl"], W[2]) + TL_BIAS[None, :]
    pq = mix(enc["pq"], llm["oq"], W[3])
    if clarity_tau is not None:
        conf = np.abs(enc["pq"][:, 1] - 0.5) > clarity_tau
        pq = np.where(conf[:, None], enc["pq"], pq)
    if commit_tau is not None:
        conf = np.abs(enc["p1"] - 0.5) > commit_tau
        p1 = np.where(conf, enc["p1"], p1)
    return p1, p2, ptl, pq


def score(df, ids, probs):
    return weighted_score(df, assemble(ids, *probs, *FROZEN), "with_na")[0]


def nested_gate(df, enc, llm, fold, kind, grid):
    ids = df["id"]
    base = score(df, ids, v9_probs(enc, llm))
    sub = lambda d, m: {k: v[m] for k, v in d.items()}
    deltas = []
    for _ in range(1):  # deterministic grid -> single nested-CV pass
        chosen = {}
        full = list(v9_probs(enc, llm))
        for f in sorted(set(fold)):
            tr = fold != f
            best = (score(df[tr], ids[tr], v9_probs(sub(enc, tr), sub(llm, tr))), None)
            for g in grid:
                kw = {kind: g}
                s = score(df[tr], ids[tr], v9_probs(sub(enc, tr), sub(llm, tr), **kw))
                if s > best[0]:
                    best = (s, g)
            chosen[f] = best[1]
            te = fold == f
            kw = {kind: chosen[f]} if chosen[f] is not None else {}
            held = v9_probs(sub(enc, te), sub(llm, te), **kw)
            for i, arr in enumerate(held):
                full[i][te] = arr
        deltas.append(score(df, ids, full) - base)
    d = np.array(deltas)
    print(f"[{kind}] base={base:.5f} nested-CV delta={d.mean():+.5f} (chosen={list(chosen.values())}) "
          f"-> {'ACCEPT' if d.mean() > 0.001 else 'reject'}")


def main():
    df, enc, llm, fold, ev_stack = load()

    # (A) extend selective trust-gate to clarity (35% wt) and commitment (20% wt)
    nested_gate(df, enc, llm, fold, "clarity_tau", [0.10, 0.15, 0.20, 0.25, 0.30, 0.40])
    nested_gate(df, enc, llm, fold, "commit_tau", [0.10, 0.20, 0.30, 0.40])

    # (B) Ding et al.: ensemble-disagreement gate for evidence (low std = confident -> trust encoder)
    ids = df["id"]
    base = score(df, ids, v9_probs(enc, llm))  # v9 already gates evidence by mean-conf
    disagree = ev_stack.std(axis=0)
    # replace evidence gate signal: trust encoder where disagreement < thr
    deltas = []
    chosen = {}
    full = list(v9_probs(enc, llm))
    p2_mix = mix(enc["p2"], llm["o2"], W[1])
    for f in sorted(set(fold)):
        tr = fold != f
        best = (-1, None)
        for thr in [0.02, 0.04, 0.06, 0.08, 0.10, 0.15]:
            p2g = np.where(disagree[tr] < thr, enc["p2"][tr], p2_mix[tr])
            probs = list(v9_probs({k: v[tr] for k, v in enc.items()}, {k: v[tr] for k, v in llm.items()}))
            probs[1] = p2g
            s = score(df[tr], ids[tr], probs)
            if s > best[0]:
                best = (s, thr)
        chosen[f] = best[1]
        te = fold == f
        p2g = np.where(disagree[te] < chosen[f], enc["p2"][te], p2_mix[te])
        probs = list(v9_probs({k: v[te] for k, v in enc.items()}, {k: v[te] for k, v in llm.items()}))
        probs[1] = p2g
        for i, arr in enumerate(probs):
            full[i][te] = arr
    d = score(df, ids, full) - base
    print(f"[evidence-disagreement-gate (Ding)] base={base:.5f} nested-CV delta={d:+.5f} "
          f"(chosen={list(chosen.values())}) -> {'ACCEPT' if d > 0.001 else 'reject'}")


if __name__ == "__main__":
    main()
