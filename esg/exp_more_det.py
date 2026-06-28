"""Two more conservative detectors on top of v11 (relaxed accept: overall nested-CV
>+0.001, per v11 calibration):
 A) clarity REVERSE: Not Clear->Clear where enc Not-Clear conf low AND Sonnet=Clear
    AND feature-rich (we over-predict Not Clear: precision 0.325).
 B) promise Yes->No where enc promise low AND Sonnet=No AND feat-poor (cascades
    all downstream to N/A). Run: python -m esg.exp_more_det"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import NA, load_labeled
from esg.exp_evno import feat_score
from esg.exp_clno import parts, v11_pred
from esg.metric import task_f1, weighted_score

DET_TAU = 0.75


def nested(df, fold, base_pred, ids, flip_fn, grid):
    base = weighted_score(df, base_pred, "with_na")[0]
    pred_full = base_pred.copy()
    chosen = {}
    for f in sorted(set(fold)):
        tr = fold != f
        bp = base_pred[df.index.isin(np.where(tr)[0])]
        best = (weighted_score(df[tr], bp, "with_na")[0], None)
        for g in grid:
            c, _ = flip_fn(bp, tr, g)
            s = weighted_score(df[tr], c, "with_na")[0]
            if s > best[0]:
                best = (s, g)
        chosen[f] = best[1]
        te = fold == f
        bpt = base_pred[df.index.isin(np.where(te)[0])]
        held = flip_fn(bpt, te, chosen[f])[0] if chosen[f] is not None else bpt
        pred_full.loc[pred_full.index[te], held.columns] = held.values
    delta = weighted_score(df, pred_full, "with_na")[0] - base
    return delta, list(chosen.values()), pred_full


def main():
    df = load_labeled().reset_index(drop=True)
    ids = df["id"]
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof")
    p1, p2, ptl, pq, enc2, o2, encq, oq = P
    fsc = feat_score(df["data"])
    base_pred = v11_pred(df, P, ids, fsc)
    base = weighted_score(df, base_pred, "with_na")[0]
    print(f"v11 OOF base = {base:.5f}\n")

    enc_nc = encq[:, 1] / (encq.sum(1) + 1e-9)
    enc_clear = encq[:, 0] / (encq.sum(1) + 1e-9)
    sonnet_clear = oq[:, 0] > oq[:, 1]

    # A) clarity reverse: Not Clear -> Clear
    def flipA(pred, mask, tau):
        out = pred.copy()
        idx = df.index.isin(np.where(mask)[0])
        sub = out.index
        cand = ((out["evidence_quality"].to_numpy() == "Not Clear")
                & (enc_nc[mask] < tau) & sonnet_clear[mask] & (fsc[mask] >= 3))
        col = out.columns.get_loc("evidence_quality")
        arr = out["evidence_quality"].to_numpy().copy()
        arr[cand] = "Clear"
        out["evidence_quality"] = arr
        return out, int(cand.sum())

    dA, chA, _ = nested(df, fold, base_pred, ids, flipA, [0.45, 0.55, 0.65, 0.75])
    print(f"[A clarity Not Clear->Clear] delta={dA:+.5f} chosen={chA} -> {'ACCEPT' if dA>0.001 else 'REJECT'}")

    # B) promise Yes->No (cascade all to N/A)
    enc1 = np.load(f"runs/{BLEND[0]}.npz")  # placeholder not used
    avg = lambda k: np.mean([np.load(f"runs/{b}.npz")[k] for b in BLEND], axis=0)
    enc_p1 = avg("oof_p1")
    son1 = llm_arrays(json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read()), df["id"].tolist())[0]
    sonnet_no_p = son1 < 0.5

    def flipB(pred, mask, tau):
        out = pred.copy()
        cand = ((out["promise_status"].to_numpy() == "Yes")
                & (enc_p1[mask] < tau) & sonnet_no_p[mask] & (fsc[mask] <= 1))
        for c in ["promise_status"]:
            arr = out["promise_status"].to_numpy().copy(); arr[cand] = "No"; out["promise_status"] = arr
        for c in ["verification_timeline", "evidence_status", "evidence_quality"]:
            arr = out[c].to_numpy().copy(); arr[cand] = NA; out[c] = arr
        return out, int(cand.sum())

    dB, chB, _ = nested(df, fold, base_pred, ids, flipB, [0.5, 0.6, 0.7, 0.8])
    print(f"[B promise Yes->No]        delta={dB:+.5f} chosen={chB} -> {'ACCEPT' if dB>0.001 else 'REJECT'}")


if __name__ == "__main__":
    main()
