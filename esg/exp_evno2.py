"""Evidence-No via the LLM's No vote (different mechanism from the feature-flip
that was rejected). Flip v10 evidence Yes->No (clarity->N/A) where the encoder is
low-confidence AND Sonnet few-shot also predicts No (optionally also feature-poor).
nested-CV; accept if overall>+0.001 & every fold>=0. Run: python -m esg.exp_evno2"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import NA, load_labeled
from esg.metric import task_f1, weighted_score
from esg.exp_evno import feat_score

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40
TAU_GRID = [0.45, 0.55, 0.65, 0.75]


def main():
    df = load_labeled().reset_index(drop=True)
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    fold = Z[0]["fold"]
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    enc2 = avg("oof_p2")
    p1 = mix(avg("oof_p1"), o1, W[0])
    p2 = np.where(np.abs(enc2 - 0.5) > EV_TAU, enc2, mix(enc2, o2, W[1]))
    ptl = mix(avg("oof_ptl"), otl, W[2])
    pq = mix(avg("oof_pq"), oq, W[3])
    ids = df["id"]
    sonnet_no = (o2 < 0.5)  # Sonnet predicted evidence=No
    fsc = feat_score(df["data"])

    # diagnostic: does Sonnet catch the No's the encoder misses?
    yes_rows = df["evidence_status"].isin(["Yes", "No"]).to_numpy()
    true_no = (df["evidence_status"] == "No").to_numpy()
    enc_pred_yes = (enc2 >= 0.5)
    missed_no = true_no & enc_pred_yes  # encoder wrongly says Yes on a true No
    print(f"encoder misses {missed_no.sum()} true-No rows (calls them Yes); "
          f"of those, Sonnet says No on {int((missed_no & sonnet_no).sum())} "
          f"({(missed_no & sonnet_no).sum()/max(missed_no.sum(),1)*100:.0f}%)")

    base_pred = assemble(ids, p1, p2, ptl, pq, *FROZEN)
    base = weighted_score(df, base_pred, "with_na")[0]
    print(f"v10 OOF base = {base:.5f}")

    def flip(pred, mask):
        out = pred.copy()
        ev = out["evidence_status"].to_numpy()
        cand = (ev == "Yes") & mask
        out.loc[cand, "evidence_status"] = "No"
        out.loc[cand, "evidence_quality"] = NA
        return out, int(cand.sum())

    for variant, mkfn in [
        ("Sonnet-No + low-conf", lambda tau: sonnet_no & (enc2 < tau)),
        ("Sonnet-No + low-conf + feat-poor", lambda tau: sonnet_no & (enc2 < tau) & (fsc <= 1)),
    ]:
        pred_full = base_pred.copy()
        chosen = {}
        for f in sorted(set(fold)):
            tr = fold != f
            bp = assemble(ids[tr], p1[tr], p2[tr], ptl[tr], pq[tr], *FROZEN)
            best = (weighted_score(df[tr], bp, "with_na")[0], None)
            for tau in TAU_GRID:
                m = mkfn(tau)
                c, _ = flip(bp, m[tr])
                s = weighted_score(df[tr], c, "with_na")[0]
                if s > best[0]:
                    best = (s, tau)
            chosen[f] = best[1]
            te = fold == f
            bpt = assemble(ids[te], p1[te], p2[te], ptl[te], pq[te], *FROZEN)
            held = flip(bpt, mkfn(chosen[f])[te])[0] if chosen[f] else bpt
            pred_full.loc[pred_full.index[te], held.columns] = held.values
        fds = []
        for f in sorted(set(fold)):
            te = fold == f
            b = weighted_score(df[te], assemble(ids[te], p1[te], p2[te], ptl[te], pq[te], *FROZEN), "with_na")[0]
            a = weighted_score(df[te], pred_full[pred_full["id"].isin(df[te]["id"])], "with_na")[0]
            fds.append(a - b)
        ev_f1 = task_f1(df["evidence_status"], pred_full["evidence_status"], "evidence_status", "with_na")
        q_f1 = task_f1(df["evidence_quality"], pred_full["evidence_quality"], "evidence_quality", "with_na")
        delta = weighted_score(df, pred_full, "with_na")[0] - base
        ok = delta > 0.001 and min(fds) >= 0
        print(f"\n[{variant}] taus={list(chosen.values())}")
        print(f"  nested-CV delta={delta:+.5f}  per-fold={[round(d,4) for d in fds]}")
        print(f"  evidence F1={ev_f1:.4f} (base 0.6935)  quality F1={q_f1:.4f} (base 0.4729)")
        print(f"  -> {'ACCEPT' if ok else 'REJECT'}")


if __name__ == "__main__":
    main()
