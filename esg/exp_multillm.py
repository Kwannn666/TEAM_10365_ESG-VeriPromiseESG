"""Last genuinely-untested FREE lever: multi-LLM-family ensemble. We have both
Haiku and Sonnet few-shot label files (already paid). v10 uses Sonnet only.
Test: LLM signal = avg(Haiku, Sonnet) one-hot, vs Sonnet-only, in the v10
pipeline (evidence/timeline/clarity). nested-CV. Run: python -m esg.exp_multillm"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import load_labeled
from esg.metric import task_f1, weighted_score

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40


def main():
    df = load_labeled().reset_index(drop=True)
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    fold = Z[0]["fold"]
    son = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    hai = json.loads(open("runs/llm_fewshot_oof_haiku.json", encoding="utf-8").read())
    s1, s2, stl, sq = llm_arrays(son, df["id"].tolist())
    h1, h2, htl, hq = llm_arrays(hai, df["id"].tolist())
    enc2 = avg("oof_p2"); ids = df["id"]

    # standalone clarity F1 of each LLM family (on evidence=Yes rows)
    yes = (df["evidence_status"] == "Yes").to_numpy()
    for nm, q in [("Sonnet", sq), ("Haiku", hq), ("avg", (sq+hq)/2)]:
        yp = np.array(["Clear", "Not Clear"])[q[yes].argmax(1)]
        print(f"  {nm:7s} clarity(2cls) F1 = {task_f1(df['evidence_quality'][yes].replace('Misleading','Not Clear'), yp, 'evidence_quality', 'no_na'):.4f}")

    def build(o2, otl, oq):
        p1 = mix(avg("oof_p1"), s1, W[0])  # promise pure encoder anyway
        p2 = np.where(np.abs(enc2-0.5) > EV_TAU, enc2, mix(enc2, o2, W[1]))
        ptl = mix(avg("oof_ptl"), otl, W[2])
        pq = mix(avg("oof_pq"), oq, W[3])
        return assemble(ids, p1, p2, ptl, pq, *FROZEN)

    base = weighted_score(df, build(s2, stl, sq), "with_na")[0]
    print(f"\nv10 (Sonnet-only) base = {base:.5f}")

    # variants: ensemble all three mixed tasks, or clarity-only
    variants = {
        "ens all (ev+tl+cl)": ((s2+h2)/2, (stl+htl)/2, (sq+hq)/2),
        "ens clarity only": (s2, stl, (sq+hq)/2),
    }
    for nm, (o2, otl, oq) in variants.items():
        full = build(s2, stl, sq)
        chosen_better = build(o2, otl, oq)
        # nested-CV: the ensemble is parameter-free (fixed avg), so just compare per-fold
        deltas = []
        for f in sorted(set(fold)):
            te = fold == f
            b = weighted_score(df[te], full[full["id"].isin(df[te]["id"])], "with_na")[0]
            a = weighted_score(df[te], chosen_better[chosen_better["id"].isin(df[te]["id"])], "with_na")[0]
            deltas.append(a - b)
        d = np.array(deltas)
        overall = weighted_score(df, chosen_better, "with_na")[0] - base
        ok = overall > 0.001 and d.min() >= 0
        print(f"[{nm}] overall={overall:+.5f} per-fold={[round(x,4) for x in d]} -> {'ACCEPT' if ok else 'REJECT'}")


if __name__ == "__main__":
    main()
