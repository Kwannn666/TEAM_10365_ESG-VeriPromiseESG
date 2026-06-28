"""Adjudicate GPT-5.5's top claim: class-bias optimizer (pred=argmax(p+bias),
optimize bias on OOF for weighted macro-F1). The honest test is NESTED CV:
fit bias on training folds, evaluate on the held-out fold, accumulate, score once.
If in-sample gains but held-out doesn't transfer, it's the same overfit disease
that killed threshold/weight tuning. Run: python -m esg.test_classbias"""
import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import TIMELINE_CLASSES, assemble
from esg.data_utils import load_labeled
from esg.metric import weighted_score
import json

W = (0.0, 0.45, 0.15, 0.30)  # v7 weights
RNG = np.random.RandomState(0)


def v7_probs(df):
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    p1 = mix(avg("oof_p1"), o1, W[0]); p2 = mix(avg("oof_p2"), o2, W[1])
    ptl = mix(avg("oof_ptl"), otl, W[2]); pq = mix(avg("oof_pq"), oq, W[3])
    fold = Z[0]["fold"]
    return p1, p2, ptl, pq, fold


def assemble_biased(ids, p1, p2, ptl, pq, t1, t2, t3, tl_bias):
    return assemble(ids, p1, p2, ptl + tl_bias[None, :], pq, t1, t2, t3)


FREEZE_THR = False


def search_bias(df_tr, ids_tr, p1, p2, ptl, pq, n_iter=600):
    """random search; if FREEZE_THR, only the timeline 4-bias moves (thresholds stay frozen)."""
    best = (weighted_score(df_tr, assemble_biased(ids_tr, p1, p2, ptl, pq, *FROZEN, np.zeros(4)), "with_na")[0],
            *FROZEN, np.zeros(4))
    for _ in range(n_iter):
        if FREEZE_THR:
            t1, t2, t3 = FROZEN
        else:
            t1 = float(np.clip(FROZEN[0] + RNG.uniform(-0.25, 0.25), 0.05, 0.95))
            t2 = float(np.clip(FROZEN[1] + RNG.uniform(-0.15, 0.25), 0.05, 0.95))
            t3 = float(np.clip(FROZEN[2] + RNG.uniform(-0.2, 0.2), 0.05, 0.95))
        tlb = RNG.uniform(-0.3, 0.3, 4)
        pred = assemble_biased(ids_tr, p1, p2, ptl, pq, t1, t2, t3, tlb)
        s = weighted_score(df_tr, pred, "with_na")[0]
        if s > best[0]:
            best = (s, t1, t2, t3, tlb)
    return best


def main():
    df = load_labeled().reset_index(drop=True)
    p1, p2, ptl, pq, fold = v7_probs(df)
    ids = df["id"]

    base = weighted_score(df, assemble_biased(ids, p1, p2, ptl, pq, *FROZEN, np.zeros(4)), "with_na")[0]
    print(f"v7 frozen baseline OOF(with_na) = {base:.5f}\n")

    # (A) IN-SAMPLE optimism: fit bias on ALL OOF, score ALL OOF
    b = search_bias(df, ids, p1, p2, ptl, pq, n_iter=1500)
    insample = weighted_score(df, assemble_biased(ids, p1, p2, ptl, pq, b[1], b[2], b[3], b[4]), "with_na")[0]
    print(f"(A) fit-on-all-OOF, score-on-all-OOF : {insample:.5f}  ({insample - base:+.5f})  <- optimistic/overfit")

    # (B) HONEST nested CV across multiple seeds for stability
    global RNG, FREEZE_THR
    FREEZE_THR = True
    print("\n[timeline-bias ONLY, thresholds frozen — the clean/safe lever]")
    deltas = []
    for seed in [0, 1, 2, 7, 13]:
        RNG = np.random.RandomState(seed)
        pred_full = assemble_biased(ids, p1, p2, ptl, pq, *FROZEN, np.zeros(4)).copy()
        for f in sorted(set(fold)):
            tr = fold != f; te = fold == f
            bb = search_bias(df[tr], ids[tr], p1[tr], p2[tr], ptl[tr], pq[tr], n_iter=600)
            held = assemble_biased(ids[te], p1[te], p2[te], ptl[te], pq[te], bb[1], bb[2], bb[3], bb[4])
            pred_full.loc[pred_full.index[te], held.columns] = held.values
        nested = weighted_score(df, pred_full, "with_na")[0]
        deltas.append(nested - base)
        print(f"(B) nested-CV seed={seed:2d} : {nested:.5f}  ({nested - base:+.5f})")
    d = np.array(deltas)
    print(f"\nnested-CV held-out delta: mean {d.mean():+.5f}  std {d.std():.5f}  min {d.min():+.5f}  max {d.max():+.5f}")
    print(f"in-sample optimistic was {insample - base:+.5f}")
    print("if mean>0 and min>0, class-bias is a REAL small lever (unlike weight-tuning which was negative).")


if __name__ == "__main__":
    main()
