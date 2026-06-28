"""Evaluate the LLM few-shot layer: standalone quality + OOF-tuned prob mixing
into the 5-model encoder blend at FROZEN thresholds.
Run: python -m esg.eval_fewshot runs/llm_fewshot_oof_haiku.json"""
import itertools
import json
import sys

import numpy as np

from esg.cascade import (QUALITY_CLASSES, TIMELINE_CLASSES, assemble)
from esg.data_utils import NA, load_labeled
from esg.metric import report_all, task_f1, weighted_score

FROZEN = (0.5625, 0.2, 0.3375)
BLEND = ["cv_chinese-lert-base_seed42", "cv_chinese-roberta-wwm-ext_seed42",
         "cv_chinese-macbert-base_seed42", "cv_chinese-lert-base_seed1",
         "cv_chinese-roberta-wwm-ext_seed1"]


def main():
    path = sys.argv[1]
    rows = json.loads(open(path, encoding="utf-8").read())
    llm = {r["id"]: r for r in rows}
    df = load_labeled()
    n = len(df)
    ids = df["id"].astype(str).tolist()

    print("## standalone LLM label quality (rows where LLM gave a usable label)")
    for task in ["promise_status", "evidence_status", "evidence_quality",
                 "verification_timeline"]:
        yt, yp = [], []
        for i, rid in enumerate(ids):
            lab = llm.get(rid, {}).get(task, "")
            if lab:
                yt.append(df.iloc[i][task])
                yp.append(lab)
        f1 = task_f1(yt, yp, task, "with_na")
        cov = len(yt) / n
        print(f"  {task:24s} macro-F1={f1:.4f} coverage={cov:.2%}")

    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    p1 = np.mean([z["oof_p1"] for z in Z], axis=0)
    p2 = np.mean([z["oof_p2"] for z in Z], axis=0)
    ptl = np.mean([z["oof_ptl"] for z in Z], axis=0)
    pq = np.mean([z["oof_pq"] for z in Z], axis=0)

    l1 = np.full(n, np.nan)
    l2 = np.full(n, np.nan)
    ltl = np.full((n, len(TIMELINE_CLASSES)), np.nan)
    lq = np.full((n, len(QUALITY_CLASSES)), np.nan)
    for i, rid in enumerate(ids):
        r = llm.get(rid, {})
        if r.get("promise_status"):
            l1[i] = 1.0 if r["promise_status"] == "Yes" else 0.0
        if r.get("evidence_status") in ("Yes", "No"):
            l2[i] = 1.0 if r["evidence_status"] == "Yes" else 0.0
        if r.get("verification_timeline") in TIMELINE_CLASSES:
            ltl[i] = np.eye(len(TIMELINE_CLASSES))[
                TIMELINE_CLASSES.index(r["verification_timeline"])]
        if r.get("evidence_quality") in QUALITY_CLASSES:
            lq[i] = np.eye(len(QUALITY_CLASSES))[
                QUALITY_CLASSES.index(r["evidence_quality"])]

    def mix(enc, llm_arr, w):
        out = enc.copy()
        m = ~np.isnan(llm_arr if llm_arr.ndim == 1 else llm_arr[:, 0])
        out[m] = (1 - w) * enc[m] + w * llm_arr[m]
        return out

    base, _ = weighted_score(df, assemble(df["id"], p1, p2, ptl, pq, *FROZEN),
                             "with_na")
    print(f"\n## mixing grid (base = {base:.5f})")
    grid = [0.0, 0.15, 0.3, 0.45]
    best = (base, (0, 0, 0, 0))
    for w1, w2, wtl, wq in itertools.product(grid, repeat=4):
        pred = assemble(df["id"], mix(p1, l1, w1), mix(p2, l2, w2),
                        mix(ptl, ltl, wtl), mix(pq, lq, wq), *FROZEN)
        tot, _ = weighted_score(df, pred, "with_na")
        if tot > best[0]:
            best = (tot, (w1, w2, wtl, wq))
    print(f"best: total={best[0]:.5f} weights(promise,evidence,timeline,quality)={best[1]}")
    w1, w2, wtl, wq = best[1]
    pred = assemble(df["id"], mix(p1, l1, w1), mix(p2, l2, w2),
                    mix(ptl, ltl, wtl), mix(pq, lq, wq), *FROZEN)
    report_all(df, pred, f"blend + LLM mix {best[1]}")


if __name__ == "__main__":
    main()
