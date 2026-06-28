"""Build v5: 5-model encoder blend + LLM few-shot mixing at OOF-chosen weights,
frozen thresholds. Run: python -m esg.build_v5 [w1 w2 wtl wq]"""
import json
import sys

import numpy as np

from esg.cascade import QUALITY_CLASSES, TIMELINE_CLASSES, assemble
from esg.data_utils import SUB_DIR, load_labeled, load_split, write_submission
from esg.metric import report_all
from esg.make_submission import norm_text

FROZEN = (0.5625, 0.2, 0.3375)
BLEND = ["cv_chinese-lert-base_seed42", "cv_chinese-roberta-wwm-ext_seed42",
         "cv_chinese-macbert-base_seed42", "cv_chinese-lert-base_seed1",
         "cv_chinese-roberta-wwm-ext_seed1"]


def llm_arrays(rows, ids):
    llm = {r["id"]: r for r in rows}
    n = len(ids)
    l1 = np.full(n, np.nan)
    l2 = np.full(n, np.nan)
    ltl = np.full((n, len(TIMELINE_CLASSES)), np.nan)
    lq = np.full((n, len(QUALITY_CLASSES)), np.nan)
    for i, rid in enumerate(ids):
        r = llm.get(str(rid), {})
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
    return l1, l2, ltl, lq


def mix(enc, llm_arr, w):
    out = enc.copy()
    m = ~np.isnan(llm_arr if llm_arr.ndim == 1 else llm_arr[:, 0])
    out[m] = (1 - w) * enc[m] + w * llm_arr[m]
    return out


def main():
    w1, w2, wtl, wq = (float(x) for x in sys.argv[1:5]) if len(sys.argv) > 4 \
        else (0.0, 0.0, 0.15, 0.3)
    df = load_labeled()
    te = load_split("test")
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]

    def avg(key):
        return np.mean([z[key] for z in Z], axis=0)

    oof_llm = json.loads(open("runs/llm_fewshot_oof_haiku.json", encoding="utf-8").read())
    te_llm = json.loads(open("runs/llm_fewshot_test_haiku.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof_llm, df["id"].tolist())
    t1, t2, ttl, tq = llm_arrays(te_llm, te["id"].tolist())

    pred_oof = assemble(df["id"], mix(avg("oof_p1"), o1, w1),
                        mix(avg("oof_p2"), o2, w2),
                        mix(avg("oof_ptl"), otl, wtl),
                        mix(avg("oof_pq"), oq, wq), *FROZEN)
    report_all(df, pred_oof, f"v5 OOF (weights {w1},{w2},{wtl},{wq})")

    sub = assemble(te["id"], mix(avg("te_p1"), t1, w1),
                   mix(avg("te_p2"), t2, w2),
                   mix(avg("te_ptl"), ttl, wtl),
                   mix(avg("te_pq"), tq, wq), *FROZEN)

    lab_map = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    patched = 0
    for pos, d in enumerate(te["data"]):
        j = lab_map.get(norm_text(d))
        if j is not None:
            for col in ["promise_status", "verification_timeline",
                        "evidence_status", "evidence_quality"]:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
            patched += 1
    print(f"patched {patched} duplicate test row(s)", flush=True)

    SUB_DIR.mkdir(exist_ok=True)
    write_submission(sub, SUB_DIR / "sub_v5_llmmix.csv")


if __name__ == "__main__":
    main()
