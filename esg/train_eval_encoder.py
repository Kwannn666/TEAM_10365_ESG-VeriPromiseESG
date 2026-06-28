"""Quick check: train each task head on train_1000, evaluate cascade on val_1000.
Run: python -m esg.train_eval_encoder [model_name]"""
import sys
import time

import numpy as np

from esg.cascade import (QUALITY_CLASSES, TIMELINE_CLASSES, assemble,
                         tune_thresholds)
from esg.data_utils import RUNS_DIR, load_split
from esg.encoder_lib import free, predict_proba, train_task
from esg.metric import report_all


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "hfl/chinese-lert-base"
    short = model_name.split("/")[-1]
    t0 = time.time()
    tr, va = load_split("train"), load_split("val")

    print(f"[1/4] promise on {len(tr)} rows", flush=True)
    m, tok = train_task(model_name, tr["data"], tr["promise_status"], ["No", "Yes"], epochs=4)
    p1_val = predict_proba(m, tok, va["data"])[:, 1]
    free(m)

    tr_yes = tr[tr.promise_status == "Yes"]
    print(f"[2/4] evidence on {len(tr_yes)} rows", flush=True)
    m, tok = train_task(model_name, tr_yes["data"], tr_yes["evidence_status"], ["No", "Yes"], epochs=5)
    p2_val = predict_proba(m, tok, va["data"])[:, 1]
    free(m)

    print(f"[3/4] timeline on {len(tr_yes)} rows", flush=True)
    m, tok = train_task(model_name, tr_yes["data"], tr_yes["verification_timeline"],
                        TIMELINE_CLASSES, epochs=6)
    ptl_val = predict_proba(m, tok, va["data"])
    free(m)

    tr_ev = tr[(tr.evidence_status == "Yes") & (tr.evidence_quality != "Misleading")]
    print(f"[4/4] quality on {len(tr_ev)} rows", flush=True)
    m, tok = train_task(model_name, tr_ev["data"], tr_ev["evidence_quality"],
                        QUALITY_CLASSES, epochs=5)
    pq_val = predict_proba(m, tok, va["data"])
    free(m)

    print(f"training+inference done in {time.time() - t0:.0f}s", flush=True)

    pred = assemble(va["id"], p1_val, p2_val, ptl_val, pq_val)
    out1 = report_all(va, pred, f"02_{short} default thresholds")

    best = tune_thresholds(va, va["id"], p1_val, p2_val, ptl_val, pq_val, "no_na")
    pred_t = assemble(va["id"], p1_val, p2_val, ptl_val, pq_val, best[1], best[2], best[3])
    out2 = report_all(va, pred_t, f"02_{short} tuned t1={best[1]} t2={best[2]} t3={best[3]}")

    RUNS_DIR.mkdir(exist_ok=True)
    np.savez(RUNS_DIR / f"02_{short}_val_probs.npz", p1=p1_val, p2=p2_val,
             ptl=ptl_val, pq=pq_val, ids=va["id"].astype(int).to_numpy())
    (RUNS_DIR / f"02_{short}.txt").write_text(out1 + "\n" + out2, encoding="utf-8")


if __name__ == "__main__":
    main()
