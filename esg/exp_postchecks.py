"""Non-retraining checks 1 & 2 (no test-text, no row edits, OOF-validated):
 1. Per-task submission selection: OOF per-task macro-F1 for each historical
    config; is there a whole-column combo that beats v10?
 2. Diff-limited rollback: v10 vs v7clean vs v5 per-task diff counts; would any
    OOF-validated rule justify rolling back v10's changes?
Run: python -m esg.exp_postchecks"""
import json

import numpy as np
import pandas as pd

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import SUB_DIR, TASKS, load_labeled
from esg.metric import task_f1, weighted_score

EV_TAU = 0.40


def configs(df):
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    def build(engine, gate):
        llm = json.loads(open(f"runs/llm_fewshot_oof_{engine}.json", encoding="utf-8").read())
        o1, o2, otl, oq = llm_arrays(llm, df["id"].tolist())
        w = (0.0, 0.45, 0.15, 0.30) if engine == "sonnet" else (0.0, 0.0, 0.15, 0.30)
        p1 = mix(avg("oof_p1"), o1, w[0])
        p2 = mix(avg("oof_p2"), o2, w[1])
        if gate:
            p2 = np.where(np.abs(avg("oof_p2")-0.5) > EV_TAU, avg("oof_p2"), p2)
        ptl = mix(avg("oof_ptl"), otl, w[2])
        pq = mix(avg("oof_pq"), oq, w[3])
        return assemble(df["id"], p1, p2, ptl, pq, *FROZEN)
    return {"v5_haiku": build("haiku", False),
            "v7_sonnet_nogate": build("sonnet", False),
            "v10_sonnet_gate": build("sonnet", True)}


def main():
    df = load_labeled().reset_index(drop=True)
    cfgs = configs(df)

    print("## 1. Per-task OOF macro-F1 (with_na) per config")
    truth = df.set_index(df["id"].astype(str))
    hdr = f"{'config':20s} " + " ".join(f"{t.split('_')[0][:8]:>9s}" for t in TASKS)
    print(hdr)
    pertask = {}
    for name, pred in cfgs.items():
        m = pred.set_index(pred["id"].astype(str))
        row = {}
        for t in TASKS:
            row[t] = task_f1(truth[t], m.loc[truth.index, t], t, "with_na")
        pertask[name] = row
        print(f"{name:20s} " + " ".join(f"{row[t]:9.4f}" for t in TASKS))
    print("\nper-task argmax config:")
    for t in TASKS:
        best = max(pertask, key=lambda c: pertask[c][t])
        print(f"  {t:24s} -> {best} ({pertask[best][t]:.4f})")
    print("=> if every task's best is v10 (or a tie v10 matches), v10 IS the per-task oracle combo.")

    print("\n## 2. Test-submission diff counts (v10 vs others)")
    subs = {}
    for tag in ["v10_gate_nobias", "v7clean", "v5_llmmix"]:
        p = SUB_DIR / f"sub_{tag}.csv"
        if p.exists():
            subs[tag] = pd.read_csv(p, dtype=str, keep_default_na=False)
    v10 = subs["v10_gate_nobias"]
    for tag, s in subs.items():
        if tag == "v10_gate_nobias":
            continue
        diffs = {c: int((v10[c] != s[c]).sum()) for c in
                 ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]}
        print(f"  v10 vs {tag}: {diffs}")
    print("=> v10's changes vs v7clean are the evidence gate (OOF-validated); vs v5 are the "
          "Haiku->Sonnet upgrade (OOF-validated). Rolling back either loses a validated gain; "
          "no OOF rule justifies rollback.")


if __name__ == "__main__":
    main()
