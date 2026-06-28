"""Retrain the quality (T3) head as 3-class with synthetic Misleading data;
store new probs under oof_pq3/te_pq3 in a patched npz copy.
Run: python -m esg.run_t3_aug <model_name> <seed> <volume>"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from esg.data_utils import DATA_DIR, RUNS_DIR, load_labeled, load_split
from esg.encoder_lib import free, predict_proba, train_task
from esg.run_cv import strat_key

Q3 = ["Clear", "Not Clear", "Misleading"]


def main():
    model_name, seed, volume = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    short = model_name.split("/")[-1]
    src = RUNS_DIR / f"cv_{short}_seed{seed}.npz"
    dst = RUNS_DIR / f"cv_{short}_seed{seed}_t3aug{volume}.npz"

    syn = json.loads((DATA_DIR / "synthetic_misleading.json").read_text(encoding="utf-8"))
    rng = np.random.RandomState(321)
    order = rng.permutation(len(syn))
    syn_texts = [syn[i]["data"] for i in order[:volume]]
    print(f"using {len(syn_texts)} synthetic Misleading rows", flush=True)

    df = load_labeled()
    te = load_split("test")
    z = dict(np.load(src))
    oof_pq3 = np.zeros((len(df), 3))
    te_pq3 = np.zeros((len(te), 3))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    t0 = time.time()
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, strat_key(df))):
        tr = df.iloc[tr_idx]
        tr_ev = tr[tr.evidence_status == "Yes"]  # real Misleading rows included
        texts = pd.concat([tr_ev["data"],
                           pd.Series(syn_texts, dtype=str)], ignore_index=True)
        labels = pd.concat([tr_ev["evidence_quality"],
                            pd.Series(["Misleading"] * len(syn_texts), dtype=str)],
                           ignore_index=True)
        m, tok = train_task(model_name, texts, labels, Q3,
                            epochs=5, seed=seed + fold, verbose=False)
        oof_pq3[va_idx] = predict_proba(m, tok, df.iloc[va_idx]["data"])
        te_pq3 += predict_proba(m, tok, te["data"]) / 5
        free(m)
        print(f"fold {fold} done ({time.time() - t0:.0f}s)", flush=True)

    z["oof_pq3"] = oof_pq3
    z["te_pq3"] = te_pq3
    np.savez(dst, **z)
    print(f"wrote {dst}", flush=True)


if __name__ == "__main__":
    main()
