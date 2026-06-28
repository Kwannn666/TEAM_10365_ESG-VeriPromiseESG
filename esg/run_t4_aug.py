"""Retrain ONLY the timeline (T4) head per fold with synthetic w2y added to
the training folds; patch a copy of the model's CV npz.
Run: python -m esg.run_t4_aug <model_name> <seed> <volume>"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from esg.cascade import TIMELINE_CLASSES
from esg.data_utils import DATA_DIR, RUNS_DIR, load_labeled, load_split
from esg.encoder_lib import free, predict_proba, train_task
from esg.run_cv import strat_key


def main():
    model_name, seed, volume = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    short = model_name.split("/")[-1]
    src = RUNS_DIR / f"cv_{short}_seed{seed}.npz"
    dst = RUNS_DIR / f"cv_{short}_seed{seed}_t4aug{volume}.npz"

    syn = json.loads((DATA_DIR / "synthetic_w2y.json").read_text(encoding="utf-8"))
    rng = np.random.RandomState(123)
    order = rng.permutation(len(syn))
    syn_texts = [syn[i]["data"] for i in order[:volume]]
    syn_labels = ["within_2_years"] * len(syn_texts)
    print(f"using {len(syn_texts)} synthetic w2y rows", flush=True)

    df = load_labeled()
    te = load_split("test")
    z = dict(np.load(src))
    oof_ptl = np.zeros((len(df), len(TIMELINE_CLASSES)))
    te_ptl = np.zeros((len(te), len(TIMELINE_CLASSES)))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    t0 = time.time()
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, strat_key(df))):
        tr = df.iloc[tr_idx]
        tr_yes = tr[tr.promise_status == "Yes"]
        texts = pd.concat([tr_yes["data"],
                           pd.Series(syn_texts, dtype=str)], ignore_index=True)
        labels = pd.concat([tr_yes["verification_timeline"],
                            pd.Series(syn_labels, dtype=str)], ignore_index=True)
        m, tok = train_task(model_name, texts, labels, TIMELINE_CLASSES,
                            epochs=6, seed=seed + fold, verbose=False)
        oof_ptl[va_idx] = predict_proba(m, tok, df.iloc[va_idx]["data"])
        te_ptl += predict_proba(m, tok, te["data"]) / 5
        free(m)
        print(f"fold {fold} done ({time.time() - t0:.0f}s)", flush=True)

    z["oof_ptl"] = oof_ptl
    z["te_ptl"] = te_ptl
    np.savez(dst, **z)
    print(f"wrote {dst}", flush=True)


if __name__ == "__main__":
    main()
