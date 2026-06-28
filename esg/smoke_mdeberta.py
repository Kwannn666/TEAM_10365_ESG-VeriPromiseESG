"""Tiny local smoke of the Colab mDeBERTa training logic: load model, run train_fold on
~130 rows for 1 epoch with the heaviest A2 config (SupCon + FreeLB). Catches runtime crashes
(model load, sentencepiece, pooling, MSD, SupCon, FreeLB inputs_embeds, optimizer) before H200.
Run: python -m esg.smoke_mdeberta"""
import json
import sys

import numpy as np

sys.path.insert(0, "/workspace/colab")
import mdeberta_evidence_colab as M  # noqa: E402

M.EPOCHS = 2
M.USE_AMP = True   # bf16 for a FAST smoke (collapse-prone but we only check no-crash + valid shapes)
b = json.load(open("/workspace/runs/mdeberta_bundle.json", encoding="utf-8"))
lab = b["labeled"]
tr_t, tr_y = lab["text"][:130], lab["label"][:130]
va_t = lab["text"][130:150]
te_t = b["test"]["text"][:10]
print("label dist in smoke train:", {c: tr_y.count(c) for c in set(tr_y)}, flush=True)

for name, cfg in [("A2", dict(class_balanced=True, supcon=True, freelb=True)),
                  ("B0", dict(class_balanced=False, supcon=False, freelb=False))]:
    ep = M.train_fold(tr_t, tr_y, va_t, te_t, cfg, 42)
    va, te = ep[0]
    print(f"[{name}] epochs={len(ep)} va={va.shape} te={te.shape} "
          f"va_sum~1={np.allclose(va.sum(1), 1, atol=1e-3)} finite={np.isfinite(va).all()}")
print("SMOKE OK")
