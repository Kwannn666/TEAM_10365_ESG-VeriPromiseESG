"""Verify the fp32 fix for the DeBERTa-v3 majority-class collapse: train A0 on a real fold
split in fp32, report best-epoch val macro-F1 AND the predicted-class distribution (collapse
== predicts only class 0). If F1 rises well above 0.27 and it predicts multiple classes, fp32 is the fix.
Run: python -m esg.diag_mdeberta_fp32"""
import json
import sys

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, "/workspace/colab")
import mdeberta_evidence_colab as M  # noqa: E402

M.EPOCHS = 4
assert M.USE_AMP is False, "USE_AMP must be False for the fp32 test"
b = json.load(open("/workspace/runs/mdeberta_bundle.json", encoding="utf-8"))
lab = b["labeled"]
text = np.array(lab["text"], dtype=object); y = np.array(lab["label"]); fold = np.array(lab["fold"])
tr = (fold != 0); va = np.where(fold == 0)[0]
tr_idx = np.where(tr)[0][:900]                      # subsample train for a quick local check
print(f"fp32 test: train={len(tr_idx)} val={len(va)} | train label dist={np.bincount(y[tr_idx])}", flush=True)

ep = M.train_fold(text[tr_idx].tolist(), y[tr_idx], text[va].tolist(), b["test"]["text"][:5],
                  dict(supcon=False, freelb=False), 42)
best = -1; bestpred = None
for va_p, _ in ep:
    mf = f1_score(y[va], va_p.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)
    if mf > best:
        best, bestpred = mf, va_p.argmax(1)
print(f"\nfp32 A0 best val macro-F1 = {best:.4f}  (collapse baseline ~0.27)")
print(f"predicted class dist = {np.bincount(bestpred, minlength=3)} (EV={M.EV_CLASSES})  gold dist = {np.bincount(y[va])}")
print("VERDICT:", "fp32 LEARNS -> fix confirmed" if best > 0.40 and (np.bincount(bestpred, minlength=3) > 0).sum() >= 2
      else "STILL COLLAPSED -> not just bf16; investigate LR/arch")
