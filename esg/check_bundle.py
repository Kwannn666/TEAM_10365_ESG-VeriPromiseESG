"""Verify mdeberta_bundle.json is correct: counts, label/fold dist, and that the bundle's
integer labels EXACTLY match the real evidence_status (mapping Yes=0/No=1/N/A=2).
Run: python -m esg.check_bundle"""
import json

import numpy as np

from esg.data_utils import RUNS_DIR, load_labeled, load_split

EV = ["Yes", "No", "N/A"]
b = json.load(open(RUNS_DIR / "mdeberta_bundle.json", encoding="utf-8"))
lab, te = b["labeled"], b["test"]
y = np.array(lab["label"]); fold = np.array(lab["fold"])
print(f"ev_classes in bundle: {b['ev_classes']}  (expect {EV})")
print(f"labeled={len(y)} test={len(te['text'])} | label dist={np.bincount(y, minlength=3).tolist()} (Yes/No/NA)")
print(f"fold dist={np.bincount(fold, minlength=5).tolist()} | groups={len(set(lab['group']))}")

# cross-check vs the real data
df = load_labeled().reset_index(drop=True)
te_df = load_split("test")
real = np.array([EV.index(x) for x in df["evidence_status"]])
print(f"\nbundle labels == real evidence_status? {bool((y == real).all())}")
print(f"bundle ids aligned with df? {bool((np.array(lab['id']) == df['id'].astype(str).to_numpy()).all())}")
print(f"bundle test ids aligned? {bool((np.array(te['id']) == te_df['id'].astype(str).to_numpy()).all())}")
print(f"bundle text == df data? {bool((np.array(lab['text']) == df['data'].astype(str).to_numpy()).all())}")

print("\nspot-check 3 rows (bundle):")
for i in [0, 700, 1500]:
    print(f"  label={EV[y[i]]:4s} fold={fold[i]} :: {lab['text'][i][:70]}")
