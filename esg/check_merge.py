"""Confirm the existing CV already merges official train + validation.
Run: python -m esg.check_merge"""
import numpy as np

from esg.data_utils import load_labeled

df = load_labeled()
print("load_labeled rows:", len(df), "| split counts:", dict(df["split"].value_counts()))
z = np.load("runs/cv_chinese-lert-base_seed42.npz")
print("CV fold array len:", len(z["fold"]), "| distinct folds:", sorted(set(z["fold"].tolist())))
print("each fold-model trains on", int(len(df) * 4 / 5), "rows (train+val mixed); test = 5-fold avg")
