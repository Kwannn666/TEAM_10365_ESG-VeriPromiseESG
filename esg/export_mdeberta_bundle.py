"""Export a single self-contained JSON bundle for the Colab H200 mDeBERTa run:
labeled (id, text, evidence 3-class label, seed42 fold, ticker group) + test (id, text).
The Colab script trains mDeBERTa evidence-only cross-fit on the SAME seed42 folds the V18
ensemble used, so the returned OOF probs are fold-aligned for the local nested blend.
Run: python -m esg.export_mdeberta_bundle"""
import json

import numpy as np

from esg.build_v5 import BLEND
from esg.data_utils import RUNS_DIR, load_labeled, load_split

EV_CLASSES = ["Yes", "No", "N/A"]


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    assert len(fold) == len(df)
    cls2id = {c: i for i, c in enumerate(EV_CLASSES)}

    ev = df["evidence_status"].astype(str).tolist()
    assert set(ev) <= set(EV_CLASSES), f"unexpected evidence labels: {set(ev) - set(EV_CLASSES)}"
    group_col = "ticker" if "ticker" in df.columns else "company"

    bundle = {
        "ev_classes": EV_CLASSES,
        "labeled": {
            "id": df["id"].astype(str).tolist(),
            "text": df["data"].astype(str).tolist(),
            "label": [cls2id[x] for x in ev],
            "fold": fold.astype(int).tolist(),
            "group": df[group_col].astype(str).tolist(),
        },
        "test": {
            "id": te["id"].astype(str).tolist(),
            "text": te["data"].astype(str).tolist(),
        },
    }
    out = RUNS_DIR / "mdeberta_bundle.json"
    out.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    n = len(bundle["labeled"]["id"])
    dist = {c: ev.count(c) for c in EV_CLASSES}
    print(f"wrote {out}")
    print(f"labeled={n} test={len(bundle['test']['id'])} | evidence dist={dist}")
    print(f"folds={sorted(set(bundle['labeled']['fold']))} | groups={len(set(bundle['labeled']['group']))} (col={group_col})")


if __name__ == "__main__":
    main()
