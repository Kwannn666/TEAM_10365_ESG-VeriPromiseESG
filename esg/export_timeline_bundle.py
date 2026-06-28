"""Export the Timeline-ordinal bundle for the Colab H100 run (Tier-2 lever).
verification_timeline has a NATURAL ORDER: already(0) < within_2_years(1) <
between_2_and_5_years(2) < more_than_5_years(3); N/A (promise!=Yes) is handled by the promise
gate downstream, NOT by this model. We train ONLY on active rows (label 0-3); inactive rows get
label -1 (excluded from training) but the model still predicts 4-class probs for ALL rows so the
blend has a value everywhere. Also exports a small set of structured TIME FEATURES per row.
Run: python -m esg.export_timeline_bundle"""
import json
import re

import numpy as np

from esg.build_v5 import BLEND
from esg.cascade import TIMELINE_CLASSES
from esg.data_utils import RUNS_DIR, load_labeled, load_split

TL = TIMELINE_CLASSES  # ["already","within_2_years","between_2_and_5_years","more_than_5_years"]
NEAR = ["兩年", "二年", "近期", "短期", "明年", "今年", "本年", "近兩年"]
ALREADY = ["已", "持續", "目前", "現行", "現有", "長年", "歷年", "迄今", "向來", "一直"]
LONG = ["2030", "2040", "2050", "淨零", "長期", "逐步", "中長期", "願景", "終極"]
DEADLINE = ["截至", "年底", "前完成", "預計", "目標年", "之前", "以前", "達成年"]


def time_feats(text):
    s = str(text)
    yrs = [int(y) for y in re.findall(r"20[2-5]\d", s)]
    mx = max(yrs) if yrs else 2024
    return [
        min(len(yrs), 3) / 3.0,                      # how many years mentioned
        float(any(y >= 2030 for y in yrs)),          # long-horizon year present
        float(any(k in s for k in NEAR)),            # near-term wording
        float(any(k in s for k in ALREADY)),         # already/ongoing wording
        float(any(k in s for k in LONG)),            # very-long wording
        float(any(k in s for k in DEADLINE)),        # explicit deadline wording
        float(np.clip((mx - 2024) / 10.0, -0.5, 1.0)),  # horizon proxy (years ahead)
        float(len(set(yrs)) >= 2),                   # spans multiple years
    ]


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    tl2id = {c: i for i, c in enumerate(TL)}
    labels = [tl2id.get(x, -1) for x in df["verification_timeline"]]  # -1 = N/A (inactive)
    group_col = "ticker" if "ticker" in df.columns else "company"

    bundle = {
        "tl_classes": TL,
        "labeled": {
            "id": df["id"].astype(str).tolist(),
            "text": df["data"].astype(str).tolist(),
            "label": labels,                                  # 0-3 active, -1 inactive (N/A)
            "fold": fold.astype(int).tolist(),
            "group": df[group_col].astype(str).tolist(),
            "tfeat": [time_feats(t) for t in df["data"]],
        },
        "test": {
            "id": te["id"].astype(str).tolist(),
            "text": te["data"].astype(str).tolist(),
            "tfeat": [time_feats(t) for t in te["data"]],
        },
    }
    out = RUNS_DIR / "timeline_bundle.json"
    out.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    act = [l for l in labels if l >= 0]
    print(f"wrote {out}")
    print(f"labeled={len(labels)} (active={len(act)}, N/A={labels.count(-1)}) | "
          f"active dist={np.bincount(act, minlength=4).tolist()} {TL}")
    print(f"n_time_feats={len(bundle['labeled']['tfeat'][0])} | folds={sorted(set(bundle['labeled']['fold']))}")


if __name__ == "__main__":
    main()
