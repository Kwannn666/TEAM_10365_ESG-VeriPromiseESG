"""Mine the cached GPT-5.5 Misleading verdicts (zero new API): full Misleading-label
landscape at every threshold + exactly what GPT said about the 2 gold Misleading rows.
Run: python -m esg.diag_misleading"""
import json
from pathlib import Path

import numpy as np

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.data_utils import RUNS_DIR, load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1

df = load_labeled().reset_index(drop=True)
mask = df["evidence_status"].to_numpy() == "Yes"
sub = df[mask].reset_index(drop=True)
cache = json.loads(Path(RUNS_DIR / "misleading_oof_gpt.json").read_text(encoding="utf-8"))

labels = [cache.get(str(i), {}).get("label", "") for i in sub["id"]]
confs = [float(cache.get(str(i), {}).get("confidence", 0) or 0) for i in sub["id"]]
gold = sub["evidence_quality"].to_numpy()
labels = np.array(labels, dtype=object); confs = np.array(confs);

mis = labels == "Misleading"
print(f"rows judged = {len(sub)} | GPT said Misleading (any conf) = {int(mis.sum())}")
if mis.sum():
    print(f"  their confidences: {sorted(confs[mis].tolist(), reverse=True)}")
    print(f"  of those, gold-Misleading (TP) = {int(((gold=='Misleading') & mis).sum())}")

print("\nGPT verdict on the 2 GOLD Misleading rows:")
for i in np.where(gold == "Misleading")[0]:
    print(f"  label={labels[i]!r} conf={confs[i]:.0f} :: {sub.iloc[i]['data'][:110]}")
    print(f"     reason: {cache.get(str(sub.iloc[i]['id']),{}).get('reason','')[:160]}")

# threshold sweep using the cache + net quality F1
P = parts(df, "oof"); fsc = feat_score(df["data"])
v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
qbase = v12["evidence_quality"].to_numpy()
base = task_f1(df["evidence_quality"], qbase, "evidence_quality", "with_na")
print(f"\nthreshold sweep (base quality F1 = {base:.4f}):")
print(f"  {'conf>=':>7s} {'flagged':>7s} {'TP':>3s} {'FP':>3s} {'prec':>5s} {'qF1':>7s} {'dQ':>8s} {'weighted':>9s}")
for th in [1, 20, 30, 40, 50, 60, 70, 80]:
    flag = mis & (confs >= th)
    tp = int(((gold == "Misleading") & flag).sum()); fp = int(flag.sum()) - tp
    q = qbase.copy(); qsub = q[mask].copy(); qsub[flag] = "Misleading"; q[mask] = qsub
    new = task_f1(df["evidence_quality"], q, "evidence_quality", "with_na")
    prec = tp / max(int(flag.sum()), 1)
    print(f"  {th:>7d} {int(flag.sum()):>7d} {tp:>3d} {fp:>3d} {prec:>5.2f} {new:>7.4f} {new-base:>+8.4f} {(new-base)*0.35:>+9.5f}")
