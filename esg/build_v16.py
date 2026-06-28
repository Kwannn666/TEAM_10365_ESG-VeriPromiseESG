"""V16 PROBE = V12 + TEMPLATE-NORMALIZED KNN label-transfer (cascade family only).
Distinct from V14: V14 used RAW text and found no near-duplicates (top-3 cosine
p99=0.32). Here we normalize specifics to placeholders (<YEAR>/<PCT>/<NUM>/<UNIT>/<ORG>)
BEFORE the TF-IDF char-ngram KNN, to expose shared ESG TEMPLATE sentences that raw
text masks (same template, different numbers/years/company).

FOLD-SAFE (reuses V14 machinery): each labeled row retrieves only OTHER-fold rows.
Flips allowed: promise Yes->No cascade, evidence Yes->No+quality=N/A, timeline
correction to a unanimous active-class neighbor. Does NOT touch Misleading/clarity.
nested-CV over the V14 config grid (includes V12 base). Build iff incremental>+0.0005
AND test flips not excessive. Run: python -m esg.build_v16"""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v14 import (BASE_KEY, K_GRID, K_MAX, TASKS, TEST_FLIP_CAP, THR_GRID,
                           TYPE_SETS, flips, nested, topk_fold_safe)
from esg.data_utils import NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

UNIT = r'(?:公噸|噸|公斤|公頓|度|元|MWh|kWh|GWh|MW|瓩|立方公尺|株|棵|件|項|座|筆|個|名|人次|人|家)'


def normalize(t):
    t = str(t)
    t = re.sub(r'\d+(?:\.\d+)?\s*[%％]', ' <PCT> ', t)
    t = re.sub(r'民國\s*\d{2,3}\s*年', ' <YEAR> ', t)
    t = re.sub(r'(?:19|20)\d{2}\s*年?', ' <YEAR> ', t)
    t = re.sub(r'\d+(?:\.\d+)?\s*(?:萬|億|兆|千|百)?\s*' + UNIT, ' <UNIT> ', t)
    t = re.sub(r'\d+(?:\.\d+)?\s*(?:萬|億|兆)元?', ' <UNIT> ', t)
    t = re.sub(r'\d+(?:\.\d+)?', ' <NUM> ', t)
    t = re.sub(r'本公司|本集團|本行|本企業|本社|集團|公司', ' <ORG> ', t)
    return re.sub(r'\s+', ' ', t).strip()


def pct(a):
    return {p: round(float(np.percentile(a, p)), 3) for p in [50, 75, 90, 95, 99]}


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    N = len(df)
    P = parts(df, "oof"); TP = parts(te, "te")
    fsc = feat_score(df["data"]); tfsc = feat_score(te["data"])
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    v12_te = build_pred(te["id"], TP, tfsc, BASE_EV, BASE_PR)
    base = weighted_score(df, v12, "with_na")[0]
    print(f"V12 OOF base = {base:.5f}")

    norm_lab = [normalize(t) for t in df["data"]]
    norm_te = [normalize(t) for t in te["data"]]
    print("example:", df["data"].iloc[0][:40], "->", norm_lab[0][:50])

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    Xall = vec.fit_transform(norm_lab + norm_te)
    Xlab, Xte = Xall[:N], Xall[N:]
    idx_oof, sim_oof = topk_fold_safe(Xlab, Xlab, fold, fold, K_MAX)
    idx_te, sim_te = topk_fold_safe(Xte, Xlab, None, fold, K_MAX)
    print(f"NORMALIZED top-1 sim {pct(sim_oof[:,0])}  (V14 raw was p99=0.705)")
    print(f"NORMALIZED top-3 sim {pct(sim_oof[:,2])}  (V14 raw was p99=0.324)")
    print(f"normalized near-dup rows (top-3 sim>=0.6) = {int((sim_oof[:,2]>=0.6).sum())}/{N}")

    L = {"prom": df["promise_status"].to_numpy(), "ev": df["evidence_status"].to_numpy(),
         "tl": df["verification_timeline"].to_numpy()}
    conf_oof = (P[4], P[6], P[2].max(1))
    conf_te = (TP[4], TP[6], TP[2].max(1))

    preds = {BASE_KEY: v12}
    for types in TYPE_SETS:
        for k in K_GRID:
            for thr in THR_GRID:
                preds[(types, k, thr)] = flips(v12, idx_oof, sim_oof, L, conf_oof, types, k, thr)[0]
    full, chosen = nested(df, fold, preds, BASE_KEY)
    inc = weighted_score(df, full, "with_na")[0] - base
    nrows = int((full[TASKS].to_numpy() != v12[TASKS].to_numpy()).any(1).sum())
    print(f"\n[V16] chosen per fold = {[chosen[f] for f in sorted(chosen)]}")
    print(f"  nested-CV incremental over V12 = {inc:+.5f}  | OOF rows changed = {nrows}")
    for t in TASKS:
        a, b = task_f1(df[t], v12[t], t, "with_na"), task_f1(df[t], full[t], t, "with_na")
        print(f"    {t:24s} {a:.4f} -> {b:.4f}  ({b-a:+.4f})")

    if inc <= 0.0005:
        print(f"\n-> incremental {inc:+.5f} <= +0.0005. Do NOT submit V16; V12 stays final.")
        return
    from collections import Counter
    cnt = Counter(g for g in chosen.values() if g != BASE_KEY)
    if not cnt:
        print("\n-> nested chose base every fold; nothing to deploy.")
        return
    (types, k, thr), _ = cnt.most_common(1)[0]
    print(f"\n-> deploy config: types={types} k={k} thr={thr}")
    sub, ccnt = flips(v12_te, idx_te, sim_te, L, conf_te, types, k, thr)
    sub = sub.reset_index(drop=True)
    n_te = int((sub[TASKS].to_numpy() != v12_te[TASKS].to_numpy()).any(1).sum())
    print(f"test flips by type = {ccnt}; total test rows changed = {n_te} (cap {TEST_FLIP_CAP})")
    if n_te > TEST_FLIP_CAP:
        print("-> too many test flips; NOT submitting. V12 stays final.")
        return
    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in TASKS:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v16_template_knn.csv")


if __name__ == "__main__":
    main()
