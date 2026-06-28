"""V24 = fold-safe metadata page-consistency rule (offline; no GPT; uses only training
labels via report-page grouping — no test labels). Base = V18. For each task, if a
(pdf_url,page) cluster is label-HOMOGENEOUS among training rows (>=MIN_CLUSTER rows, all
same gold label), fix an isolated held-out/test prediction in that cluster that disagrees.
Re-enforces hierarchy. Build iff OOF over V18 > +0.0015 AND test changes < 10.
Run: python -m esg.build_v24_metadata"""
from collections import Counter, defaultdict

import numpy as np

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import NA, SUB_DIR, apply_hierarchy, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]
MIN_CLUSTER = 3


def v18_of(df, P, fsc, son, hai):
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    return v18.reset_index(drop=True)


def ckey(r):
    u = str(r.get("pdf_url") or r.get("company_source") or r.get("company") or "")
    return (u, str(r.get("page_number")))


def homog_clusters(rows, idxs, gold):
    """cluster -> task -> single homogeneous label (only if >=MIN_CLUSTER & all same)."""
    acc = defaultdict(lambda: {t: Counter() for t in TASKS})
    for i in idxs:
        k = ckey(rows[i])
        for t in TASKS:
            acc[k][t][gold[t][i]] += 1
    out = {}
    for k, d in acc.items():
        out[k] = {}
        for t in TASKS:
            c = d[t]
            if sum(c.values()) >= MIN_CLUSTER and len(c) == 1:
                out[k][t] = next(iter(c))
    return out


def main():
    df = load_labeled().reset_index(drop=True)
    rows = df.to_dict("records")
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v18 = v18_of(df, P, fsc, son, hai)
    base = weighted_score(df, v18, "with_na")[0]
    gold = {t: df[t].to_numpy() for t in TASKS}

    full = v18.copy()
    arr = {t: full[t].to_numpy().copy() for t in TASKS}
    nchg = 0
    for f in sorted(set(fold)):
        tr = [i for i in range(len(df)) if fold[i] != f]
        hc = homog_clusters(rows, tr, gold)
        for i in np.where(fold == f)[0]:
            k = ckey(rows[i])
            for t in TASKS:
                lab = hc.get(k, {}).get(t)
                if lab is not None and arr[t][i] != lab:
                    arr[t][i] = lab; nchg += 1
    for t in TASKS:
        full[t] = arr[t]
    full = apply_hierarchy(full)
    inc = weighted_score(df, full, "with_na")[0] - base
    nrows = int((full[TASKS].to_numpy() != v18[TASKS].to_numpy()).any(1).sum())
    # how many homogeneous clusters exist at all (diagnostic)
    allhc = homog_clusters(rows, list(range(len(df))), gold)
    nhc = sum(1 for k in allhc if allhc[k])
    print(f"V18 OOF base = {base:.5f}")
    print(f"homogeneous (pdf_url,page) clusters w/ >={MIN_CLUSTER} same-label rows: {nhc}")
    print(f"OOF cells changed = {nchg}, rows changed = {nrows}")
    print(f"OOF incremental over V18 = {inc:+.5f}")
    for t in TASKS:
        a, b = task_f1(df[t], v18[t], t, "with_na"), task_f1(df[t], full[t], t, "with_na")
        if abs(b - a) > 1e-9:
            print(f"  {t}: {a:.4f} -> {b:.4f} ({b-a:+.4f})")

    if inc <= 0.0015:
        print("-> <= +0.0015. Do NOT produce submission; V18 stays best.")
        return

    te = load_split("test")
    trows = te.to_dict("records")
    TP = parts(te, "te")
    s_t, h_t = load_lab("llm_fewshot_test_sonnet.json"), load_lab("llm_fewshot_test_haiku.json")
    v18_te = v18_of(te, TP, feat_score(te["data"]), s_t, h_t)
    hc_all = homog_clusters(rows, list(range(len(df))), gold)   # all labeled as training for test
    sub = v18_te.copy()
    a2 = {t: sub[t].to_numpy().copy() for t in TASKS}
    for i in range(len(te)):
        k = ckey(trows[i])
        for t in TASKS:
            lab = hc_all.get(k, {}).get(t)
            if lab is not None and a2[t][i] != lab:
                a2[t][i] = lab
    for t in TASKS:
        sub[t] = a2[t]
    sub = apply_hierarchy(sub).reset_index(drop=True)
    n_te = int((sub[TASKS].to_numpy() != v18_te[TASKS].to_numpy()).any(1).sum())
    print(f"-> PASS OOF. test rows changed = {n_te} (cap 10)")
    if n_te >= 10:
        print("-> test changes >= 10; not building. V18 stays.")
        return
    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in TASKS:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v24_metadata.csv")


if __name__ == "__main__":
    main()
