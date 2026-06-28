"""v12_strict = v11 + Promise-No conservative detector (GPT-refined with
commitment-tone). Flip promise Yes->No (cascade evidence/quality/timeline = N/A)
where encoder promise-Yes conf low AND Sonnet says No AND text lacks explicit
future-commitment language. nested-CV first; build only if overall>+0.001 AND
promise F1 up AND evidence/quality not materially down. Run: python -m esg.build_v12"""
import json

import numpy as np

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40
DET_TAU = 0.75  # v11 evidence-No detector
TAU_GRID = [0.45, 0.50, 0.55, 0.60, 0.65]
COMMIT = ["將", "預計", "承諾", "目標", "規劃", "達成", "降低", "提升", "投入",
          "預期", "可望", "力求", "實現", "完成", "增加至", "減少至", "推行", "導入"]


def commit_score(texts):
    return np.array([sum(w in str(t) for w in COMMIT) for t in texts])


def parts(df, pre):
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    eng = "oof" if pre == "oof" else "test"
    llm = json.loads(open(f"runs/llm_fewshot_{eng}_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(llm, df["id"].tolist())
    enc1, enc2 = avg(f"{pre}_p1"), avg(f"{pre}_p2")
    p1 = mix(enc1, o1, W[0])
    p2 = np.where(np.abs(enc2 - 0.5) > EV_TAU, enc2, mix(enc2, o2, W[1]))
    ptl = mix(avg(f"{pre}_ptl"), otl, W[2])
    pq = mix(avg(f"{pre}_pq"), oq, W[3])
    return p1, p2, ptl, pq, enc1, o1, enc2, o2


def v11_base(df, P, ids, fsc):
    p1, p2, ptl, pq, enc1, o1, enc2, o2 = P
    pred = assemble(ids, p1, p2, ptl, pq, *FROZEN)
    cand = ((pred["evidence_status"].to_numpy() == "Yes") & (o2 < 0.5)
            & (enc2 < DET_TAU) & (fsc <= 1))
    pred.loc[cand, "evidence_status"] = "No"
    pred.loc[cand, "evidence_quality"] = NA
    return pred


def promise_flip(pred, enc1, o1, csc, tau):
    out = pred.copy()
    cand = ((out["promise_status"].to_numpy() == "Yes") & (enc1 < tau)
            & (o1 < 0.5) & (csc == 0))
    for c, v in [("promise_status", "No"), ("evidence_status", NA),
                 ("evidence_quality", NA), ("verification_timeline", NA)]:
        arr = out[c].to_numpy().copy(); arr[cand] = v; out[c] = arr
    return out, int(cand.sum())


def main():
    df = load_labeled().reset_index(drop=True)
    ids = df["id"]
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof")
    enc1, o1 = P[4], P[5]
    fsc = feat_score(df["data"]); csc = commit_score(df["data"])
    base_pred = v11_base(df, P, ids, fsc)
    base = weighted_score(df, base_pred, "with_na")[0]
    print(f"v11 OOF base = {base:.5f}")

    pred_full = base_pred.copy()
    chosen = {}
    for f in sorted(set(fold)):
        tr = fold != f
        bp = base_pred[df.index.isin(np.where(tr)[0])]
        best = (weighted_score(df[tr], bp, "with_na")[0], None)
        for tau in TAU_GRID:
            c, _ = promise_flip(bp, enc1[tr], o1[tr], csc[tr], tau)
            s = weighted_score(df[tr], c, "with_na")[0]
            if s > best[0]:
                best = (s, tau)
        chosen[f] = best[1]
        te = fold == f
        bpt = base_pred[df.index.isin(np.where(te)[0])]
        held = promise_flip(bpt, enc1[te], o1[te], csc[te], chosen[f])[0] if chosen[f] else bpt
        pred_full.loc[pred_full.index[te], held.columns] = held.values
    delta = weighted_score(df, pred_full, "with_na")[0] - base
    pf = task_f1(df["promise_status"], pred_full["promise_status"], "promise_status", "with_na")
    ef = task_f1(df["evidence_status"], pred_full["evidence_status"], "evidence_status", "with_na")
    qf = task_f1(df["evidence_quality"], pred_full["evidence_quality"], "evidence_quality", "with_na")
    print(f"chosen tau={list(chosen.values())}")
    print(f"nested-CV delta={delta:+.5f} | promise {pf:.4f}(base .8161) evidence {ef:.4f}(.7013) quality {qf:.4f}(.4730)")
    ok = delta > 0.001 and pf > 0.8161 and ef > 0.70 - 0.003 and qf > 0.4730 - 0.003
    print(f"-> {'ACCEPT' if ok else 'REJECT'}")
    if not ok:
        print("not building v12; v11 stays best.")
        return

    tau = float(np.median([t for t in chosen.values() if t]))
    te = load_split("test")
    TP = parts(te, "te")
    tf = feat_score(te["data"]); tc = commit_score(te["data"])
    sub = v11_base(te, TP, te["id"], tf)
    sub, n = promise_flip(sub, TP[4], TP[5], tc, tau)
    sub = sub.reset_index(drop=True)
    print(f"deploy tau={tau}: flipped {n} test promise Yes->No")
    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v12_promise_no_strict.csv")


if __name__ == "__main__":
    main()
