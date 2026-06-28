"""V25 = CLARITY committee (cascade-SAFE), the free decisive test of the quality lever.
Base = V18. ONLY on rows where V18 evidence_status=Yes (quality is a real Clear/NotClear
class). Apply the SAME 2/3-committee idea that worked for evidence (V18), now to
Clear vs Not Clear: votes from {encoder argmax(Clear vs NotClear), Sonnet quality,
Haiku quality}. Flip V18 quality Not Clear<->Clear on >=2/3 consensus. NEVER touches
evidence_status / promise / timeline, NEVER assigns Misleading -> zero cascade risk.

If OOF over V18 > +0.0020 the quality surface is real (and a Qwen QLoRA quality-only
model is worth GPU). If it fails, the Clear/NotClear boundary is noise-ceiling-bound and
a bigger model won't help either -> lock V18. Run: python -m esg.build_v25_clarity_committee"""
import numpy as np

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.cascade import QUALITY_CLASSES
from esg.data_utils import NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]
CI = QUALITY_CLASSES.index("Clear")
NCI = QUALITY_CLASSES.index("Not Clear")


def v18_of(df, P, fsc, son, hai):
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    return v18.reset_index(drop=True)


def clarity_flip(v18, pq, ids, son, hai):
    out = v18.reset_index(drop=True).copy()
    E = out["evidence_status"].to_numpy()
    Q = out["evidence_quality"].to_numpy().copy()
    enc_clear = pq[:, CI] > pq[:, NCI]                       # encoder Clear vs NotClear
    s_q = [son.get(str(i), {}).get("evidence_quality") for i in ids]
    h_q = [hai.get(str(i), {}).get("evidence_quality") for i in ids]
    n_c2nc = n_nc2c = 0
    for i in range(len(out)):
        if E[i] != "Yes" or Q[i] not in ("Clear", "Not Clear"):
            continue
        cv = int(enc_clear[i]) + int(s_q[i] == "Clear") + int(h_q[i] == "Clear")
        nv = int(not enc_clear[i]) + int(s_q[i] == "Not Clear") + int(h_q[i] == "Not Clear")
        if Q[i] == "Not Clear" and cv >= 2 and cv > nv:
            Q[i] = "Clear"; n_nc2c += 1
        elif Q[i] == "Clear" and nv >= 2 and nv > cv:
            Q[i] = "Not Clear"; n_c2nc += 1
    out["evidence_quality"] = Q
    return out, n_nc2c, n_c2nc


def main():
    df = load_labeled().reset_index(drop=True)
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v18 = v18_of(df, P, fsc, son, hai)
    base = weighted_score(df, v18, "with_na")[0]
    full, n_nc2c, n_c2nc = clarity_flip(v18, P[3], df["id"].tolist(), son, hai)
    inc = weighted_score(df, full, "with_na")[0] - base
    q0 = task_f1(df["evidence_quality"], v18["evidence_quality"], "evidence_quality", "with_na")
    q1 = task_f1(df["evidence_quality"], full["evidence_quality"], "evidence_quality", "with_na")
    # precision of the two flip directions vs gold
    g = df["evidence_quality"].to_numpy()
    ch = full["evidence_quality"].to_numpy() != v18["evidence_quality"].to_numpy()
    prec = (g[ch] == full["evidence_quality"].to_numpy()[ch]).mean() if ch.sum() else 0
    print(f"V18 OOF base = {base:.5f}")
    print(f"clarity flips: NotClear->Clear={n_nc2c}, Clear->NotClear={n_c2nc} (total {int(ch.sum())})")
    print(f"  flip precision vs gold = {prec:.1%}")
    print(f"  evidence_quality F1 {q0:.4f} -> {q1:.4f}  ({q1-q0:+.4f})")
    print(f"OOF incremental over V18 = {inc:+.5f}")
    if inc <= 0.0020:
        print(f"\n-> <= +0.0020. Clarity boundary is noise-ceiling-bound; a bigger model "
              f"(Qwen QLoRA) is unlikely to beat this. Lock V18, do NOT spend GPU.")
        return
    print("\n-> PASS. Clarity surface is real. Building test submission (and Qwen QLoRA now justified).")
    te = load_split("test"); TP = parts(te, "te")
    s_t, h_t = load_lab("llm_fewshot_test_sonnet.json"), load_lab("llm_fewshot_test_haiku.json")
    v18_te = v18_of(te, TP, feat_score(te["data"]), s_t, h_t)
    sub, a, b = clarity_flip(v18_te, TP[3], te["id"].tolist(), s_t, h_t)
    sub = sub.reset_index(drop=True)
    print(f"test clarity flips: NotClear->Clear={a}, Clear->NotClear={b}")
    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in TASKS:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v25_clarity_committee.csv")


if __name__ == "__main__":
    main()
