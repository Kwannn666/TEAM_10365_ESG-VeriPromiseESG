"""Decision-bound EDA bundle (1)-(5):
 (1) confident-learning label-noise quantification (cleanlab if available, else manual)
 (2) per-ticker evidence performance (gain concentration / fragility)
 (3) enc2 calibration / reliability (over-confidence on errors?)
 (4) timeline error-overlap (already<->between<->more: unanimous-hard vs decorrelated)
 (5) paraphrase-augmentability of evidence No/N-A rows (English-data part is noted separately)
Run: python -m esg.eda_full"""
import re

import numpy as np

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.cascade import TIMELINE_CLASSES
from esg.data_utils import load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1

EV = ["Yes", "No", "N/A"]
Q = ["Clear", "Not Clear", "Misleading", "N/A"]


def setup():
    df = load_labeled().reset_index(drop=True)
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18 = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)[0].reset_index(drop=True)
    return df, P, son, hai, v12, v18


def ev_probs(P):
    p1, p2 = P[0], P[1]
    e = np.stack([p1 * p2, p1 * (1 - p2), 1 - p1], 1)
    return e / e.sum(1, keepdims=True)


def q_probs(P):
    p1, p2, pq = P[0], P[1], P[3]
    a = p1 * p2
    q = np.stack([a * pq[:, 0], a * pq[:, 1], a * 0.0 + 1e-6, 1 - a], 1)
    return q / q.sum(1, keepdims=True)


def cl1_label_noise(df, P, son, hai):
    print("=== (1) confident-learning label-noise ===")
    evp, qp = ev_probs(P), q_probs(P)
    ev_y = np.array([EV.index(x) for x in df["evidence_status"]])
    q_y = np.array([Q.index(x) for x in df["evidence_quality"]])
    try:
        from cleanlab.filter import find_label_issues
        for name, probs, y, classes in [("evidence", evp, ev_y, EV), ("quality", qp, q_y, Q)]:
            iss = find_label_issues(y, probs, return_indices_ranked_by="self_confidence")
            per = {classes[c]: int(((np.array(y)[iss] == c)).sum()) for c in range(len(classes))}
            print(f"  {name}: {len(iss)} likely label-issues / {len(y)} ({len(iss)/len(y):.1%}) | by gold class {per}")
    except Exception as e:
        print(f"  cleanlab unavailable ({str(e)[:50]}); manual confident-learning:")
        for name, probs, y, classes in [("evidence", evp, ev_y, EV), ("quality", qp, q_y, Q)]:
            pred = probs.argmax(1); p_gold = probs[np.arange(len(y)), y]
            issue = (pred != y) & (probs.max(1) > 0.70) & (p_gold < 0.15)
            per = {classes[c]: int(((y == c) & issue).sum()) for c in range(len(classes))}
            print(f"  {name}: {int(issue.sum())} model-confident-disagree / {len(y)} ({issue.mean():.1%}) | by gold class {per}")
    # specifically: of gold-No evidence rows the model confidently calls Yes
    gn = ev_y == EV.index("No")
    conf_yes = gn & (evp[:, EV.index("Yes")] > 0.7)
    print(f"  -> gold-No evidence with model P(Yes)>0.7 = {int(conf_yes.sum())}/{int(gn.sum())} "
          f"(prime mislabel-or-intrinsically-hard candidates; this caps recoverable No-recall)")


def cl2_per_ticker(df, v18):
    print("\n=== (2) per-ticker evidence performance (fragility) ===")
    tick = df["ticker"].to_numpy() if "ticker" in df.columns else df["company"].to_numpy()
    rows = []
    for t in set(tick):
        m = tick == t
        if m.sum() < 10:
            continue
        f = task_f1(df[m]["evidence_status"], v18[m]["evidence_status"], "evidence_status", "with_na")
        rows.append((int(m.sum()), f))
    fs = np.array([f for _, f in rows])
    print(f"  {len(rows)} tickers >=10 rows | evidence F1 per ticker: "
          f"min={fs.min():.3f} p25={np.percentile(fs,25):.3f} median={np.median(fs):.3f} max={fs.max():.3f}")
    print(f"  tickers with F1<0.65 = {(fs<0.65).sum()}/{len(rows)} | std={fs.std():.3f} "
          f"(high std => a blend gain may be company-concentrated => fragile on public)")


def cl3_calibration(df, P):
    print("\n=== (3) enc2 evidence-Yes calibration (active rows) ===")
    active = df["evidence_status"].to_numpy() != "N/A"     # promise=Yes rows
    enc2 = P[6][active]
    y = (df["evidence_status"].to_numpy()[active] == "Yes").astype(int)
    ece = 0.0; n = len(y)
    print(f"  {'bin':>10s} {'n':>5s} {'mean_p':>7s} {'actual':>7s} {'gap':>6s}")
    for lo in np.arange(0, 1, 0.2):
        m = (enc2 >= lo) & (enc2 < lo + 0.2)
        if m.sum() == 0:
            continue
        mp, act = enc2[m].mean(), y[m].mean()
        ece += m.sum() / n * abs(mp - act)
        print(f"  {lo:.1f}-{lo+0.2:.1f}  {m.sum():>5d} {mp:>7.2f} {act:>7.2f} {mp-act:>+6.2f}")
    print(f"  ECE = {ece:.3f} (high + positive gaps => encoder OVER-confident => new model can recalibrate)")


def cl4_timeline_overlap(df, P, son, hai):
    print("\n=== (4) timeline error-overlap (active rows) ===")
    active = df["verification_timeline"].to_numpy() != "N/A"
    gold = df["verification_timeline"].to_numpy()
    enc_pred = np.array(TIMELINE_CLASSES, dtype=object)[P[2].argmax(1)]
    ids = df["id"].tolist()
    st = np.array([son.get(str(i), {}).get("verification_timeline") for i in ids], dtype=object)
    ht = np.array([hai.get(str(i), {}).get("verification_timeline") for i in ids], dtype=object)
    miss = active & (enc_pred != gold)
    enc_right = enc_pred == gold
    one_right = miss & ((st == gold) | (ht == gold))             # >=1 LLM gets it right
    unan_wrong = miss & (st != gold) & (ht != gold) & (enc_pred != gold)
    print(f"  active timeline rows = {int(active.sum())} | encoder errors = {int(miss.sum())} (acc {enc_right[active].mean():.1%})")
    print(f"  of errors: >=1 model RIGHT (decorrelated, new model MIGHT help) = {int(one_right.sum())} ({one_right.sum()/max(miss.sum(),1):.0%})")
    print(f"  of errors: ALL models wrong (unanimous-hard) = {int(unan_wrong.sum())} ({unan_wrong.sum()/max(miss.sum(),1):.0%})")
    # the dominant adjacent-bucket confusion
    adj = miss & np.isin(gold, ["already", "between_2_and_5_years", "more_than_5_years"]) & \
        np.isin(enc_pred, ["already", "between_2_and_5_years", "more_than_5_years"])
    print(f"  already<->between<->more adjacent-bucket errors = {int(adj.sum())} (the bulk; ordinal, partly fuzzy)")


def cl5_augmentability(df):
    print("\n=== (5) paraphrase-augmentability of evidence No / N-A rows ===")
    has_num = df["data"].str.contains(r"\d")
    for lab in ["No", "N/A"]:
        m = df["evidence_status"] == lab
        ln = df[m]["data"].str.len()
        print(f"  evidence={lab}: {int(m.sum())} rows | median len={int(ln.median())} | %with-digits={has_num[m].mean():.0%} "
              f"| len 20-300 (paraphrasable) = {int(((ln>=20)&(ln<=300)).sum())}")
    print("  NOTE: real augmentation = LLM paraphrase + filters (preserve all num/year/%, E5>=0.88, V18 same label,")
    print("        Sonnet/Haiku >=1 agree, no test near-dup) — needs the Exp-B pipeline + OpenAI API (run only if mDeBERTa passes).")
    print("  NOTE: the English SemEval-train comparison needs downloading that dataset + a test-leak audit (separate step).")


def main():
    df, P, son, hai, v12, v18 = setup()
    cl1_label_noise(df, P, son, hai)
    cl2_per_ticker(df, v18)
    cl3_calibration(df, P)
    cl4_timeline_overlap(df, P, son, hai)
    cl5_augmentability(df)


if __name__ == "__main__":
    main()
