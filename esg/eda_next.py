"""Two decision-bound EDAs that inform the mDeBERTa bet BEFORE the H200 run finishes:
(1) ERROR-OVERLAP on the 152 evidence No-recall misses — are they 'unanimous-hard' (encoder
    + Sonnet + Haiku ALL wrong => a new architecture cannot help) or 'model-specific' (>=1 model
    already says No => a decorrelated architecture might catch them). This bounds mDeBERTa's ceiling.
(2) TOKEN-LENGTH at mDeBERTa's max_len=384 — how much evidence text is truncated (info loss).
Run: python -m esg.build/eda... -> python -m esg.eda_next"""
import numpy as np

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import load_labeled, load_split

EV = ["Yes", "No", "N/A"]


def err_overlap():
    df = load_labeled().reset_index(drop=True)
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18 = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)[0].reset_index(drop=True)
    gold = df["evidence_status"].to_numpy(); v18e = v18["evidence_status"].to_numpy()
    enc2 = P[6]
    ids = df["id"].tolist()
    se = np.array([son.get(str(i), {}).get("evidence_status") for i in ids], dtype=object)
    he = np.array([hai.get(str(i), {}).get("evidence_status") for i in ids], dtype=object)

    miss = (gold == "No") & (v18e == "Yes")        # the evidence No-recall misses
    enc_yes = enc2 >= 0.5
    son_yes = se == "Yes"; hai_yes = he == "Yes"
    votes_no = (~enc_yes).astype(int) + (se == "No").astype(int) + (he == "No").astype(int)
    unanimous_yes = miss & enc_yes & son_yes & hai_yes
    has_no_vote = miss & (votes_no >= 1)
    print("=== (1) evidence No-recall error overlap ===")
    print(f"gold No total = {(gold=='No').sum()} | V18 misses (No->Yes) = {miss.sum()} (No-recall {1-miss.sum()/(gold=='No').sum():.1%})")
    print(f"  of misses: ALL-3-models-say-Yes (unanimous-hard, mDeBERTa CANNOT help) = {unanimous_yes.sum()} ({unanimous_yes.sum()/max(miss.sum(),1):.0%})")
    print(f"  of misses: >=1 model already says No (decorrelated, mDeBERTa MIGHT help) = {has_no_vote.sum()} ({has_no_vote.sum()/max(miss.sum(),1):.0%})")
    print(f"  encoder conf on misses: enc2 median={np.median(enc2[miss]):.2f} (near .5 => boundary)")
    # absolute ceiling: even an oracle 3-model committee floor
    all_goldno = gold == "No"
    una_floor = (all_goldno & enc_yes & son_yes & hai_yes).sum()
    print(f"  intrinsic floor: gold-No rows ALL 3 models call Yes = {una_floor}/{all_goldno.sum()} "
          f"=> ~{una_floor} are unrecoverable by ANY ensemble member")


def token_len():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("microsoft/mdeberta-v3-base", use_fast=False)
    df = load_labeled(); te = load_split("test")
    print("\n=== (2) token length (mDeBERTa, max_len=384) ===")
    for name, d in [("labeled", df), ("test", te)]:
        lens = np.array([len(tok.encode(t, add_special_tokens=True)) for t in d["data"]])
        print(f"  {name}: p50={int(np.percentile(lens,50))} p90={int(np.percentile(lens,90))} "
              f"p99={int(np.percentile(lens,99))} max={lens.max()} | >384={np.mean(lens>384):.1%} >512={np.mean(lens>512):.1%}")
    ev = df[df["evidence_status"] == "Yes"]
    elens = np.array([len(tok.encode(t, add_special_tokens=True)) for t in ev["data"]])
    print(f"  evidence=Yes rows: >384={np.mean(elens>384):.1%} (these lose tail info at 384)")


def main():
    global feat_score
    from esg.exp_evno import feat_score
    err_overlap()
    token_len()


if __name__ == "__main__":
    main()
