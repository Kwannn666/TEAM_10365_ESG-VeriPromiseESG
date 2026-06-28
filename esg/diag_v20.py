"""Diagnose GPT-5.5 adjudication quality vs gold on V18's 44 OOF evidence flips."""
import json

import numpy as np

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import load_labeled
from esg.exp_evno import feat_score


def main():
    df = load_labeled().reset_index(drop=True)
    P = parts(df, "oof")
    fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    mask = (v12["evidence_status"].to_numpy() == "Yes") & (v18["evidence_status"].to_numpy() == "No")
    gold = df["evidence_status"].to_numpy()
    g = json.load(open("runs/gpt_adjudicator_oof.json", encoding="utf-8"))
    ids = df["id"].tolist()

    flip = [i for i in range(len(df)) if mask[i]]
    v18_ok = sum(gold[i] == "No" for i in flip)
    print(f"V18 44 flips: correct(gold=No)={v18_ok}, wrong={len(flip)-v18_ok}, precision={v18_ok/len(flip):.1%}")
    rev = [i for i in flip if g.get(str(ids[i]), {}).get("evidence_status") == "Yes"]
    rev_undid_correct = sum(gold[i] == "No" for i in rev)
    rev_undid_wrong = sum(gold[i] != "No" for i in rev)
    print(f"GPT reverted {len(rev)}: {rev_undid_correct} were CORRECT flips GPT wrongly undid; "
          f"{rev_undid_wrong} were WRONG flips GPT correctly undid")
    print(f"GPT 'Yes' precision (correctly-undone / total-undone): "
          f"{rev_undid_wrong}/{len(rev)} = {rev_undid_wrong/max(len(rev),1):.1%}  (>50% needed to help)")


if __name__ == "__main__":
    main()
