"""Free OOF check: per-task macro-F1 of the evidence & quality COLUMNS across v10/v11/v12/
v18, to confirm the hybrid (V18 evidence + V12 quality) is the OOF-optimal column combo,
or surface a marginally better column for a tiny recombination gain. Run: python -m esg.build_col_compare"""
import numpy as np

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1

NONE = (0.0, 1)  # threshold that flips nothing


def main():
    df = load_labeled().reset_index(drop=True)
    fold = np.load("runs/cv_chinese-lert-base_seed42.npz")["fold"] if False else None
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")

    v10 = build_pred(df["id"], P, fsc, NONE, NONE).reset_index(drop=True)       # trust-gate only
    v11 = build_pred(df["id"], P, fsc, BASE_EV, NONE).reset_index(drop=True)    # + evidence-No
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)  # + promise cascade
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    v18 = v18.reset_index(drop=True)

    print(f"{'version':22s} {'promise':>8s} {'evidence':>9s} {'quality':>8s} {'timeline':>9s}")
    best = {}
    for name, pred in [("v10 trust-gate", v10), ("v11 +ev-No", v11), ("v12 +promise", v12), ("v18 +committee", v18)]:
        f = {c: task_f1(df[c], pred[c], c, "with_na") for c in
             ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]}
        print(f"{name:22s} {f['promise_status']:8.4f} {f['evidence_status']:9.4f} "
              f"{f['evidence_quality']:8.4f} {f['verification_timeline']:9.4f}")
        for c, v in f.items():
            if c not in best or v > best[c][1]:
                best[c] = (name, v)
    print("\nbest column per task (OOF):")
    for c, (n, v) in best.items():
        print(f"  {c:22s} {n} = {v:.4f}")
    print("\ncurrent hybrid uses: evidence=v18, quality=v12. If best evidence!=v18 or best quality!=v12,")
    print("a marginally better column exists -> tiny recombination gain possible (probe-worthy given tight cluster).")


if __name__ == "__main__":
    main()
