"""Why does the conservative tie-breaker keep ZERO rows? Funnel the TEST-side distilled
evidence disagreements through each gate and show the student-confidence distribution on
the rows where it actually disagrees with V18. Run: python -m esg.diag_distill_funnel"""
import numpy as np
import pandas as pd

from esg.build_v13 import parts
from esg.build_v18_committee import load_lab
from esg.data_utils import SUB_DIR, load_split

EV_CLASSES = ["Yes", "No", "N/A"]
ACTIVE = {"Yes", "No"}
CFG = "a0.7_T2.0"


def main():
    te = load_split("test")
    Z = np.load("runs/distill_students.npz")
    hyb = pd.read_csv(SUB_DIR / "sub_hybrid_best_nohier.csv", keep_default_na=False, dtype=str)
    v18 = hyb["evidence_status"].to_numpy()
    stud = Z[f"{CFG}_ev_te"]
    enc2 = parts(te, "te")[6]
    son, hai = load_lab("llm_fewshot_test_sonnet.json"), load_lab("llm_fewshot_test_haiku.json")
    ids = te["id"].tolist()

    s_arg = np.array([EV_CLASSES[int(r.argmax())] for r in stud], dtype=object)
    s_conf = stud.max(1)

    disagree = (s_arg != v18)
    yn = disagree & np.isin(v18, list(ACTIVE)) & np.isin(s_arg, list(ACTIVE))  # Yes<->No only
    na_involved = disagree & ~yn

    print(f"total test rows = {len(te)}")
    print(f"student vs V18 disagreements (all)      = {int(disagree.sum())}")
    print(f"  of which involve N/A (excluded by #6) = {int(na_involved.sum())}")
    print(f"  of which are Yes<->No (eligible)      = {int(yn.sum())}")
    if yn.sum():
        print(f"  Yes<->No student-conf: min={s_conf[yn].min():.3f} "
              f"median={np.median(s_conf[yn]):.3f} max={s_conf[yn].max():.3f}")
        print(f"  Yes<->No |enc2-0.5|:  min={np.abs(enc2[yn]-0.5).min():.3f} "
              f"median={np.median(np.abs(enc2[yn]-0.5)):.3f}")

    # progressive funnel on the Yes<->No eligible set
    def llm_agree(i):
        se = son.get(str(ids[i]), {}).get("evidence_status")
        he = hai.get(str(ids[i]), {}).get("evidence_status")
        return se == s_arg[i] or he == s_arg[i]

    idx = np.where(yn)[0]
    f_conf = [i for i in idx if s_conf[i] >= 0.90]
    f_bnd = [i for i in f_conf if abs(enc2[i] - 0.5) < 0.20]
    f_llm = [i for i in f_bnd if llm_agree(i)]
    print(f"\nfunnel (Yes<->No eligible):")
    print(f"  + student conf >= 0.90            -> {len(f_conf)}")
    print(f"  + ensemble |enc2-0.5| < 0.20      -> {len(f_bnd)}")
    print(f"  + >=1 LLM agrees                  -> {len(f_llm)}")

    # looser variant to show the landscape (conf>=0.80, no enc2 gate, LLM optional)
    f80 = [i for i in idx if s_conf[i] >= 0.80]
    f80_llm = [i for i in f80 if llm_agree(i)]
    print(f"\nlooser landscape:")
    print(f"  Yes<->No & conf>=0.80             -> {len(f80)}")
    print(f"  Yes<->No & conf>=0.80 & LLM agree -> {len(f80_llm)}")


if __name__ == "__main__":
    main()
