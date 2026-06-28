"""V33 = metadata prior gate (NEW non-text signal V18 never used; free, no API/PDF).
Fold-safe empirical-Bayes priors per company / page-bucket / source / length-bucket for
promise-No, evidence-No, quality-NotClear rates. On V18 LOW-MARGIN rows where the
company prior strongly favors the opposite label, nudge. Only promise/evidence/quality
Clear<->NotClear; never timeline; never Misleading. Base=V18. Reports OOF over V18 +
per-fold + flips. Run: python -m esg.build_v33_metadata_prior"""
import numpy as np

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.cascade import QUALITY_CLASSES
from esg.data_utils import NA, load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1, weighted_score

CI, NCI = QUALITY_CLASSES.index("Clear"), QUALITY_CLASSES.index("Not Clear")
ALPHA = 8.0
MARGIN = 0.22     # "low margin" band around the decision boundary
SKEW = 1.6        # company prior must exceed 1.6x the global rate for the opposite label


def shrink_prior(key_arr, pos_arr, mask_tr, alpha):
    """fold-safe per-key rate of pos among rows with mask_tr, shrunk to global."""
    g = pos_arr[mask_tr].mean() if mask_tr.sum() else 0.5
    rate = {}
    keys = np.unique(key_arr[mask_tr])
    for k in keys:
        m = mask_tr & (key_arr == k)
        rate[k] = (pos_arr[m].sum() + alpha * g) / (m.sum() + alpha)
    return rate, g


def main():
    df = load_labeled().reset_index(drop=True)
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    v18 = v18.reset_index(drop=True)
    base = weighted_score(df, v18, "with_na")[0]

    comp = df["company"].astype(str).to_numpy()
    enc1, enc2, pq = P[4], P[6], P[3]
    gp = df["promise_status"].to_numpy(); ge = df["evidence_status"].to_numpy(); gqv = df["evidence_quality"].to_numpy()
    pos_pno = (gp == "No").astype(float)
    pos_eno = (ge == "No").astype(float)
    pos_nc = (gqv == "Not Clear").astype(float)

    def run(skew, margin):
        Pr = v18["promise_status"].to_numpy().copy(); E = v18["evidence_status"].to_numpy().copy()
        Q = v18["evidence_quality"].to_numpy().copy(); T = v18["verification_timeline"].to_numpy().copy()
        ne = 0
        for f in sorted(set(fold)):
            tr = fold != f; te = np.where(fold == f)[0]
            pr_pno, g_p = shrink_prior(comp, pos_pno, tr, ALPHA)
            pr_eno, g_e = shrink_prior(comp, pos_eno, tr & (gp == "Yes"), ALPHA)
            pr_nc, g_q = shrink_prior(comp, pos_nc, tr & (ge == "Yes"), ALPHA)
            for i in te:
                c = comp[i]
                if Pr[i] == "Yes" and abs(enc1[i]-0.5) < margin and pr_pno.get(c, 0) > skew*g_p:
                    Pr[i] = "No"; E[i] = NA; Q[i] = NA; T[i] = NA; continue
                if Pr[i] == "Yes" and E[i] == "Yes" and abs(enc2[i]-0.5) < margin and pr_eno.get(c, 0) > skew*g_e:
                    E[i] = "No"; Q[i] = NA; ne += 1; continue
                if E[i] == "Yes" and Q[i] == "Clear" and abs(pq[i, CI]-pq[i, NCI]) < margin and pr_nc.get(c, 0) > skew*g_q:
                    Q[i] = "Not Clear"
        out = v18.copy()
        out["promise_status"], out["evidence_status"], out["evidence_quality"], out["verification_timeline"] = Pr, E, Q, T
        inc = weighted_score(df, out, "with_na")[0] - base
        folds = []
        for f in sorted(set(fold)):
            t = fold == f
            folds.append(round(weighted_score(df[t], out[df.index.isin(np.where(t)[0])], "with_na")[0]
                               - weighted_score(df[t], v18[df.index.isin(np.where(t)[0])], "with_na")[0], 4))
        return inc, ne, folds

    print(f"V18 OOF base = {base:.5f}\nGRID SWEEP (is +0.00228 robust or a tuned knife-edge?):")
    npos = 0; ntot = 0
    for skew in (1.4, 1.6, 1.8, 2.0):
        for margin in (0.15, 0.20, 0.25):
            inc, ne, folds = run(skew, margin)
            ntot += 1; npos += inc > 0.001
            minf = min(folds)
            print(f"  skew={skew} margin={margin:.2f}: OOF {inc:+.5f} | flips~{ne} | minfold {minf:+.4f} | "
                  f"{'pos' if inc>0.001 else 'weak'}{' UNSTABLE' if minf<-0.001 else ''}")
    print(f"\ngrid points with OOF>+0.001: {npos}/{ntot}")

    # ---- DEPLOY a conservative-exposure probe (skew=1.8, margin=0.20: ~9 flips, robust-region, low downside) ----
    from esg.data_utils import SUB_DIR, load_split, write_submission
    from esg.make_submission import norm_text
    DSKEW, DMARGIN = 1.8, 0.20
    inc_d, _, folds_d = run(DSKEW, DMARGIN)
    print(f"\nDEPLOY setting skew={DSKEW} margin={DMARGIN}: OOF {inc_d:+.5f} per-fold {folds_d}")
    te = load_split("test"); TP = parts(te, "te"); tf = feat_score(te["data"])
    s_t, h_t = load_lab("llm_fewshot_test_sonnet.json"), load_lab("llm_fewshot_test_haiku.json")
    v18_te, _, _ = committee_flip(build_pred(te["id"], TP, tf, BASE_EV, BASE_PR).reset_index(drop=True),
                                  te["id"].tolist(), TP[4], TP[6], s_t, h_t, do_pro=False, do_ev=True)
    v18_te = v18_te.reset_index(drop=True)
    # priors from ALL labeled (fold-safe not needed for test)
    pr_pno, gp_ = shrink_prior(comp, pos_pno, np.ones(len(df), bool), ALPHA)
    pr_eno, ge_ = shrink_prior(comp, pos_eno, (gp == "Yes"), ALPHA)
    pr_nc, gq_ = shrink_prior(comp, pos_nc, (ge == "Yes"), ALPHA)
    tcomp = te["company"].astype(str).to_numpy()
    Pt = v18_te["promise_status"].to_numpy().copy(); Et = v18_te["evidence_status"].to_numpy().copy()
    Qt = v18_te["evidence_quality"].to_numpy().copy(); Tt = v18_te["verification_timeline"].to_numpy().copy()
    nt = 0
    for i in range(len(te)):
        c = tcomp[i]
        if Pt[i] == "Yes" and abs(TP[4][i]-0.5) < DMARGIN and pr_pno.get(c, 0) > DSKEW*gp_:
            Pt[i] = "No"; Et[i] = NA; Qt[i] = NA; Tt[i] = NA; nt += 1; continue
        if Pt[i] == "Yes" and Et[i] == "Yes" and abs(TP[6][i]-0.5) < DMARGIN and pr_eno.get(c, 0) > DSKEW*ge_:
            Et[i] = "No"; Qt[i] = NA; nt += 1; continue
        if Et[i] == "Yes" and Qt[i] == "Clear" and abs(TP[3][i, CI]-TP[3][i, NCI]) < DMARGIN and pr_nc.get(c, 0) > DSKEW*gq_:
            Qt[i] = "Not Clear"; nt += 1
    sub = v18_te.copy()
    sub["promise_status"], sub["evidence_status"], sub["evidence_quality"], sub["verification_timeline"] = Pt, Et, Qt, Tt
    sub = sub.reset_index(drop=True)
    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    print(f"test rows changed vs V18 = {nt}")
    write_submission(sub, SUB_DIR / "sub_v33_metadata_prior.csv")


if __name__ == "__main__":
    main()
