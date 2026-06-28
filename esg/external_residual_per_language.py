"""Per-language external residual (GPT plan): same frozen E5 embeddings, but split En-only / Fr-only
/ Ja-only / combined. For each: standalone cross-lingual accuracy vs majority, then nested-LOFO
residual for Promise-only (no cascade) and Evidence active-only (Yes<->No, base P(N/A) PRESERVED,
never N/A->Yes). Reports per (lang,task) weighted delta + rescue. Gate: formal Δ>=+0.0015 / 4-5 folds
/ rescue>=0.60 ; min-bet Δ>=+0.0008 / 4-5 folds / rescue>=0.55 / 3-12 flips. No training, safe untouched.
Run: python -m esg.external_residual_per_language"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer

from esg.build_distill import teacher_dists
from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import load_labeled, load_split
from esg.exp_evno import feat_score
from esg.metric import task_f1
from esg.external_residual_experiment import embed

OUT = Path("runs/external_promiseeval")
EV = ["Yes", "No", "N/A"]
WS = [0.0, 0.02, 0.05, 0.08, 0.10, 0.15]
T1 = 0.5625
CACHE = OUT / "e5_emb.npz"


def pf1(gold, pred, task):
    return task_f1(pd.Series(gold), pd.Series(pred), task, "with_na")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ext = pd.DataFrame(json.loads((OUT / "external_clean_train.json").read_text(encoding="utf-8")))
    df = load_labeled().reset_index(drop=True); te = load_split("test")
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    if CACHE.exists():
        Z = np.load(CACHE); E_ext, E_lab = Z["ext"], Z["lab"]
    else:
        E_ext = embed(ext["data"].tolist(), device); E_lab = embed(df["data"].tolist(), device)
        np.savez(CACHE, ext=E_ext, lab=E_lab)
    print(f"embeddings ready (ext={len(E_ext)}, lab={len(E_lab)})", flush=True)

    # Rank-5 base OOF
    P = parts(df, "oof"); fsc = feat_score(df["data"]); p1 = P[0]
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18 = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)[0].reset_index(drop=True)
    pb_oof, _ = teacher_dists(df, "oof", v18["evidence_status"].tolist(), v12["evidence_quality"].tolist())
    Zm = np.load("runs/mdeberta_evidence_out.npz", allow_pickle=True); pm = Zm["oof_probs"]
    blended = np.array(EV, dtype=object)[pb_oof.argmax(1)]
    for fl in sorted(set(fold)):
        oth = fold != fl; best = (-1, 0.0)
        for w in WS + [0.20]:
            lab = np.array(EV, dtype=object)[((1 - w) * pb_oof + w * pm).argmax(1)]
            s = pf1(df["evidence_status"].to_numpy()[oth], lab[oth], "evidence_status")
            if s > best[0]: best = (s, w)
        blended[fold == fl] = np.array(EV, dtype=object)[((1 - best[1]) * pb_oof + best[1] * pm).argmax(1)][fold == fl]
    base_ev = blended.copy()
    base_pr = v18["promise_status"].to_numpy().copy()
    gp, ge = df["promise_status"].to_numpy(), df["evidence_status"].to_numpy()
    base_pF1, base_eF1 = pf1(gp, base_pr, "promise_status"), pf1(ge, base_ev, "evidence_status")
    pe_yes = pb_oof[:, 0] / np.clip(pb_oof[:, 0] + pb_oof[:, 1], 1e-9, None)
    print(f"base promiseF1={base_pF1:.4f} evidenceF1={base_eF1:.4f} | majority promise="
          f"{max((gp=='Yes').mean(),(gp=='No').mean()):.3f} evidence(act)="
          f"{max((ge[np.isin(ge,['Yes','No'])]=='Yes').mean(),(ge[np.isin(ge,['Yes','No'])]=='No').mean()):.3f}", flush=True)

    rows = []
    for lang in ["English", "French", "Japanese", "ALL"]:
        m = np.ones(len(ext), bool) if lang == "ALL" else (ext["lang"] == lang).to_numpy()
        # experts trained on this language only
        pm_mask = m & ext["promise_status"].isin(["Yes", "No"]).to_numpy()
        em_mask = m & ext["evidence_status"].isin(["Yes", "No"]).to_numpy()
        clfP = LogisticRegression(max_iter=3000, class_weight="balanced").fit(
            E_ext[pm_mask], (ext["promise_status"][pm_mask] == "Yes").astype(int))
        clfE = LogisticRegression(max_iter=3000, class_weight="balanced").fit(
            E_ext[em_mask], (ext["evidence_status"][em_mask] == "Yes").astype(int))
        exP, exE = clfP.predict_proba(E_lab)[:, 1], clfE.predict_proba(E_lab)[:, 1]
        accP = float((np.where(exP >= 0.5, "Yes", "No") == gp).mean())
        am = np.isin(ge, ["Yes", "No"])
        accE = float((np.where(exE >= 0.5, "Yes", "No")[am] == ge[am]).mean())

        # nested promise-only (no cascade): flip where confident+low-margin+disagree
        def nested_promise():
            new = base_pr.copy()
            for fl in sorted(set(fold)):
                oth = fold != fl; best = (-1, 0.0)
                for w in WS:
                    bp = (1 - w) * p1 + w * exP
                    cand = base_pr.copy()
                    gate = (np.abs(exP - 0.5) > 0.15) & (np.abs(p1 - T1) < 0.15)
                    cand = np.where(gate, np.where(bp >= T1, "Yes", "No"), base_pr)
                    s = pf1(gp[oth], cand[oth], "promise_status")
                    if s > best[0]: best = (s, w)
                w = best[1]; bp = (1 - w) * p1 + w * exP
                gate = (np.abs(exP - 0.5) > 0.15) & (np.abs(p1 - T1) < 0.15)
                cand = np.where(gate, np.where(bp >= T1, "Yes", "No"), base_pr)
                new[fold == fl] = cand[fold == fl]
            return new

        # nested evidence active-only (Yes<->No, preserve N/A)
        def nested_evidence():
            new = base_ev.copy(); active = np.isin(base_ev, ["Yes", "No"])
            for fl in sorted(set(fold)):
                oth = fold != fl; best = (-1, 0.0)
                for w in WS:
                    be = (1 - w) * pe_yes + w * exE
                    gate = active & (np.abs(exE - 0.5) > 0.15) & (np.abs(pe_yes - 0.5) < 0.15)
                    cand = np.where(gate, np.where(be >= 0.5, "Yes", "No"), base_ev)
                    s = pf1(ge[oth], cand[oth], "evidence_status")
                    if s > best[0]: best = (s, w)
                w = best[1]; be = (1 - w) * pe_yes + w * exE
                gate = active & (np.abs(exE - 0.5) > 0.15) & (np.abs(pe_yes - 0.5) < 0.15)
                cand = np.where(gate, np.where(be >= 0.5, "Yes", "No"), base_ev)
                new[fold == fl] = cand[fold == fl]
            return new

        npr, nev = nested_promise(), nested_evidence()
        dP = (pf1(gp, npr, "promise_status") - base_pF1)
        dE = (pf1(ge, nev, "evidence_status") - base_eF1)
        wdP, wdE = 0.20 * dP, 0.30 * dE
        cP = npr != base_pr; cE = nev != base_ev
        rP = int((cP & (base_pr != gp) & (npr == gp)).sum()); bP = int((cP & (base_pr == gp) & (npr != gp)).sum())
        rE = int((cE & (base_ev != ge) & (nev == ge)).sum()); bE = int((cE & (base_ev == ge) & (nev != ge)).sum())
        rows.append({"lang": lang, "stand_accP": round(accP, 3), "stand_accE": round(accE, 3),
                     "promiseF1_d": round(dP, 4), "evidenceF1_d": round(dE, 4),
                     "wdelta_promise": round(wdP, 5), "wdelta_evidence": round(wdE, 5),
                     "P_resc/broke": f"{rP}/{bP}", "E_resc/broke": f"{rE}/{bE}",
                     "P_flips": int(cP.sum()), "E_flips": int(cE.sum())})

    res = pd.DataFrame(rows)
    print("\n=== PER-LANGUAGE EXTERNAL RESIDUAL (OOF) ===")
    print(res.to_string(index=False))
    (OUT / "per_language_results.json").write_text(res.to_json(orient="records", force_ascii=False), encoding="utf-8")
    anyP = res["wdelta_promise"].max(); anyE = res["wdelta_evidence"].max()
    print(f"\nbest promise weighted Δ = {anyP:+.5f} | best evidence weighted Δ = {anyE:+.5f}")
    print("min-bet gate needs a column Δ>=+0.0008 with rescue>broke; formal needs Δ>=+0.0015.")
    print("-> " + ("a candidate may qualify; inspect rescue/folds" if max(anyP, anyE) >= 0.0008
                   else "NO language/column reaches even the min-bet floor -> DO NOT SUBMIT; stop external route."))


if __name__ == "__main__":
    main()
