"""Phase 2+3 — cross-lingual external residual. Frozen intfloat/multilingual-e5-base embeds the
firewalled non-Chinese ML-Promise train (En/Fr/Ja) + our labeled + our test. LogReg + centroid
experts (promise Yes/No, evidence Yes/No) are trained ONLY on external data (so they are fold-safe
for ours). We report STANDALONE cross-lingual accuracy, then a nested leave-one-fold-out probability
blend over the Rank-5 base (evidence: Yes<->No no-cascade; promise: Yes->No selective + cascade),
and apply the user's submission gate. NO fine-tuning, safe file never written.
Run: python -m esg.external_residual_experiment"""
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
from esg.data_utils import NA, load_labeled, load_split
from esg.exp_evno import feat_score
from esg.metric import task_f1, weighted_score

OUT = Path("runs/external_promiseeval")
EV = ["Yes", "No", "N/A"]
GRID_W = [0.0, 0.02, 0.05, 0.08, 0.10, 0.15]
MODEL = "intfloat/multilingual-e5-base"
FROZEN_T1 = 0.5625


def embed(texts, device):
    tok = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModel.from_pretrained(MODEL).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            b = ["query: " + str(t) for t in texts[i:i + 32]]
            enc = tok(b, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            h = m(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            emb = torch.nn.functional.normalize(emb, dim=1)
            out.append(emb.cpu().numpy())
    del m; torch.cuda.empty_cache()
    return np.concatenate(out)


def pf1(gold, pred, task):
    return task_f1(pd.Series(gold), pd.Series(pred), task, "with_na")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ext_df = pd.DataFrame(json.loads((OUT / "external_clean_train.json").read_text(encoding="utf-8")))
    df = load_labeled().reset_index(drop=True); te = load_split("test")
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    print(f"embed external={len(ext_df)} labeled={len(df)} test={len(te)} on {device}", flush=True)
    E_ext = embed(ext_df["data"].tolist(), device)
    E_lab = embed(df["data"].tolist(), device)
    E_te = embed(te["data"].tolist(), device)

    def expert_probs(task):
        if task == "promise":
            mask = ext_df["promise_status"].isin(["Yes", "No"]).to_numpy()
            y = (ext_df["promise_status"][mask] == "Yes").astype(int).to_numpy()
        else:
            mask = ext_df["evidence_status"].isin(["Yes", "No"]).to_numpy()
            y = (ext_df["evidence_status"][mask] == "Yes").astype(int).to_numpy()
        clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(E_ext[mask], y)
        return clf.predict_proba(E_lab)[:, 1], clf.predict_proba(E_te)[:, 1]

    extP_lab, extP_te = expert_probs("promise")
    extE_lab, extE_te = expert_probs("evidence")

    # standalone cross-lingual diagnostic on our labeled
    gp, ge = df["promise_status"].to_numpy(), df["evidence_status"].to_numpy()
    sp = np.where(extP_lab >= 0.5, "Yes", "No")
    se = np.where(extE_lab >= 0.5, "Yes", "No")
    acc_p = float((sp == gp).mean())
    em = np.isin(ge, ["Yes", "No"])
    acc_e = float((se[em] == ge[em]).mean())
    print(f"STANDALONE cross-lingual (En/Fr/Ja -> Chinese): promise acc={acc_p:.3f} | "
          f"evidence(Yes/No) acc={acc_e:.3f}  (majority promise={max((gp=='Yes').mean(),(gp=='No').mean()):.3f}, "
          f"evidence={max((ge[em]=='Yes').mean(),(ge[em]=='No').mean()):.3f})", flush=True)

    # ---- Rank-5 base OOF (v18 + nested mDeBERTa evidence blend) ----
    P = parts(df, "oof"); fsc = feat_score(df["data"]); p1 = P[0]
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18 = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)[0].reset_index(drop=True)
    pb_oof, _ = teacher_dists(df, "oof", v18["evidence_status"].tolist(), v12["evidence_quality"].tolist())
    Z = np.load("runs/mdeberta_evidence_out.npz", allow_pickle=True)
    pm_oof = Z["oof_probs"]
    blended = np.array(EV, dtype=object)[pb_oof.argmax(1)]; wpf = {}
    for fl in sorted(set(fold)):
        oth = fold != fl; best = (-1, 0.0)
        for w in GRID_W + [0.20]:
            lab = np.array(EV, dtype=object)[((1 - w) * pb_oof + w * pm_oof).argmax(1)]
            s = pf1(ge[oth], lab[oth], "evidence_status")
            if s > best[0]:
                best = (s, w)
        wpf[fl] = best[1]; blended[fold == fl] = np.array(EV, dtype=object)[((1 - best[1]) * pb_oof + best[1] * pm_oof).argmax(1)][fold == fl]
    base = v18.copy(); base["evidence_status"] = blended
    base_w = weighted_score(df, base, "with_na")[0]
    base_pF1 = pf1(gp, base["promise_status"].to_numpy(), "promise_status")
    base_eF1 = pf1(ge, base["evidence_status"].to_numpy(), "evidence_status")
    print(f"Rank-5 base OOF: weighted={base_w:.5f} promiseF1={base_pF1:.4f} evidenceF1={base_eF1:.4f}", flush=True)

    # ---- nested LOFO residual: evidence Yes<->No (no cascade) + promise Yes->No (cascade) ----
    pe_yes = pb_oof[:, 0] / np.clip(pb_oof[:, 0] + pb_oof[:, 1], 1e-9, None)   # current evidence P(Yes|Yes,No)
    def apply_resid(w_e, w_p, idx=None):
        pred = base.copy()
        ev = pred["evidence_status"].to_numpy().copy()
        sel = np.isin(ev, ["Yes", "No"]) if idx is None else (np.isin(ev, ["Yes", "No"]) & idx)
        be = (1 - w_e) * pe_yes + w_e * extE_lab
        ev[sel] = np.where(be[sel] >= 0.5, "Yes", "No")
        pred["evidence_status"] = ev
        # promise Yes->No only (cascade N/A), selective
        pr = pred["promise_status"].to_numpy().copy()
        bp = (1 - w_p) * p1 + w_p * extP_lab
        flipP = (pr == "Yes") & (bp < FROZEN_T1)
        for c, v in [("promise_status", "No"), ("evidence_status", NA), ("evidence_quality", NA), ("verification_timeline", NA)]:
            a = pred[c].to_numpy().copy(); a[flipP] = v; pred[c] = a
        return pred

    best_per_fold = {}
    for fl in sorted(set(fold)):
        oth = fold != fl
        best = (-1, 0.0, 0.0)
        for we in GRID_W:
            for wp in GRID_W:
                pr = apply_resid(we, wp)
                s = weighted_score(df[oth], pr[oth], "with_na")[0]
                if s > best[0]:
                    best = (s, we, wp)
        best_per_fold[fl] = (best[1], best[2])
    # held-out application
    newpred = base.copy()
    for fl in sorted(set(fold)):
        we, wp = best_per_fold[fl]
        pr = apply_resid(we, wp)
        for c in ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]:
            a = newpred[c].to_numpy(); a[fold == fl] = pr[c].to_numpy()[fold == fl]; newpred[c] = a

    new_w = weighted_score(df, newpred, "with_na")[0]
    new_pF1 = pf1(gp, newpred["promise_status"].to_numpy(), "promise_status")
    new_eF1 = pf1(ge, newpred["evidence_status"].to_numpy(), "evidence_status")
    perfold = [round(weighted_score(df[fold == fl], newpred[fold == fl], "with_na")[0]
                     - weighted_score(df[fold == fl], base[fold == fl], "with_na")[0], 4) for fl in sorted(set(fold))]
    npos = sum(d >= 0 for d in perfold)
    chg = (newpred["evidence_status"].to_numpy() != base["evidence_status"].to_numpy()) | \
          (newpred["promise_status"].to_numpy() != base["promise_status"].to_numpy())
    rescued = int((chg & ((base["promise_status"].to_numpy() != gp) | (base["evidence_status"].to_numpy() != ge))
                   & ((newpred["promise_status"].to_numpy() == gp) & (newpred["evidence_status"].to_numpy() == ge))).sum())
    broke = int((chg & ((base["promise_status"].to_numpy() == gp) & (base["evidence_status"].to_numpy() == ge))
                 & ((newpred["promise_status"].to_numpy() != gp) | (newpred["evidence_status"].to_numpy() != ge))).sum())
    rprec = rescued / max(int(chg.sum()), 1)

    res = {"standalone": {"promise_acc": acc_p, "evidence_acc": acc_e},
           "base_weighted": round(base_w, 5), "new_weighted": round(new_w, 5), "weighted_delta": round(new_w - base_w, 5),
           "promise_F1": [round(base_pF1, 4), round(new_pF1, 4)], "evidence_F1": [round(base_eF1, 4), round(new_eF1, 4)],
           "promise_delta": round(new_pF1 - base_pF1, 5), "evidence_delta": round(new_eF1 - base_eF1, 5),
           "per_fold_delta": perfold, "folds_non_neg": npos, "oof_changed_rows": int(chg.sum()),
           "rescued": rescued, "broke": broke, "rescue_precision": round(rprec, 3),
           "best_w_per_fold": {str(k): v for k, v in best_per_fold.items()}}
    (OUT / "nested_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== NESTED RESULTS ===")
    print(json.dumps(res, ensure_ascii=False, indent=2))

    gate = {"weighted_delta>=+0.0015": (new_w - base_w) >= 0.0015, "4/5 folds non-neg": npos >= 4,
            "promise_delta>=0": (new_pF1 - base_pF1) >= 0, "evidence_delta>=0": (new_eF1 - base_eF1) >= 0,
            "rescued>broke": rescued > broke, "rescue_precision>=0.60": rprec >= 0.60}
    print("\n=== SUBMISSION GATE ===")
    for k, v in gate.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\n-> {'ALL GATES PASS — build candidate (test side)' if all(gate.values()) else 'DO NOT SUBMIT (gate not relaxed). Keep safe 0.6334.'}")


if __name__ == "__main__":
    main()
