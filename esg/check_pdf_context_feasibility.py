"""L6 Phase-1: FAST feasibility + page-local context SIGNAL test on LABELED rows only.
Reuses rag_phase0.lpath (md5(url)->rag_quarantine PDF) and rag_phase1 feature logic, but
(a) SILENCES MuPDF font noise (the slowdown), (b) caches context for labeled rows only,
(c) reports mapping coverage / open / extract / snippet-hit@page±1 / page-offset histogram,
and (d) the fold-safe marginal QUALITY contribution of page-local context over the current
base (Clear/NotClear override on evidence=Yes rows). NO LLM cost. This decides whether an
LLM Context Expert is even worth building. Run: python -m esg.check_pdf_context_feasibility"""
import json
import time
from pathlib import Path

import fitz
import numpy as np
from sklearn.linear_model import LogisticRegression

from esg.build_v5 import BLEND
from esg.build_v13 import parts
from esg.build_v18_committee import load_lab
from esg.data_utils import load_labeled
from esg.exp_evno import feat_score
from esg.metric import task_f1, weighted_score
from esg.rag_phase0 import lpath
from esg.rag_phase1 import base_feats, ctx_feats, norm, v18_of

fitz.TOOLS.mupdf_display_errors(False)   # <-- the fix: stop the per-page font-error flood
OUT = Path("runs/pdf_context")
OUT.mkdir(parents=True, exist_ok=True)
META_FILES = ["data/vpesg_4k_train_1000.json", "data/vpesg4k_val_1000.json", "data/vpesg4k_test_2000.json"]


def main():
    t0 = time.time()
    df = load_labeled().reset_index(drop=True)
    meta = {}
    for f in META_FILES:
        for r in json.load(open(f, encoding="utf-8")):
            meta[str(r.get("id"))] = {"url": r.get("pdf_url"), "pg": r.get("page_number"), "data": r.get("data", "")}
    ids = df["id"].astype(str).tolist()
    n = len(ids)

    docs = {}
    def doc(u):
        if u not in docs:
            try:
                docs[u] = fitz.open(lpath(u)) if (u and lpath(u).exists()) else None
            except Exception:
                docs[u] = None
        return docs[u]

    mapped = opened = extracted = hit = 0
    offsets = []
    cache = {}
    for rid in ids:
        m = meta.get(rid, {}); u = m.get("url"); pg = m.get("pg"); data = m.get("data", "")
        ctx, grounded = "", 0
        if u and lpath(u).exists():
            mapped += 1
            d = doc(u)
            if d is not None:
                opened += 1; npg = d.page_count
                try:
                    guess = int(str(pg).strip()) - 1
                except Exception:
                    guess = None
                txt = ""
                if guess is not None:
                    for k in (guess - 1, guess, guess + 1):
                        if 0 <= k < npg:
                            try:
                                txt += d.load_page(k).get_text()
                            except Exception:
                                pass
                if txt.strip():
                    extracted += 1
                key = norm(data); probe = key[8:38]; true = None
                if guess is not None and len(probe) >= 10:
                    for off in [0, -1, 1, -2, 2, -3, 3, 4, 5, -4, -5, 6, 7, -6, -7, 8, 9, 10, -8, -9, -10]:
                        k = guess + off
                        if 0 <= k < npg:
                            try:
                                if probe in norm(d.load_page(k).get_text()):
                                    true = k; grounded = 1; hit += 1; offsets.append(off); break
                            except Exception:
                                pass
                if true is None:
                    true = guess if guess is not None else 0
                ctx = " ".join(d.load_page(k).get_text() for k in (true - 1, true, true + 1) if 0 <= k < npg)
        cache[rid] = {"ctx": ctx[:6000], "g": grounded}

    off = np.array(offsets) if offsets else np.array([])
    feas = {"labeled_rows": n, "mapping_coverage": mapped / n, "open_success": opened / n,
            "extract_success": extracted / max(opened, 1),
            "snippet_hit_page_pm1": int((np.abs(off) <= 1).sum()) / n if len(off) else 0.0,
            "snippet_hit_any_pm10": hit / n,
            "page_offset_hist": {str(int(o)): int((off == o).sum()) for o in sorted(set(offsets))},
            "avg_sec_per_row": (time.time() - t0) / n}

    # ---- SIGNAL: fold-safe page-local context -> Quality (Clear/NotClear), over current base ----
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v18 = v18_of(df, P, fsc, son, hai)
    base = weighted_score(df, v18, "with_na")[0]
    Xb = base_feats(df, P, son, hai, fsc)
    Xc = np.array([ctx_feats(cache[i]["ctx"], d) for i, d in zip(ids, df["data"])])
    Xc = np.column_stack([Xc, [cache[i]["g"] for i in ids]])
    gq = df["evidence_quality"].to_numpy()
    trainable = (df["evidence_status"].to_numpy() == "Yes") & np.isin(gq, ["Clear", "Not Clear"])
    y = (gq == "Clear").astype(int)
    q0 = task_f1(df["evidence_quality"], v18["evidence_quality"], "evidence_quality", "with_na")

    def evaluate(X):
        pred = np.zeros(len(df), int)
        for f in sorted(set(fold)):
            tr = (fold != f) & trainable
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr], y[tr])
            pred[fold == f] = clf.predict(X[fold == f])
        full = v18.copy(); Q = full["evidence_quality"].to_numpy().copy()
        m = (full["evidence_status"].to_numpy() == "Yes") & np.isin(Q, ["Clear", "Not Clear"])
        Q[m] = np.where(pred == 1, "Clear", "Not Clear")[m]; full["evidence_quality"] = Q
        inc = weighted_score(df, full, "with_na")[0] - base
        q1 = task_f1(df["evidence_quality"], full["evidence_quality"], "evidence_quality", "with_na")
        folds = [round(weighted_score(df[fold == f], full[fold == f], "with_na")[0]
                       - weighted_score(df[fold == f], v18[fold == f], "with_na")[0], 4) for f in sorted(set(fold))]
        n_flip = int((full["evidence_quality"].to_numpy() != v18["evidence_quality"].to_numpy()).sum())
        return inc, q1, folds, n_flip

    inc_b, _, _, _ = evaluate(Xb)
    inc_c, q1_c, folds_c, nflip = evaluate(np.column_stack([Xb, Xc]))
    sig = {"base_weighted": base, "quality_F1_base": q0, "quality_F1_with_ctx": q1_c,
           "inc_base_feats_only": inc_b, "inc_base_plus_context": inc_c,
           "context_marginal": inc_c - inc_b, "oof_quality_flips": nflip, "per_fold_delta_with_ctx": folds_c}

    rep = {"feasibility": feas, "signal": sig}
    (OUT / "feasibility_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    ok = feas["mapping_coverage"] >= 0.90 and feas["extract_success"] >= 0.85 and feas["snippet_hit_page_pm1"] >= 0.70
    print(f"\nFEASIBILITY: coverage {feas['mapping_coverage']:.1%}(>=90%) | extract {feas['extract_success']:.1%}(>=85%) | "
          f"hit@±1 {feas['snippet_hit_page_pm1']:.1%}(>=70%) -> {'PASS' if ok else 'FAIL'}")
    print(f"SIGNAL: page-local context marginal over base = {sig['context_marginal']:+.5f} "
          f"(need >+0.0020 to justify an LLM judge) | base+ctx OOF {inc_c:+.5f} | quality F1 {q0:.4f}->{q1_c:.4f}")


if __name__ == "__main__":
    main()
