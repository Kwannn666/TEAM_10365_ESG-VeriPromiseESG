"""Report-local RAG — Phase 1: context-feature quality-only classifier.
Ground each row to its true report page (via `data` text search, offset-robust), take
page ±1 as context, extract context features (percent/year/KPI/frequency/assurance/
owner/quant/length/grounded), ADD them to the V26 base features, fold-safe train Clear
vs Not Clear on V18 evidence=Yes rows, apply ONLY to V18 evidence=Yes quality (Clear<->
Not Clear). Reports OOF over V18 AND over V26 (to isolate context value). Accept: OOF
over V18 > +0.0020, quality F1 +0.006, per-fold stable, test changes <30.
Context cached to runs/rag_context.json. Run: python -m esg.rag_phase1"""
import json
import re
import unicodedata
import warnings
from pathlib import Path

import numpy as np

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.cascade import QUALITY_CLASSES
from esg.data_utils import load_labeled, load_split
from esg.exp_evno import feat_score
from esg.metric import task_f1, weighted_score
from esg.rag_phase0 import lpath
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
CI, NCI = QUALITY_CLASSES.index("Clear"), QUALITY_CLASSES.index("Not Clear")
CTX_CACHE = Path("runs/rag_context.json")
KPI = ["目標", "減少", "降低", "提高", "達成", "減量", "增加", "比率", "百分", "提升", "下降"]
FREQ = ["每年", "每季", "每月", "每週", "定期", "年度", "逐年", "每日", "季度", "每半年"]
ASSUR = ["查核", "查證", "驗證", "認證", "第三方", "保證", "ISO", "GRI", "SBTi", "TCFD", "稽核", "審計", "標準"]
OWNER = ["委員會", "負責", "權責", "專責", "部門", "主管", "董事會", "小組", "單位"]


def norm(t):
    t = unicodedata.normalize("NFKC", str(t))
    return re.sub(r"\s+", "", re.sub(r"[^\w一-鿿]", "", t)).lower()


def build_context_cache(rows):
    import fitz
    if CTX_CACHE.exists():
        return json.loads(CTX_CACHE.read_text(encoding="utf-8"))
    docs, ptext = {}, {}

    def doc(u):
        if u not in docs:
            try:
                docs[u] = fitz.open(lpath(u))
            except Exception:
                docs[u] = None
        return docs[u]

    def ptxt(u, k):
        key = f"{u}|{k}"
        if key not in ptext:
            d = doc(u)
            try:
                ptext[key] = d.load_page(k).get_text() if d and 0 <= k < d.page_count else ""
            except Exception:
                ptext[key] = ""
        return ptext[key]

    cache = {}
    for n, (rid, u, pg, data) in enumerate(rows, 1):
        ctx, grounded = "", 0
        if u and lpath(u).exists():
            try:
                P = int(str(pg).strip()); guess = P - 1
                key = norm(data); probe = key[8:38]
                d = doc(u); npg = d.page_count if d else 0
                true = None
                if len(probe) >= 10:
                    for off in [0, -1, 1, -2, 2, -3, 3, 4, 5, -4, -5, 6, 7, -6, -7, 8, 9, 10, -8, -9, -10]:
                        k = guess + off
                        if 0 <= k < npg and probe in norm(ptxt(u, k)):
                            true = k; grounded = 1; break
                if true is None:
                    true = guess
                ctx = " ".join(ptxt(u, k) for k in (true - 1, true, true + 1) if 0 <= k < npg)
            except Exception:
                pass
        cache[str(rid)] = {"ctx": ctx[:6000], "g": grounded}
        if n % 500 == 0:
            print(f"  context {n}/{len(rows)}", flush=True)
            CTX_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    CTX_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache


def ctx_feats(ctx, data):
    c = str(ctx)
    n_pct = len(re.findall(r"\d+(?:\.\d+)?\s*[%％]", c))
    n_year = len(re.findall(r"20[2-5]\d", c))
    cnt = lambda L: sum(c.count(w) for w in L)
    nd = norm(data)
    nc = norm(c)
    overlap = len(set(nd) & set(nc)) / max(len(set(nd)), 1)
    return [n_pct, n_year, cnt(KPI), cnt(FREQ), cnt(ASSUR), cnt(OWNER),
            len(re.findall(r"\d", c)) / 50.0, len(c) / 2000.0, overlap]


def base_feats(df, P, son, hai, fsc):
    ids = df["id"].tolist()
    g = lambda s, f, v: np.array([s.get(str(i), {}).get(f) == v for i in ids], float)
    pq = P[3]
    return np.column_stack([pq[:, CI], pq[:, NCI], pq[:, CI] - pq[:, NCI],
                            g(son, "evidence_quality", "Clear"), g(son, "evidence_quality", "Not Clear"),
                            g(hai, "evidence_quality", "Clear"), g(hai, "evidence_quality", "Not Clear"),
                            P[6], fsc.astype(float)])


def v18_of(df, P, fsc, son, hai):
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    return v18.reset_index(drop=True)


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v18 = v18_of(df, P, fsc, son, hai)
    base = weighted_score(df, v18, "with_na")[0]

    allrows = [(r.get("id"), r.get("pdf_url"), r.get("page_number"), r.get("data", ""))
               for f in ["data/vpesg_4k_train_1000.json", "data/vpesg4k_val_1000.json", "data/vpesg4k_test_2000.json"]
               for r in json.load(open(f, encoding="utf-8"))]
    print("building/loading context cache...")
    cache = build_context_cache(allrows)
    grounded = np.mean([cache[str(i)]["g"] for i in df["id"]])
    print(f"context cache ready. OOF grounded fraction = {grounded:.1%}\n")

    Xb = base_feats(df, P, son, hai, fsc)
    Xc = np.array([ctx_feats(cache[str(i)]["ctx"], d) for i, d in zip(df["id"], df["data"])])
    Xc = np.column_stack([Xc, [cache[str(i)]["g"] for i in df["id"]]])
    gq = df["evidence_quality"].to_numpy()
    trainable = (df["evidence_status"].to_numpy() == "Yes") & np.isin(gq, ["Clear", "Not Clear"])
    y = (gq == "Clear").astype(int)
    q0 = task_f1(df["evidence_quality"], v18["evidence_quality"], "evidence_quality", "with_na")

    def evaluate(X, tag):
        pred = np.zeros(len(df), int)
        for f in sorted(set(fold)):
            tr = (fold != f) & trainable
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr], y[tr])
            pred[fold == f] = clf.predict(X[fold == f])
        full = v18.copy()
        Q = full["evidence_quality"].to_numpy().copy()
        m = (full["evidence_status"].to_numpy() == "Yes") & np.isin(Q, ["Clear", "Not Clear"])
        Q[m] = np.where(pred == 1, "Clear", "Not Clear")[m]
        full["evidence_quality"] = Q
        inc = weighted_score(df, full, "with_na")[0] - base
        q1 = task_f1(df["evidence_quality"], full["evidence_quality"], "evidence_quality", "with_na")
        folds = []
        for f in sorted(set(fold)):
            t = fold == f
            folds.append(round(weighted_score(df[t], full[df.index.isin(np.where(t)[0])], "with_na")[0]
                               - weighted_score(df[t], v18[df.index.isin(np.where(t)[0])], "with_na")[0], 4))
        print(f"[{tag:18s}] OOF over V18 = {inc:+.5f} | quality F1 {q0:.4f}->{q1:.4f} | per-fold {folds}")
        return inc

    print(f"V18 OOF base = {base:.5f} | V18 quality F1 = {q0:.4f}")
    inc_base = evaluate(Xb, "base feats (=V26)")
    inc_ctx = evaluate(np.column_stack([Xb, Xc]), "base + RAG context")
    print(f"\nRAG context marginal contribution = {inc_ctx - inc_base:+.5f}")
    if inc_ctx > 0.0020:
        print("-> base+context > +0.0020. RAG adds real signal; proceed to Phase 2 (GPT context judge).")
    else:
        print(f"-> base+context {inc_ctx:+.5f} <= +0.0020. Report-local RAG context features do NOT lift "
              f"quality past V18. The Clear/NotClear ceiling holds even with nearby-page context. Lock V18.")


if __name__ == "__main__":
    main()
