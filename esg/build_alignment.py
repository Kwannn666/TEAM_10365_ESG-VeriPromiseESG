"""Claim-Evidence Alignment features (retrieve-then-judge, NOT text-dump RAG).
For each row: ground its claim to the true report page, split page +-1 into evidence
units, E5-retrieve Top-5 units, compute rule-based alignment features (E5 sim, year/
numeric/percent alignment, KPI/baseline/target/assurance presence in the retrieved
units). Caches features to runs/align_feats.npz for the evidence/quality eval.
Run: python -m esg.build_alignment"""
import json
import re
import unicodedata
import warnings

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from esg.data_utils import RUNS_DIR, load_labeled, load_split
from esg.rag_phase0 import FILES, download, lpath

warnings.filterwarnings("ignore")
E5 = "intfloat/multilingual-e5-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
KPI = ["目標", "減少", "降低", "提高", "達成", "減量", "增加", "比率", "百分", "提升"]
ASSUR = ["查核", "查證", "驗證", "認證", "第三方", "ISO", "GRI", "SBTi", "TCFD", "稽核"]
BASE = ["基準年", "基準", "相較", "較.*年", "對比"]


def norm(t):
    return re.sub(r"\s+", "", re.sub(r"[^\w一-鿿]", "", unicodedata.normalize("NFKC", str(t)))).lower()


def get_e5():
    tok = AutoTokenizer.from_pretrained(E5)
    m = AutoModel.from_pretrained(E5, torch_dtype=torch.bfloat16).to(DEVICE).eval()
    return tok, m


@torch.no_grad()
def embed(tok, m, texts, prefix, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok([prefix + t for t in texts[i:i + bs]], padding=True, truncation=True,
                  max_length=256, return_tensors="pt").to(DEVICE)
        h = m(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        out.append(torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 768))


def years(s): return set(re.findall(r"20[2-5]\d", str(s)))
def nums(s): return set(re.findall(r"\d{2,}", str(s)))
def pcts(s): return bool(re.search(r"\d+(?:\.\d+)?\s*[%％]", str(s)))


def page_units(doc, P):
    import fitz
    txt = ""
    npg = doc.page_count
    for k in (P - 2, P - 1, P):  # printed P +-1 -> 0-based
        if 0 <= k < npg:
            try:
                txt += doc.load_page(k).get_text() + "\n"
            except Exception:
                pass
    units = [u.strip() for u in re.split(r"[\n。;；]", txt) if len(u.strip()) >= 8]
    return units[:60]


def main():
    import fitz
    rows = []
    for split, f in FILES.items():
        for r in json.load(open(f, encoding="utf-8")):
            rows.append((split, r.get("id"), r.get("pdf_url"), r.get("page_number"), r.get("data", "")))
    urls = sorted({u for _, _, u, _, _ in rows if u})
    print(f"rows={len(rows)} unique PDFs={len(urls)}; downloading...", flush=True)
    for i, u in enumerate(urls, 1):
        download(u)
        if i % 15 == 0:
            print(f"  dl {i}/{len(urls)}", flush=True)

    tok, m = get_e5()
    docs = {}
    feats = []; ids = []
    for n, (split, rid, u, pg, data) in enumerate(rows):
        ids.append(str(rid))
        F = np.zeros(11)
        if u and lpath(u).exists():
            if u not in docs:
                try: docs[u] = fitz.open(lpath(u))
                except Exception: docs[u] = None
            doc = docs[u]
            try: Pn = int(str(pg).strip())
            except Exception: Pn = None
            if doc is not None and Pn is not None:
                units = page_units(doc, Pn)
                if units:
                    ce = embed(tok, m, [data], "query: ")
                    ue = embed(tok, m, units, "passage: ")
                    sims = (ce @ ue.T)[0]
                    top = np.argsort(-sims)[:5]
                    tu = [units[i] for i in top]
                    tus = sims[top]
                    cy, cn = years(data), nums(data)
                    joined = " ".join(tu)
                    F[0] = float(tus.max()); F[1] = float(tus.mean())
                    F[2] = len(cy & set().union(*[years(x) for x in tu])) > 0 if cy else 0  # year align
                    F[3] = len(cn & set().union(*[nums(x) for x in tu])) > 0 if cn else 0   # numeric align
                    F[4] = pcts(data) and any(pcts(x) for x in tu)                          # pct align
                    F[5] = sum(w in joined for w in KPI)
                    F[6] = sum(w in joined for w in ASSUR)
                    F[7] = any(re.search(b, joined) for b in BASE)
                    F[8] = len(set().union(*[years(x) for x in tu]))  # target-year mentions in units
                    F[9] = len(re.findall(r"\d", joined)) / 100.0     # numeric density
                    F[10] = len(units)
        feats.append(F)
        if n % 400 == 0:
            print(f"  feat {n}/{len(rows)}", flush=True)
    feats = np.array(feats)
    np.savez(f"{RUNS_DIR}/align_feats.npz", ids=np.array(ids), feats=feats)
    print(f"saved align_feats.npz {feats.shape}; nonzero rows = {int((feats.any(1)).sum())}/{len(rows)}")


if __name__ == "__main__":
    main()
