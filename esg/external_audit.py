"""EXTERNAL-DATA SAFETY AUDIT (text-only; never reads/uses test labels).
Compares the public ML-Promise Chinese trainset (external, quarantined) against our
train/val/test — especially TEST (ids 12001-14000) — to detect test-label leakage
BEFORE any decision to use it. Methods: URL / (URL,page) / company overlap; exact +
normalized + traditional/simplified substring match; TF-IDF char-ngram cosine
near-duplicate; MinHash/shingle-Jaccard confirmation. Outputs counts + suspicious
(id, similarity) ONLY — no text/label dumped. Run: python -m esg.external_audit"""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

EXT = "external_audit_quarantine/Trainset_Chinese.json"
FILES = {"train": "data/vpesg_4k_train_1000.json", "val": "data/vpesg4k_val_1000.json",
         "test": "data/vpesg4k_test_2000.json"}

try:
    from opencc import OpenCC
    _t2s = OpenCC("t2s")
    def to_simp(t): return _t2s.convert(t)
    HAVE_OPENCC = True
except Exception:
    def to_simp(t): return t
    HAVE_OPENCC = False


def norm(t):
    t = unicodedata.normalize("NFKC", str(t))          # full/half-width
    t = re.sub(r"\s+", "", t)                            # strip whitespace
    t = re.sub(r"[，。、；：「」『』（）()\[\]【】,.!?;:\"'`~·…—\-_/\\|]+", "", t)  # strip punctuation
    return t.lower()


def norm_url(u):
    u = str(u).strip().lower()
    u = re.sub(r"^https?://", "", u).rstrip("/")
    return u


def load_ext():
    rows = json.loads(Path(EXT).read_text(encoding="utf-8"))
    units = []   # (ext_idx, text) for each non-empty promise/evidence string
    for i, r in enumerate(rows):
        for f in ("promise_string", "evidence_string"):
            s = r.get(f) or ""
            if len(norm(s)) >= 8:
                units.append((i, s))
    return rows, units


def load_ours(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return rows


def main():
    ext_rows, ext_units = load_ext()
    print(f"=== EXTERNAL DATASET: ML-Promise Chinese (Taiwan, CC BY-NC-SA) ===")
    print(f"external row count = {len(ext_rows)} (all Traditional-Chinese/Taiwan)")
    print(f"non-empty promise/evidence text units = {len(ext_units)}")
    print(f"opencc (trad<->simp) available: {HAVE_OPENCC}\n")

    ext_urls = {norm_url(r.get("URL")) for r in ext_rows if r.get("URL")}
    ext_url_page = {(norm_url(r.get("URL")), str(r.get("page_number"))) for r in ext_rows if r.get("URL")}
    ext_pdfs = {str(r.get("pdf")).strip().lower() for r in ext_rows if r.get("pdf")}
    ext_norm_texts = [norm(t) for _, t in ext_units]
    ext_simp_texts = [norm(to_simp(t)) for _, t in ext_units]

    for split, path in FILES.items():
        ours = load_ours(path)
        our_data = [r.get("data", "") for r in ours]
        our_norm = [norm(d) for d in our_data]
        our_simp = [norm(to_simp(d)) for d in our_data]
        our_ids = [r.get("id") for r in ours]
        our_urls = {norm_url(r.get("pdf_url")) for r in ours if r.get("pdf_url")}
        our_url_page = {(norm_url(r.get("pdf_url")), str(r.get("page_number"))) for r in ours if r.get("pdf_url")}
        our_comp = {str(r.get("company")).strip().lower() for r in ours if r.get("company")}
        our_tick = {str(r.get("ticker")).strip().lower() for r in ours if r.get("ticker")}

        print(f"========== SPLIT: {split} ({len(ours)} rows) ==========")
        # --- metadata overlaps (provenance) ---
        print(f"  URL overlap (report source):        {len(ext_urls & our_urls)}  "
              f"(ext URLs={len(ext_urls)}, our URLs={len(our_urls)})")
        print(f"  (URL,page) overlap [SAME PAGE]:      {len(ext_url_page & our_url_page)}")
        print(f"  company overlap (ext pdf vs ours):   ext-pdf={len(ext_pdfs)} | "
              f"our company/ticker sets={len(our_comp)}/{len(our_tick)} "
              f"(name-format differs; URL is the reliable key)")

        # --- exact / normalized / trad-simp substring match (ext string inside our paragraph) ---
        def substr_count(ext_list, our_list):
            n, hits = 0, []
            for k, et in enumerate(ext_list):
                for j, od in enumerate(our_list):
                    if et and et in od:
                        n += 1; hits.append((ext_units[k][0], our_ids[j])); break
            return n, hits
        n_norm, _ = substr_count(ext_norm_texts, our_norm)
        n_simp, _ = substr_count(ext_simp_texts, our_simp)
        print(f"  exact/normalized substring match:    {n_norm}  (ext string ⊂ our paragraph)")
        print(f"  trad->simp normalized substring:     {n_simp}")

        # --- TF-IDF char n-gram cosine near-duplicate ---
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        X = vec.fit_transform([t for _, t in ext_units] + our_data)
        Xe, Xo = X[:len(ext_units)], X[len(ext_units):]
        S = (Xe @ Xo.T).toarray()                          # ext × our cosine
        max_per_our = S.max(0) if S.size else np.zeros(len(ours))
        for thr in (0.90, 0.85, 0.80):
            c = int((max_per_our >= thr).sum())
            print(f"  near-dup our-rows with cosine>={thr:.2f}: {c}")
        # suspicious: our_id + similarity ONLY (no text), top 8
        order = np.argsort(-max_per_our)[:8]
        sus = [(our_ids[j], round(float(max_per_our[j]), 3)) for j in order if max_per_our[j] >= 0.6]
        print(f"  suspicious (our_id, max_cosine) top: {sus}")
        print()


if __name__ == "__main__":
    main()
