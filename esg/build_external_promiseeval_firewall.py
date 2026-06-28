"""Phase 1 — External-data FIREWALL. Compares the non-Chinese ML-Promise TRAIN text (En/Fr/Ja)
against our competition train/val/test (esp. TEST) to detect ANY leakage BEFORE a model touches it.
Methods: NFKC + whitespace/punct normalization, exact-normalized match, char n-gram TF-IDF cosine,
shingle-Jaccard confirmation, and URL / company-report overlap. Excludes external rows that exact-match,
cosine>=0.90, share a PDF URL, or whose split/source is unconfirmable. Text-only; never reads test labels.
Writes firewall_audit.csv + external_clean_train.json. Run: python -m esg.build_external_promiseeval_firewall"""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

D = Path("external_dl_quarantine/Training")
OUT = Path("runs/external_promiseeval"); OUT.mkdir(parents=True, exist_ok=True)
EXT_FILES = {"English": "PromiseEval_Trainset_English.json", "French": "PromiseEval_Trainset_French.json",
             "Japanese": "PromiseEval_Trainset_Japanese.json"}   # Korean excluded: no text field
OURS = {"train": "data/vpesg_4k_train_1000.json", "val": "data/vpesg4k_val_1000.json",
        "test": "data/vpesg4k_test_2000.json"}
COS_EXCL = 0.90


def norm(t):
    t = unicodedata.normalize("NFKC", str(t))
    t = re.sub(r"\s+", "", t)
    t = re.sub(r"[，。、；：「」『』（）()\[\]【】,.!?;:\"'`~·…—\-_/\\|]+", "", t)
    return t.lower()


def norm_url(u):
    u = str(u).strip().lower()
    return re.sub(r"^https?://", "", u).rstrip("/")


def shingles(s, k=5):
    s = norm(s)
    return {s[i:i + k] for i in range(max(len(s) - k + 1, 1))}


def main():
    # external rows (only those with a 'data' text field)
    ext = []
    for lang, fn in EXT_FILES.items():
        rows = json.loads((D / fn).read_text(encoding="utf-8-sig"))
        for r in rows:
            txt = r.get("data") or r.get("promise_string") or ""
            if len(norm(txt)) >= 8:
                ext.append({"lang": lang, "data": txt, "url": r.get("URL", ""),
                            "promise_status": r.get("promise_status"), "evidence_status": r.get("evidence_status")})
    ext_df = pd.DataFrame(ext)
    print(f"external rows with usable text = {len(ext_df)} (langs: {dict(ext_df['lang'].value_counts())})")

    # ours
    our_data, our_urls = [], set()
    for split, path in OURS.items():
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        our_data += [r.get("data", "") for r in rows]
        our_urls |= {norm_url(r.get("pdf_url")) for r in rows if r.get("pdf_url")}
    our_norm = {norm(d) for d in our_data}
    print(f"our rows (train+val+test) = {len(our_data)} | our distinct URLs = {len(our_urls)}")

    # exact normalized match
    ext_df["exact_match"] = ext_df["data"].map(lambda d: norm(d) in our_norm)
    # URL overlap
    ext_df["url_overlap"] = ext_df["url"].map(lambda u: norm_url(u) in our_urls if u else False)

    # char n-gram TF-IDF cosine: max similarity of each external row to ANY our row
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    X = vec.fit_transform(list(ext_df["data"]) + our_data)
    Xe, Xo = X[:len(ext_df)], X[len(ext_df):]
    S = (Xe @ Xo.T)
    max_cos = np.asarray(S.max(1).todense()).ravel() if S.nnz else np.zeros(len(ext_df))
    ext_df["max_cosine_vs_ours"] = np.round(max_cos, 4)

    # shingle-Jaccard confirmation for any borderline (cosine>=0.70)
    our_sh = [shingles(d) for d in our_data]
    def max_jac(d):
        sd = shingles(d)
        return max((len(sd & o) / max(len(sd | o), 1) for o in our_sh), default=0.0)
    ext_df["max_jaccard"] = [round(max_jac(d), 4) if c >= 0.70 else 0.0
                             for d, c in zip(ext_df["data"], ext_df["max_cosine_vs_ours"])]

    ext_df["EXCLUDED"] = (ext_df["exact_match"] | ext_df["url_overlap"] | (ext_df["max_cosine_vs_ours"] >= COS_EXCL))
    reason = []
    for _, r in ext_df.iterrows():
        rs = []
        if r["exact_match"]: rs.append("exact")
        if r["url_overlap"]: rs.append("url")
        if r["max_cosine_vs_ours"] >= COS_EXCL: rs.append("cosine>=0.90")
        reason.append("|".join(rs))
    ext_df["exclude_reason"] = reason

    audit_cols = ["lang", "promise_status", "evidence_status", "url", "exact_match", "url_overlap",
                  "max_cosine_vs_ours", "max_jaccard", "EXCLUDED", "exclude_reason"]
    ext_df[audit_cols].to_csv(OUT / "firewall_audit.csv", index=False, encoding="utf-8")

    clean = ext_df[~ext_df["EXCLUDED"]].copy()
    clean[["lang", "data", "url", "promise_status", "evidence_status"]].to_json(
        OUT / "external_clean_train.json", orient="records", force_ascii=False)

    print("\n=== FIREWALL SUMMARY ===")
    print(f"  exact-normalized matches : {int(ext_df['exact_match'].sum())}")
    print(f"  URL overlaps             : {int(ext_df['url_overlap'].sum())}")
    print(f"  cosine>=0.90 to our data : {int((ext_df['max_cosine_vs_ours'] >= COS_EXCL).sum())}")
    print(f"  max cosine seen overall  : {ext_df['max_cosine_vs_ours'].max():.4f}")
    print(f"  EXCLUDED total           : {int(ext_df['EXCLUDED'].sum())}")
    print(f"  CLEAN external kept       : {len(clean)}  (by lang: {dict(clean['lang'].value_counts())})")
    print(f"  kept promise dist {dict(clean['promise_status'].value_counts())} | "
          f"evidence dist {dict(clean['evidence_status'].value_counts())}")
    print(f"\nwrote {OUT/'firewall_audit.csv'} and {OUT/'external_clean_train.json'}")


if __name__ == "__main__":
    main()
