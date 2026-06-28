"""Report-local RAG — Phase 0 FEASIBILITY AUDIT (fully automatic; no manual test reading).
Uses the OFFICIAL pdf_url + page_number features to download the 49 unique ESG report
PDFs and extract page_number ±1 text per row. Reports download_success_rate,
page_extract_success_rate, context_empty_rate, avg_context_chars. GATE: if download or
extract success < 80%, STOP (do not proceed to Phase 1). Downloads to rag_quarantine/
(excluded from submission). Run: python -m esg.rag_phase0"""
import hashlib
import json
from pathlib import Path

import requests

QDIR = Path("rag_quarantine")
QDIR.mkdir(exist_ok=True)
FILES = {"train": "data/vpesg_4k_train_1000.json", "val": "data/vpesg4k_val_1000.json",
         "test": "data/vpesg4k_test_2000.json"}
HDRS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}


def lpath(url):
    return QDIR / (hashlib.md5(url.encode()).hexdigest() + ".pdf")


def download(url):
    p = lpath(url)
    if p.exists() and p.stat().st_size > 1000:
        return True
    try:
        r = requests.get(url, headers=HDRS, timeout=90, stream=True, verify=False)
        if r.status_code != 200:
            return False
        ct = r.headers.get("content-type", "").lower()
        data = r.content
        if len(data) < 1000 or (b"%PDF" not in data[:1024] and "pdf" not in ct):
            return False
        p.write_bytes(data)
        return True
    except Exception:
        return False


def main():
    import warnings
    warnings.filterwarnings("ignore")
    import fitz

    rows = []
    for split, f in FILES.items():
        for r in json.load(open(f, encoding="utf-8")):
            rows.append((split, r.get("id"), r.get("pdf_url"), r.get("page_number")))
    urls = sorted({u for _, _, u, _ in rows if u})
    print(f"unique report PDFs = {len(urls)} ; total rows = {len(rows)}")

    ok_dl = {}
    for i, u in enumerate(urls, 1):
        ok_dl[u] = download(u)
        if i % 10 == 0 or i == len(urls):
            print(f"  downloaded {i}/{len(urls)} (ok so far={sum(ok_dl.values())})", flush=True)
    dl_rate = sum(ok_dl.values()) / len(urls)
    print(f"\ndownload_success_rate = {dl_rate:.1%} ({sum(ok_dl.values())}/{len(urls)} PDFs)")

    # cache opened docs
    docs = {}
    for u, ok in ok_dl.items():
        if ok:
            try:
                docs[u] = fitz.open(lpath(u))
            except Exception:
                docs[u] = None

    n_extract_ok = n_empty = 0
    total_chars = 0
    n_applicable = 0
    for split, rid, u, pg in rows:
        if not u or not ok_dl.get(u) or docs.get(u) is None:
            continue
        try:
            P = int(str(pg).strip())
        except Exception:
            continue
        n_applicable += 1
        doc = docs[u]
        npages = doc.page_count
        idxs = [P - 2, P - 1, P]  # printed P±1 -> 0-based indices (no offset assumed)
        txt = ""
        for k in idxs:
            if 0 <= k < npages:
                try:
                    txt += doc.load_page(k).get_text()
                except Exception:
                    pass
        if txt.strip():
            n_extract_ok += 1
            total_chars += len(txt)
        else:
            n_empty += 1

    ex_rate = n_extract_ok / max(n_applicable, 1)
    empty_rate = n_empty / max(n_applicable, 1)
    avg_chars = total_chars / max(n_extract_ok, 1)
    print(f"page_extract_success_rate = {ex_rate:.1%} ({n_extract_ok}/{n_applicable} rows)")
    print(f"context_empty_rate = {empty_rate:.1%}")
    print(f"avg_context_chars = {avg_chars:.0f}")

    gate = min(dl_rate, ex_rate)
    print(f"\nPhase-0 gate = min(download {dl_rate:.1%}, extract {ex_rate:.1%}) = {gate:.1%}")
    if gate < 0.80:
        print("-> < 80%. STOP. Report-local RAG not feasible automatically; do not proceed to Phase 1.")
    else:
        print("-> >= 80%. Feasible. (NOTE: page-number<->PDF-index OFFSET accuracy is a Phase-1 risk "
              "to verify before trusting context features.)")


if __name__ == "__main__":
    main()
