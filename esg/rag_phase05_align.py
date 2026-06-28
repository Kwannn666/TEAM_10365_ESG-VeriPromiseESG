"""Report-local RAG — Phase 0.5 PAGE-ALIGNMENT / GROUNDING check (no manual reading).
Non-empty extraction (Phase 0) is not enough — the context must be the RIGHT page. Each
row's `data` paragraph IS from the report, so we LOCATE it in the PDF by text search
(robust to the printed-page<->PDF-index offset) and measure: how often we can ground the
row to a true page, and the offset distribution. If grounding rate < 80%, RAG context is
unreliable -> do NOT proceed to Phase 1. Run: python -m esg.rag_phase05_align"""
import json
import re
import unicodedata
import warnings

from esg.rag_phase0 import FILES, lpath

warnings.filterwarnings("ignore")


def norm(t):
    t = unicodedata.normalize("NFKC", str(t))
    return re.sub(r"\s+", "", re.sub(r"[^\w一-鿿]", "", t)).lower()


def main():
    import fitz
    rows = []
    for split, f in FILES.items():
        for r in json.load(open(f, encoding="utf-8")):
            rows.append((split, r.get("id"), r.get("pdf_url"), r.get("page_number"), r.get("data", "")))
    # cache docs + per-page normalized text (lazy)
    pages_cache = {}

    def page_text(url, k):
        key = (url, k)
        if key in pages_cache:
            return pages_cache[key]
        try:
            d = fitz.open(lpath(url))
            txt = norm(d.load_page(k).get_text()) if 0 <= k < d.page_count else ""
        except Exception:
            txt = ""
        pages_cache[key] = txt
        return txt

    def npages(url):
        try:
            return fitz.open(lpath(url)).page_count
        except Exception:
            return 0

    n_app = n_found = 0
    offsets = []
    found_window = {1: 0, 3: 0, 5: 0, 10: 0}
    per_split = {}
    for split, rid, url, pg, data in rows:
        if not url or not lpath(url).exists():
            continue
        try:
            P = int(str(pg).strip())
        except Exception:
            continue
        key = norm(data)
        if len(key) < 20:
            continue
        probe = key[8:38]  # middle chunk, robust to paragraph spanning page breaks
        n_app += 1
        per_split.setdefault(split, [0, 0])
        per_split[split][1] += 1
        np_ = npages(url)
        guess = P - 1  # printed P -> 0-based index, no offset
        found = None
        for d in [0, -1, 1, -2, 2, -3, 3, 4, 5, -4, -5, 6, 7, 8, -6, -7, -8, 9, 10, -9, -10]:
            k = guess + d
            if 0 <= k < np_ and probe in page_text(url, k):
                found = k
                break
        if found is not None:
            n_found += 1
            per_split[split][0] += 1
            off = found - guess
            offsets.append(off)
            for w in found_window:
                if abs(off) <= w:
                    found_window[w] += 1

    rate = n_found / max(n_app, 1)
    print(f"grounding (data paragraph located in its report PDF):")
    print(f"  applicable rows = {n_app}")
    print(f"  grounded = {n_found}  -> grounding_rate = {rate:.1%}")
    for s, (g, t) in sorted(per_split.items()):
        print(f"    {s}: {g}/{t} = {g/max(t,1):.1%}")
    if offsets:
        import statistics
        print(f"  offset (true_pdf_index - (page_number-1)): "
              f"median={statistics.median(offsets)}, mode={statistics.mode(offsets)}, "
              f"min={min(offsets)}, max={max(offsets)}")
        for w in sorted(found_window):
            print(f"    within +-{w} pages: {found_window[w]}/{n_found} = {found_window[w]/n_found:.1%}")
    print()
    if rate < 0.80:
        print("-> grounding rate < 80%. page_number offset is inconsistent/unlocatable; RAG context "
              "would be noisy. Do NOT proceed to Phase 1 on page_number alone.")
    else:
        print("-> >= 80%. We can reliably ground rows to their true page via `data` text search; "
              "Phase 1 context = locate-by-data ±1 page (offset-robust). Proceed.")


if __name__ == "__main__":
    main()
