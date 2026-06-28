"""Span-supervision FEASIBILITY (no GPU, no training, no submission). Quantifies how usable the
train/val `promise_string` / `evidence_string` fields are as token-level BIO supervision for a future
span-supervised hierarchical MTL residual (GPT priority #1). For each Yes row it splits the span on
the full-width pipe, strips markdown/numbering noise, and aligns each fragment to `data` via exact /
NFKC-normalized / fuzzy(longest-common-substring) matching. Reports alignment rate, char coverage,
fragment/noise stats and the BIO-usable row count. Output: runs/span_feasibility/report.json.
Run: python -m esg.check_span_supervision_feasibility"""
import json
import re
import unicodedata
from pathlib import Path

OUT = Path("runs/span_feasibility"); OUT.mkdir(parents=True, exist_ok=True)
FILES = ["data/vpesg_4k_train_1000.json", "data/vpesg4k_val_1000.json"]
PIPE = "｜"  # full-width pipe used to join multiple spans


def norm(t):
    t = unicodedata.normalize("NFKC", str(t))
    t = re.sub(r"\*+|^#+|\d+[\.\)、]", "", t)            # markdown / list numbering
    t = re.sub(r"\s+", "", t)
    t = re.sub(r"[，。、；：「」『』（）()\[\]【】,.!?;:\"'`~·…—\-_/\\|｜*]+", "", t)
    return t.lower()


def lcs_ratio(a, b):
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1); best = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1; best = max(best, cur[j])
        prev = cur
    return best / max(len(a), 1)


def analyze(rows, field, status_field):
    considered = exact = normd = fuzzy = bio_usable = 0
    pipes = frag_counts = 0
    cov = []
    for r in rows:
        if r.get(status_field) != "Yes":
            continue
        span = str(r.get(field, "")).strip()
        if not span:
            continue
        considered += 1
        data = str(r.get("data", "")); ndata = norm(data)
        frags = [f for f in span.split(PIPE) if norm(f) and len(norm(f)) >= 6]
        if PIPE in span:
            pipes += 1
        frag_counts += max(len(frags), 1)
        any_exact = any(f.strip() and f.strip() in data for f in span.split(PIPE))
        any_norm = any(norm(f) in ndata for f in frags)
        any_fuzzy = any(lcs_ratio(norm(f), ndata) >= 0.80 for f in frags) if frags else False
        if any_exact:
            exact += 1
        if any_norm:
            normd += 1
        if any_norm or any_fuzzy:
            fuzzy += 1; bio_usable += 1
            aligned = [norm(f) for f in frags if norm(f) in ndata or lcs_ratio(norm(f), ndata) >= 0.80]
            cov.append(min(sum(len(a) for a in aligned) / max(len(ndata), 1), 1.0))
    c = max(considered, 1)
    return {"yes_rows_with_span": considered,
            "align_exact": exact, "align_normalized": normd, "align_fuzzy_or_norm": fuzzy,
            "align_rate_exact": round(exact / c, 3), "align_rate_normalized": round(normd / c, 3),
            "align_rate_usable": round(fuzzy / c, 3), "bio_usable_rows": bio_usable,
            "rows_with_pipe": pipes, "avg_fragments": round(frag_counts / c, 2),
            "mean_span_char_coverage": round(sum(cov) / max(len(cov), 1), 3)}


def main():
    rows = []
    for f in FILES:
        rows += json.loads(Path(f).read_text(encoding="utf-8"))
    rep = {"labeled_rows": len(rows),
           "promise_span": analyze(rows, "promise_string", "promise_status"),
           "evidence_span": analyze(rows, "evidence_string", "evidence_status")}
    (OUT / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    p, e = rep["promise_span"], rep["evidence_span"]
    print(f"\nVERDICT: promise span usable on {p['align_rate_usable']:.0%} of Yes rows "
          f"({p['bio_usable_rows']} rows), evidence span usable on {e['align_rate_usable']:.0%} "
          f"({e['bio_usable_rows']} rows).")
    print("Span-MTL is worth building (post-deadline) if usable-rate >~60% on both; "
          "the span covers a focused sub-part of the paragraph (mean coverage < ~0.5 = genuinely localizing, not the whole text).")


if __name__ == "__main__":
    main()
