"""Span-MTL single-fold SCREEN (feasibility ONLY, NOT a submission). MacBERT shared encoder with
promise + evidence classification heads, optionally + promise/evidence BIO span heads. Trains the
span-MTL model AND an IDENTICAL control (no span loss) on the SAME held-out split, so any difference
is attributable to span supervision rather than seed/holdout luck. Reports held-out promise/evidence
macro-F1 for both + the delta. Group-split by ticker (no company leakage). Uses train+val (2000 rows);
promise_string/evidence_string -> BIO via tokenizer offset_mapping (span loss only on aligned rows).
Decision: span-MTL Evidence-F1 >= control + 0.01 AND Promise not down AND span loss converges -> worth
a full 5-fold post-deadline. Run: python -m esg.span_mtl_screen   (Colab: upload the 2 json files)."""
import json
import re
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

MODEL = "hfl/chinese-macbert-base"
FILES = ["data/vpesg_4k_train_1000.json", "data/vpesg4k_val_1000.json"]
MAXLEN, BS, EPOCHS, LR, SPAN_LAMBDA, SEED = 384, 16, 2, 2e-5, 0.3, 42
PROMISE, EV = ["No", "Yes"], ["Yes", "No", "N/A"]
PIPE = "｜"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def bio(data, span, offsets):
    n = len(offsets)
    if not str(span).strip():
        return [-100] * n
    labels = [0 if cs != ce else -100 for cs, ce in offsets]
    found = False
    for frag in [f.strip() for f in str(span).split(PIPE) if len(f.strip()) >= 4]:
        pos = data.find(frag)
        if pos < 0:
            continue
        found = True; s, e = pos, pos + len(frag); first = True
        for ti, (cs, ce) in enumerate(offsets):
            if cs == ce:
                continue
            if cs < e and ce > s:
                labels[ti] = 1 if first else 2; first = False
    return labels if found else [-100] * n


class DS(Dataset):
    def __init__(self, rows, tok):
        self.x = []
        for r in rows:
            data = str(r.get("data", ""))
            enc = tok(data, truncation=True, max_length=MAXLEN, return_offsets_mapping=True)
            off = enc["offset_mapping"]
            pb = bio(data, r.get("promise_string", ""), off) if r.get("promise_status") == "Yes" else [-100] * len(off)
            eb = bio(data, r.get("evidence_string", ""), off) if r.get("evidence_status") == "Yes" else [-100] * len(off)
            self.x.append({"ids": enc["input_ids"], "mask": enc["attention_mask"],
                           "pl": PROMISE.index(r.get("promise_status", "No")) if r.get("promise_status") in PROMISE else 0,
                           "el": EV.index(r.get("evidence_status")) if r.get("evidence_status") in EV else 2,
                           "pb": pb, "eb": eb})

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


def collate(b):
    m = max(len(x["ids"]) for x in b)
    def pad(k, v):
        return torch.tensor([x[k] + [v] * (m - len(x[k])) for x in b])
    return {"ids": pad("ids", 0), "mask": pad("mask", 0), "pb": pad("pb", -100), "eb": pad("eb", -100),
            "pl": torch.tensor([x["pl"] for x in b]), "el": torch.tensor([x["el"] for x in b])}


class SpanMTL(torch.nn.Module):
    def __init__(self, use_span):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL)
        h = self.enc.config.hidden_size
        self.drop = torch.nn.Dropout(0.1)
        self.cls_p = torch.nn.Linear(h, 2); self.cls_e = torch.nn.Linear(h, 3)
        self.use_span = use_span
        if use_span:
            self.span_p = torch.nn.Linear(h, 3); self.span_e = torch.nn.Linear(h, 3)

    def forward(self, ids, mask):
        out = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = self.drop(out[:, 0])
        lp, le = self.cls_p(pooled), self.cls_e(pooled)
        if self.use_span:
            return lp, le, self.span_p(out), self.span_e(out)
        return lp, le, None, None


def run(train_rows, val_rows, tok, use_span):
    set_seed(SEED)
    model = SpanMTL(use_span).to(DEV)
    dl = DataLoader(DS(train_rows, tok), batch_size=BS, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = len(dl) * EPOCHS
    sch = get_cosine_schedule_with_warmup(opt, int(steps * 0.06), steps)
    span_hist = []
    for ep in range(EPOCHS):
        model.train()
        for b in dl:
            b = {k: v.to(DEV) for k, v in b.items()}
            lp, le, sp, se = model(b["ids"], b["mask"])
            loss = F.cross_entropy(lp, b["pl"]) + F.cross_entropy(le, b["el"])
            if use_span:
                ls = F.cross_entropy(sp.reshape(-1, 3), b["pb"].reshape(-1), ignore_index=-100) \
                    + F.cross_entropy(se.reshape(-1, 3), b["eb"].reshape(-1), ignore_index=-100)
                loss = loss + SPAN_LAMBDA * ls
                span_hist.append(float(ls))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
    # eval
    model.eval()
    vdl = DataLoader(DS(val_rows, tok), batch_size=32, shuffle=False, collate_fn=collate)
    pp, pe, gp, ge = [], [], [], []
    with torch.no_grad():
        for b in vdl:
            bb = {k: v.to(DEV) for k, v in b.items()}
            lp, le, _, _ = model(bb["ids"], bb["mask"])
            pp += lp.argmax(1).cpu().tolist(); pe += le.argmax(1).cpu().tolist()
            gp += b["pl"].tolist(); ge += b["el"].tolist()
    f_p = f1_score(gp, pp, labels=[0, 1], average="macro", zero_division=0)
    f_e = f1_score(ge, pe, labels=[0, 1, 2], average="macro", zero_division=0)
    del model; torch.cuda.empty_cache()
    return f_p, f_e, (np.mean(span_hist[:20]) if span_hist else 0, np.mean(span_hist[-20:]) if span_hist else 0)


def _find(name):
    import os
    for p in [f"data/{name}", name, f"/content/{name}", f"/content/data/{name}"]:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name} not found — upload it (Colab: to /content/)")


def main():
    rows = []
    for nm in ["vpesg_4k_train_1000.json", "vpesg4k_val_1000.json"]:
        rows += json.load(open(_find(nm), encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL)
    # group split by ticker (hold out ~20% of companies)
    tick = sorted({str(r.get("ticker", r.get("company", i))) for i, r in enumerate(rows)})
    rng = np.random.RandomState(SEED); rng.shuffle(tick)
    held = set(tick[: max(1, len(tick) // 5)])
    train_rows = [r for r in rows if str(r.get("ticker", r.get("company"))) not in held]
    val_rows = [r for r in rows if str(r.get("ticker", r.get("company"))) in held]
    aligned_p = sum(1 for r in train_rows if r.get("promise_status") == "Yes" and any(
        f.strip() and f.strip() in str(r.get("data", "")) for f in str(r.get("promise_string", "")).split(PIPE)))
    aligned_e = sum(1 for r in train_rows if r.get("evidence_status") == "Yes" and any(
        f.strip() and f.strip() in str(r.get("data", "")) for f in str(r.get("evidence_string", "")).split(PIPE)))
    print(f"device={DEV} | train={len(train_rows)} held-out={len(val_rows)} (group-split by ticker)")
    print(f"span-aligned train rows: promise={aligned_p} evidence={aligned_e}", flush=True)

    print("\n=== CONTROL (no span loss) ===", flush=True)
    cp, ce, _ = run(train_rows, val_rows, tok, use_span=False)
    print(f"control held-out: promise-F1={cp:.4f} evidence-F1={ce:.4f}", flush=True)

    print("\n=== SPAN-MTL (+ BIO span loss) ===", flush=True)
    sp, se, sh = run(train_rows, val_rows, tok, use_span=True)
    print(f"span-MTL held-out: promise-F1={sp:.4f} evidence-F1={se:.4f} | span loss {sh[0]:.3f}->{sh[1]:.3f}", flush=True)

    print("\n================ SCREEN RESULT ================")
    print(f"Promise  : control {cp:.4f} -> span-MTL {sp:.4f}  (Δ {sp-cp:+.4f})")
    print(f"Evidence : control {ce:.4f} -> span-MTL {se:.4f}  (Δ {se-ce:+.4f})")
    span_ok = sh[1] < sh[0] * 0.9
    verdict = (se - ce) >= 0.01 and (sp - cp) >= -0.005 and span_ok
    print(f"span loss converged: {span_ok} ({sh[0]:.3f}->{sh[1]:.3f})")
    print(f"-> {'PROMISING: Evidence +>=0.01, promise not down, span converges -> worth full 5-fold (post-deadline).' if verdict else 'NOT a clear win on this fold -> span-MTL not worth rushing; document as report feasibility result.'}")
    print("NOTE: single-fold screen — NOT a submission candidate (no cross-fold stability / no nested blend / no private-transfer check).")


if __name__ == "__main__":
    main()
