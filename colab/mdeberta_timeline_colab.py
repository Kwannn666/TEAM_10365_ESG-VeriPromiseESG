"""COLAB H100 — mDeBERTa Timeline model with ORDINAL (CORAL) head + structured time features.
Tier-2 lever: EDA showed timeline has the highest cross-model decorrelation (39%) and an unused
ordinal structure (already<within2<between<more). Reuses the evidence script's encoder/pooling/LR
(import mdeberta_evidence_colab as M) and the SAME seed42 folds. Trains on ACTIVE rows (label 0-3);
N/A is applied later by the promise gate. Screens a softmax head vs a CORAL ordinal head, both
class-balanced, then runs the best 5fold x 2seed. Outputs 4-class timeline OOF/test probs.
  Needs mdeberta_evidence_colab.py + timeline_bundle.json uploaded.
  pip install -q -U transformers sentencepiece accelerate ; python mdeberta_timeline_colab.py
"""
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

import mdeberta_evidence_colab as M   # reuse set_seed, amp_ctx, opt_groups, cb_weights, BACKBONE, DEVICE, LR consts

TL = ["already", "within_2_years", "between_2_and_5_years", "more_than_5_years"]
EPOCHS, TOPK, BS, ACCUM, MAXLEN = 3, 2, 32, 2, 384
SEEDS = (42, 2026)


class TLDS(Dataset):
    def __init__(self, texts, tfeats, labels=None):
        self.texts, self.tf, self.labels = list(texts), tfeats, labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        d = {"text": self.texts[i], "tfeat": self.tf[i]}
        if self.labels is not None:
            d["label"] = int(self.labels[i])
        return d


def collate(tok):
    def f(batch):
        enc = tok([b["text"] for b in batch], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        enc["tfeat"] = torch.tensor([b["tfeat"] for b in batch], dtype=torch.float32)
        if "label" in batch[0]:
            enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc
    return f


class TimelineModel(nn.Module):
    def __init__(self, n_tfeat=8, head="softmax"):
        super().__init__()
        self.enc = AutoModel.from_pretrained(M.BACKBONE)
        h = self.enc.config.hidden_size
        self.ln = nn.LayerNorm(3 * h)
        self.drops = nn.ModuleList([nn.Dropout(0.2) for _ in range(5)])
        self.head = head
        d = 3 * h + n_tfeat
        if head == "softmax":
            self.cls = nn.Linear(d, 4)
        else:                                   # CORAL: shared weight + K-1 ordered biases
            self.coral_w = nn.Linear(d, 1, bias=False)
            self.coral_b = nn.Parameter(torch.zeros(3))

    def pooled(self, hs, mask):
        m = mask.unsqueeze(-1).float()
        cls = hs[:, 0]; mean = (hs * m).sum(1) / m.sum(1).clamp(min=1)
        mx = hs.masked_fill(m == 0, -1e4).max(1).values
        return self.ln(torch.cat([cls, mean, mx], -1))

    def forward(self, input_ids=None, attention_mask=None, tfeat=None, **kw):
        hs = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        x = torch.cat([self.pooled(hs, attention_mask), tfeat], -1)
        if self.head == "softmax":
            return torch.stack([self.cls(d(x)) for d in self.drops]).mean(0)   # (B,4)
        z = torch.stack([self.coral_w(d(x)) for d in self.drops]).mean(0)      # (B,1)
        return z + self.coral_b                                                # (B,3) cumulative logits


def coral_targets(labels):
    return (labels.unsqueeze(1) > torch.arange(3, device=labels.device)).float()  # (B,3)


def coral_probs(logits):
    cum = torch.sigmoid(logits)                                                # P(>0),P(>1),P(>2)
    p = torch.stack([1 - cum[:, 0], cum[:, 0] - cum[:, 1], cum[:, 1] - cum[:, 2], cum[:, 2]], 1)
    p = p.clamp(min=1e-6)
    return p / p.sum(1, keepdim=True)


def loss_fn(logits, labels, cw, head):
    if head == "softmax":
        return F.cross_entropy(logits.float(), labels, weight=cw)
    bce = F.binary_cross_entropy_with_logits(logits.float(), coral_targets(labels), reduction="none").mean(1)
    if cw is not None:
        w = cw[labels]; return (bce * w).sum() / w.sum()
    return bce.mean()


def probs_of(logits, head):
    return torch.softmax(logits.float(), -1) if head == "softmax" else coral_probs(logits.float())


def train_fold(tr, va_all, te, cfg, seed):
    M.set_seed(seed)
    tok = AutoTokenizer.from_pretrained(M.BACKBONE, use_fast=False)
    model = TimelineModel(head=cfg["head"]).to(M.DEVICE)
    cw = M.cb_weights(np.asarray(tr["y"]), 4) if cfg["class_balanced"] else None
    dl = DataLoader(TLDS(tr["text"], tr["tf"], tr["y"]), batch_size=BS, shuffle=True, collate_fn=collate(tok))
    opt = torch.optim.AdamW(M.opt_groups(model))
    steps = math.ceil(len(dl) / ACCUM) * EPOCHS
    sched = get_cosine_schedule_with_warmup(opt, int(steps * 0.06), steps)

    @torch.no_grad()
    def predict(texts, tf):
        model.eval(); out = []
        pdl = DataLoader(TLDS(texts, tf), batch_size=64, shuffle=False, collate_fn=collate(tok))
        for b in pdl:
            b = {k: v.to(M.DEVICE) for k, v in b.items()}
            with M.amp_ctx():
                lg = model(**b)
            out.append(probs_of(lg, cfg["head"]).cpu().numpy())
        return np.concatenate(out)

    ep_out = []
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        for step, b in enumerate(dl):
            b = {k: v.to(M.DEVICE) for k, v in b.items()}; labels = b.pop("labels")
            with M.amp_ctx():
                lg = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], tfeat=b["tfeat"])
                loss = loss_fn(lg, labels, cw, cfg["head"])
            (loss / ACCUM).backward()
            if (step + 1) % ACCUM == 0 or (step + 1) == len(dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        ep_out.append((predict(va_all["text"], va_all["tf"]), predict(te["text"], te["tf"])))
    return ep_out


def run_cv(B, cfg, folds, seeds, label):
    lab, te = B["labeled"], B["test"]
    text = np.array(lab["text"], dtype=object); y = np.array(lab["label"]); fold = np.array(lab["fold"])
    tf = np.array(lab["tfeat"], dtype=np.float32)
    n, nt = len(text), len(te["text"]); ns = len(seeds)
    oof_s = np.zeros((ns, n, 4)); te_s = np.zeros((ns, nt, 4))
    for si, seed in enumerate(seeds):
        for f in folds:
            tr_m = (fold != f) & (y >= 0); va = np.where(fold == f)[0]
            tr = {"text": text[tr_m].tolist(), "tf": tf[tr_m], "y": y[tr_m]}
            va_all = {"text": text[va].tolist(), "tf": tf[va]}
            ep = train_fold(tr, va_all, {"text": te["text"], "tf": np.array(te["tfeat"], np.float32)}, cfg, seed + f)
            sel = ep[-TOPK:]
            oof_s[si, va] = np.mean([v for v, _ in sel], 0)
            te_s[si] += np.mean([t for _, t in sel], 0) / len(folds)
            act = va[y[va] >= 0]
            mf = f1_score(y[act], oof_s[si, act].argmax(1), labels=[0, 1, 2, 3], average="macro", zero_division=0)
            print(f"  [{label}] seed{seed} fold{f}: active val-F1={mf:.4f} pred-dist={np.bincount(oof_s[si,act].argmax(1),minlength=4).tolist()}", flush=True)
    oof = oof_s.mean(0); test = te_s.mean(0)
    act = y >= 0
    macro = f1_score(y[act], oof[act].argmax(1), labels=[0, 1, 2, 3], average="macro", zero_division=0)
    return oof, test, macro, oof_s, te_s


def main():
    t0 = time.time()
    B = json.load(open("timeline_bundle.json", encoding="utf-8"))
    y = np.array(B["labeled"]["label"]); fold = np.array(B["labeled"]["fold"])
    assert list(B["tl_classes"]) == TL
    print(f"loaded: active={(y>=0).sum()} N/A={(y<0).sum()} | active dist={np.bincount(y[y>=0],minlength=4).tolist()} {TL}")

    CONFIGS = {"T_soft": dict(head="softmax", class_balanced=True),
               "T_coral": dict(head="coral", class_balanced=True)}
    screen = {}
    for name, cfg in CONFIGS.items():
        oof, _, macro, _, _ = run_cv(B, cfg, list(range(3)), (42,), f"screen-{name}")
        m = np.isin(fold, [0, 1, 2]) & (y >= 0)
        mf = f1_score(y[m], oof[m].argmax(1), labels=[0, 1, 2, 3], average="macro", zero_division=0)
        screen[name] = mf; print(f"== screen {name}: 3-fold active macro-F1 = {mf:.4f}", flush=True)
    best = max(screen, key=screen.get); print(f"== BEST = {best} {screen}", flush=True)

    oof, test, macro, oof_s, te_s = run_cv(B, CONFIGS[best], list(range(5)), SEEDS, f"full-{best}")
    act = y >= 0
    cm = confusion_matrix(y[act], oof[act].argmax(1), labels=[0, 1, 2, 3])
    print(f"\n=== FULL {best}: active OOF macro-F1(4cls) = {macro:.4f} ===\nconfusion (rows=gold {TL}):\n{cm}")
    np.savez("mdeberta_timeline_out.npz",
             ids=np.array(B["labeled"]["id"]), test_ids=np.array(B["test"]["id"]), fold=fold,
             oof_probs=oof, test_probs=test, oof_by_seed=oof_s, test_by_seed=te_s, seeds=np.array(SEEDS),
             best_config=best, macro4=macro, tl_classes=np.array(TL))
    print(f"wrote mdeberta_timeline_out.npz | total {time.time()-t0:.0f}s")
    print("Download to runs/ and run: python -m esg.build_timeline_blend")


if __name__ == "__main__":
    main()
