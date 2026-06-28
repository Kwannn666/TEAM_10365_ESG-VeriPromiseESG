"""COLAB H200 — Robust mDeBERTa-v3 evidence-only model (Experiment A).
Self-contained. Upload `mdeberta_bundle.json` (from esg.export_mdeberta_bundle) next to this
script, then run. Outputs `mdeberta_evidence_out.npz` (oof_probs, test_probs, fold, ids,
screening summary, per-class F1, confusion) to download back to the repo for the LOCAL nested
blend + gates (esg/build_mdeberta_blend.py). Training ONLY; no submission is produced here.

Architecture: mDeBERTa-v3-base -> concat[CLS, mean-pool, max-pool] -> LayerNorm ->
  multi-sample dropout (5 heads, averaged logits) -> 3-class (Yes/No/N/A).
Losses: class-balanced CE  (+ SupCon w=0.05)  (+ FreeLB adv_steps=2)  per A0/A1/A2.
Cross-fit on the SAME seed42 folds as the V18 ensemble so OOF probs are blend-aligned.

  pip install -q -U transformers sentencepiece accelerate   # protobuf NOT needed (use_fast=False)
  python mdeberta_evidence_colab.py
"""
import contextlib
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

BACKBONE = "microsoft/mdeberta-v3-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAXLEN = 384
BS = 32                # micro-batch; effective_batch via grad accumulation
ACCUM = 2              # effective batch = BS*ACCUM = 64
ENC_LR = 3e-5          # was 1.2e-5: too low + LLRD froze the encoder -> majority-class collapse.
HEAD_LR = 1e-4         # diag: enc3e-5/head1e-4/LLRD0.9 reached val-F1 0.55 by epoch 2 (vs 0.27)
LLRD = 0.9
WD = 0.01
WARMUP = 0.06
EPOCHS = 3            # model peaks ~ep2; EPOCHS=3 + last-2-avg(ep2,ep3) avoids the all-majority ep1
N_MSD = 5             # multi-sample dropout heads
MSD_P = 0.2
SUPCON_W = 0.02      # lowered from 0.05: confirm complementarity first, don't over-reshape embeddings
SUPCON_T = 0.3        # temperature (the spec's "margin 0.5" is non-standard for SupCon; temp used)
FREELB_STEPS = 2
FREELB_LR = 1e-1
FREELB_MAXNORM = 0.3
TOPK_CKPT = 2        # average OOF/test over the LAST k epochs (NO val-label selection -> leak-free OOF)
SCREEN_FOLDS = 3
FULL_SEEDS = (42, 2026)
EV_CLASSES = ["Yes", "No", "N/A"]
USE_AMP = False   # DeBERTa-v3 COLLAPSES to majority-class under bf16/AMP -> train in fp32


def amp_ctx():
    return torch.autocast("cuda", dtype=torch.bfloat16) if USE_AMP else contextlib.nullcontext()


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class DS(Dataset):
    def __init__(self, texts, labels=None):
        self.texts = list(texts); self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        d = {"text": self.texts[i]}
        if self.labels is not None:
            d["label"] = int(self.labels[i])
        return d


def collate(tok):
    def f(batch):
        enc = tok([b["text"] for b in batch], truncation=True, max_length=MAXLEN,
                  padding=True, return_tensors="pt")
        if "label" in batch[0]:
            enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc
    return f


class MDebertaEvidence(nn.Module):
    def __init__(self, n_cls=3):
        super().__init__()
        self.enc = AutoModel.from_pretrained(BACKBONE)
        h = self.enc.config.hidden_size
        self.ln = nn.LayerNorm(3 * h)
        self.proj = nn.Linear(3 * h, 128)               # SupCon projection head
        self.drops = nn.ModuleList([nn.Dropout(MSD_P) for _ in range(N_MSD)])
        self.cls = nn.Linear(3 * h, n_cls)

    def pooled(self, last_hidden, mask):
        m = mask.unsqueeze(-1).float()
        cls = last_hidden[:, 0]
        mean = (last_hidden * m).sum(1) / m.sum(1).clamp(min=1)
        masked = last_hidden.masked_fill(m == 0, -1e4)
        mx = masked.max(1).values
        return self.ln(torch.cat([cls, mean, mx], -1))

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        kw = dict(attention_mask=attention_mask)   # ignore token_type_ids (mDeBERTa type_vocab=0)
        if inputs_embeds is not None:
            kw["inputs_embeds"] = inputs_embeds
        else:
            kw["input_ids"] = input_ids
        h = self.enc(**kw).last_hidden_state
        pooled = self.pooled(h, attention_mask)
        logits = torch.stack([self.cls(d(pooled)) for d in self.drops]).mean(0)  # MSD
        return logits, pooled


def cb_weights(labels, n_cls, beta=0.999):
    """Class-balanced weights (Cui et al. effective number)."""
    counts = np.bincount(labels, minlength=n_cls).astype(float)
    eff = 1.0 - np.power(beta, counts)
    w = (1.0 - beta) / np.maximum(eff, 1e-8)
    w = w / w.sum() * n_cls
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


def supcon_loss(feats, labels, temp=SUPCON_T):
    """Supervised contrastive loss over L2-normalized projected features (Khosla 2020)."""
    f = F.normalize(feats, dim=-1)
    sim = f @ f.t() / temp
    sim = sim - sim.max(1, keepdim=True).values.detach()
    n = f.size(0)
    self_mask = torch.eye(n, device=f.device).bool()
    lab = labels.view(-1, 1)
    pos = (lab == lab.t()) & ~self_mask
    exp = torch.exp(sim).masked_fill(self_mask, 0)
    log_prob = sim - torch.log(exp.sum(1, keepdim=True) + 1e-12)
    pos_cnt = pos.sum(1)
    valid = pos_cnt > 0
    if valid.sum() == 0:
        return torch.tensor(0.0, device=f.device)
    mean_log_prob_pos = (log_prob * pos).sum(1)[valid] / pos_cnt[valid]
    return -mean_log_prob_pos.mean()


def opt_groups(model, verbose=False):
    """LLRD: EVERY enc.* param defaults to a layer-decayed encoder LR (covers rel_embeddings,
    encoder.LayerNorm, conv, and any other backbone param GPT flagged); only the classification
    head (cls / ln / proj) gets HEAD_LR. Prevents backbone weights silently training at 3e-5."""
    no_decay = ["bias", "LayerNorm.weight", "ln.weight", "embeddings"]
    n_layers = model.enc.config.num_hidden_layers
    groups = []; n_enc = n_head = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("enc."):
            lr = ENC_LR * LLRD                              # default: top encoder-layer LR
            if name.startswith("enc.embeddings."):
                lr = ENC_LR * (LLRD ** (n_layers + 1))      # deepest
            else:
                for i in range(n_layers):
                    if name.startswith(f"enc.encoder.layer.{i}."):
                        lr = ENC_LR * (LLRD ** (n_layers - i)); break
            n_enc += 1
        else:
            lr = HEAD_LR; n_head += 1
        wd = 0.0 if any(nd in name for nd in no_decay) else WD
        groups.append({"params": [p], "lr": lr, "weight_decay": wd})
    if verbose:
        print(f"  opt_groups: {n_enc} encoder params @ LLRD-decayed ENC_LR, {n_head} head params @ {HEAD_LR}", flush=True)
    return groups


def train_fold(tr_texts, tr_y, va_texts, te_texts, cfg, seed):
    """Train one fold; return (oof_probs[va], test_probs) averaged over top-k epochs."""
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=False)  # slow tokenizer: sentencepiece only, no protobuf
    model = MDebertaEvidence().to(DEVICE)
    w = cb_weights(np.asarray(tr_y), 3)
    cw = w if cfg.get("class_balanced", True) else None   # B0 = plain CE (no class balancing)

    dl = DataLoader(DS(tr_texts, tr_y), batch_size=BS, shuffle=True, collate_fn=collate(tok))
    va_dl = DataLoader(DS(va_texts), batch_size=64, shuffle=False, collate_fn=collate(tok))
    te_dl = DataLoader(DS(te_texts), batch_size=64, shuffle=False, collate_fn=collate(tok))
    opt = torch.optim.AdamW(opt_groups(model, verbose=True))
    steps = math.ceil(len(dl) / ACCUM) * EPOCHS
    sched = get_cosine_schedule_with_warmup(opt, int(steps * WARMUP), steps)
    emb_layer = model.enc.get_input_embeddings()

    @torch.no_grad()
    def predict(dl_):
        model.eval(); out = []
        for batch in dl_:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            with amp_ctx():
                logits, _ = model(**batch)
            out.append(torch.softmax(logits.float(), -1).cpu().numpy())
        return np.concatenate(out)

    va_y_for_f1 = None  # we only have labels via tr; va is held-out (no labels passed) -> caller scores
    epoch_probs = []     # (val_macroF1_placeholder, va_probs, te_probs); val F1 computed by caller
    for ep in range(EPOCHS):
        model.train()
        opt.zero_grad()
        for step, batch in enumerate(dl):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop("labels")
            ids = batch["input_ids"]; mask = batch["attention_mask"]
            if cfg["freelb"]:
                embeds_init = emb_layer(ids)
                delta = torch.zeros_like(embeds_init).uniform_(-1e-2, 1e-2) * mask.unsqueeze(-1)
                for t in range(FREELB_STEPS):
                    delta.requires_grad_()
                    with amp_ctx():
                        logits, feats = model(inputs_embeds=embeds_init + delta, attention_mask=mask)
                        loss = F.cross_entropy(logits.float(), labels, weight=cw)
                        if cfg["supcon"]:
                            loss = loss + SUPCON_W * supcon_loss(model.proj(feats), labels)
                    (loss / FREELB_STEPS / ACCUM).backward()
                    if t + 1 == FREELB_STEPS:
                        break
                    g = delta.grad.detach()
                    dn = g.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    delta = (delta.detach() + FREELB_LR * g / dn)
                    dnorm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    delta = (delta * (FREELB_MAXNORM / dnorm).clamp(max=1.0)).detach()
                    embeds_init = emb_layer(ids)   # FreeLB: fresh embedding graph each adv step
            else:
                with amp_ctx():
                    logits, feats = model(input_ids=ids, attention_mask=mask)
                    loss = F.cross_entropy(logits.float(), labels, weight=cw)
                    if cfg["supcon"]:
                        loss = loss + SUPCON_W * supcon_loss(model.proj(feats), labels)
                (loss / ACCUM).backward()
            if (step + 1) % ACCUM == 0 or (step + 1) == len(dl):   # step on the tail batch too
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        epoch_probs.append((predict(va_dl), predict(te_dl)))
    return epoch_probs  # list per epoch of (va_probs, te_probs)


def run_cv(bundle, cfg, folds, seeds, label):
    lab = bundle["labeled"]; te = bundle["test"]
    texts = np.array(lab["text"], dtype=object); y = np.array(lab["label"]); fold = np.array(lab["fold"])
    n, nt = len(texts), len(te["text"])
    nseed = len(seeds)
    oof_seed = np.zeros((nseed, n, 3)); test_seed = np.zeros((nseed, nt, 3))
    for si, seed in enumerate(seeds):
        for f in folds:
            tr = fold != f; va = np.where(fold == f)[0]
            ep = train_fold(texts[tr].tolist(), y[tr], texts[va].tolist(), te["text"], cfg, seed + f)
            sel = ep[-TOPK_CKPT:]                         # FIXED last-k epochs (NO val-label selection -> leak-free)
            oof_seed[si, va] = np.mean([va_p for va_p, _ in sel], 0)
            test_seed[si] += np.mean([te_p for _, te_p in sel], 0) / len(folds)
            mf = f1_score(y[va], oof_seed[si, va].argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)
            print(f"  [{label}] seed{seed} fold{f}: last-{TOPK_CKPT}-avg val F1={mf:.4f} "
                  f"pred-dist={np.bincount(oof_seed[si, va].argmax(1), minlength=3).tolist()}", flush=True)
    oof = oof_seed.mean(0); test = test_seed.mean(0)
    macro = f1_score(y, oof.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)
    return oof, test, macro, oof_seed, test_seed


def main():
    t0 = time.time()
    bundle = json.load(open("mdeberta_bundle.json", encoding="utf-8"))
    y = np.array(bundle["labeled"]["label"])
    folds_arr = np.asarray(bundle["labeled"]["fold"])
    assert set(np.unique(y).tolist()) == {0, 1, 2}, f"unexpected labels {np.unique(y)}"
    assert set(np.unique(folds_arr).tolist()) == {0, 1, 2, 3, 4}, f"unexpected folds {np.unique(folds_arr)}"
    assert list(bundle["ev_classes"]) == EV_CLASSES, f"class-order mismatch {bundle['ev_classes']} vs {EV_CLASSES}"
    print(f"loaded: labeled={len(y)} test={len(bundle['test']['text'])} device={DEVICE}")
    print(f"label counts {np.bincount(y, minlength=3).tolist()} | fold counts {np.bincount(folds_arr, minlength=5).tolist()}")

    CONFIGS = {"B0": dict(class_balanced=False, supcon=False, freelb=False),   # plain CE baseline
               "A0": dict(class_balanced=True, supcon=False, freelb=False),
               "A1": dict(class_balanced=True, supcon=True, freelb=False)}
    # FreeLB (A2) deferred: 2x cost + instability risk at the higher LR; add only if A1 looks promising.

    # --- 3-fold screening ---
    screen = {}
    for name, cfg in CONFIGS.items():
        oof, _, macro, _, _ = run_cv(bundle, cfg, folds=list(range(SCREEN_FOLDS)), seeds=(42,), label=f"screen-{name}")
        scr_mask = np.isin(np.array(bundle["labeled"]["fold"]), list(range(SCREEN_FOLDS)))
        mf = f1_score(y[scr_mask], oof[scr_mask].argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)
        screen[name] = mf
        print(f"== screen {name}: 3-fold macro-F1 = {mf:.4f}", flush=True)
    best = max(screen, key=screen.get)
    print(f"== BEST config = {best} {screen}", flush=True)

    # --- full 5-fold x 2 seeds on the best config ---
    oof, test, macro, oof_seed, test_seed = run_cv(bundle, CONFIGS[best], folds=list(range(5)), seeds=FULL_SEEDS, label=f"full-{best}")
    cm = confusion_matrix(y, oof.argmax(1), labels=[0, 1, 2])
    perclass = f1_score(y, oof.argmax(1), labels=[0, 1, 2], average=None, zero_division=0)
    print(f"\n=== FULL {best}: OOF macro-F1(3cls) = {macro:.4f} ===")
    print(f"per-class F1 {dict(zip(EV_CLASSES, [round(float(x),4) for x in perclass]))}")
    print(f"confusion (rows=gold {EV_CLASSES}):\n{cm}")

    np.savez("mdeberta_evidence_out.npz",
             ids=np.array(bundle["labeled"]["id"]), test_ids=np.array(bundle["test"]["id"]),
             fold=np.array(bundle["labeled"]["fold"]), oof_probs=oof, test_probs=test,
             oof_by_seed=oof_seed, test_by_seed=test_seed, seeds=np.array(FULL_SEEDS),
             best_config=best, screen=json.dumps(screen), macro3=macro,
             perclass=perclass, confusion=cm, ev_classes=np.array(EV_CLASSES))
    print(f"\nwrote mdeberta_evidence_out.npz | total {time.time()-t0:.0f}s")
    print("Download this file back to the repo and run: python -m esg.build_mdeberta_blend")


if __name__ == "__main__":
    main()
