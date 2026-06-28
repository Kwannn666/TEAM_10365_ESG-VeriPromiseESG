"""COLAB H100 — diagnose the majority-class collapse (runs on H100, NOT your local machine).
Needs mdeberta_evidence_colab.py + mdeberta_bundle.json already uploaded. Trains plain-CE on a
real fold for 3 epochs under 3 LR configs, printing per-epoch LOSS + val pred-dist + pooled std.
  loss FLAT / pooled_std~0  -> deeper bug (pooling/grad)
  a higher-LR config LEARNS (multi-class val, F1>0.4) -> it was LR/LLRD freezing the encoder
Run: python diag_mdeberta_lr_colab.py
"""
import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

import mdeberta_evidence_colab as M

M.USE_AMP = False   # fp32 (the real setting; H100 fp32 is fast). Collapse is precision-independent.
b = json.load(open("mdeberta_bundle.json", encoding="utf-8"))
lab = b["labeled"]
text = np.array(lab["text"], dtype=object); y = np.array(lab["label"]); fold = np.array(lab["fold"])
tr_idx = np.where(fold != 0)[0]; va_idx = np.where(fold == 0)[0]    # full fold (H100 can handle it)


def run(name, enc_lr, llrd, head_lr, epochs=3):
    M.ENC_LR, M.LLRD, M.HEAD_LR = enc_lr, llrd, head_lr
    M.set_seed(42)
    tok = M.AutoTokenizer.from_pretrained(M.BACKBONE, use_fast=False)
    model = M.MDebertaEvidence().to(M.DEVICE)
    dl = DataLoader(M.DS(text[tr_idx].tolist(), y[tr_idx]), batch_size=32, shuffle=True, collate_fn=M.collate(tok))
    opt = torch.optim.AdamW(M.opt_groups(model))
    print(f"\n[{name}] enc_lr={enc_lr} llrd={llrd} head_lr={head_lr}", flush=True)
    for ep in range(epochs):
        model.train(); losses = []; pstd = 0.0
        for batch in dl:
            batch = {k: v.to(M.DEVICE) for k, v in batch.items()}; labels = batch.pop("labels")
            with M.amp_ctx():
                logits, pooled = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                loss = F.cross_entropy(logits.float(), labels)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(); losses.append(loss.item()); pstd = float(pooled.float().std())
        model.eval(); preds = []
        vdl = DataLoader(M.DS(text[va_idx].tolist()), batch_size=64, shuffle=False, collate_fn=M.collate(tok))
        with torch.no_grad():
            for batch in vdl:
                batch = {k: v.to(M.DEVICE) for k, v in batch.items()}
                with M.amp_ctx():
                    lg, _ = model(**batch)
                preds.append(lg.float().argmax(1).cpu().numpy())
        preds = np.concatenate(preds)
        mf = f1_score(y[va_idx], preds, labels=[0, 1, 2], average="macro", zero_division=0)
        print(f"  ep{ep+1} loss={np.mean(losses):.4f} val-F1={mf:.4f} "
              f"pred-dist={np.bincount(preds, minlength=3).tolist()} pooled_std={pstd:.3f}", flush=True)


run("CURRENT (broken)", 1.2e-5, 0.85, 3e-5)
run("FLAT-2e-5 (LERT recipe)", 2e-5, 1.0, 2e-5)
run("HIGH (enc3e-5/head1e-4)", 3e-5, 0.9, 1e-4)
print("\nVERDICT: if FLAT or HIGH reaches val-F1>0.4 with multi-class pred-dist -> LR/LLRD was the cause.")
