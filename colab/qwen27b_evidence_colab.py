"""COLAB H100 — Qwen3.5-27B 4-bit QLoRA evidence classifier (rank-3 long-shot).
Same idea that WORKED for mDeBERTa (a complementary residual model), but with a much stronger
encoder. NOTE: Qwen3.5 is a natively MULTIMODAL family (vision tower + text decoder, MoE +
Gated-DeltaNet linear-attention hybrid) — this script uses ONLY the text decoder for sequence
classification; build_model asserts no vision tower was instantiated. Reuses mdeberta_bundle.json
(evidence 3-class + seed42 folds). Outputs OOF/test probs in the mDeBERTa-blend npz format so the
LOCAL esg.build_mdeberta_blend does the nested blend + rescue. KEPT SIMPLE on purpose (plain QLoRA
seq-classification + class-balanced CE; no FreeLB/SupCon) to minimise debug rounds. A real 3-fold
screen runs first and ABORTS if macro-F1<0.45 / collapses, so a broken run does not burn all 5 folds.

  pip install -q -U "transformers>=5.9" peft bitsandbytes accelerate
  # optional DeltaNet speed-ups (SKIP if they fail to build/resolve on Colab — model still runs):
  #   pip install -q causal-conv1d flash-linear-attention
  python qwen27b_evidence_colab.py
"""
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          BitsAndBytesConfig, get_cosine_schedule_with_warmup)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL = "Qwen/Qwen3-14B"   # text-only dense (Qwen3.5-27B is MULTIMODAL -> vision-tower assert tripped); clean SeqCls + standard attention, fast enough for the deadline
EV = ["Yes", "No", "N/A"]
DEVICE = "cuda"
MAXLEN = 384
BS = 8
ACCUM = 8            # effective batch 64
EPOCHS = 2
LR = 1e-4            # LoRA lr (head + adapters)
LORA_R = 16
SEEDS = (42,)        # 1 seed for the 27B (time); add 2026 only if it passes
INSTR = "判斷下列永續承諾句子是否提供具體佐證(數據/量化目標/已執行方案/認證)。\n句子："

BNB = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class DS(Dataset):
    def __init__(self, texts, labels=None):
        self.texts = list(texts); self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        d = {"text": INSTR + str(self.texts[i])}  # let max_length=MAXLEN truncate (match mDeBERTa)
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


def cb_weights(labels, n=3, beta=0.999):
    c = np.bincount(labels, minlength=n).astype(float)
    w = (1 - beta) / np.maximum(1 - np.power(beta, c), 1e-8)
    return torch.tensor(w / w.sum() * n, dtype=torch.float32, device=DEVICE)


def build_model(tok):
    m = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=3, quantization_config=BNB, torch_dtype=torch.bfloat16,
        device_map={"": 0}, trust_remote_code=True)
    # Qwen3.5 is natively MULTIMODAL: the SeqCls pooling reads the (nested) text-config
    # pad_token_id, and a vision tower may be built. Set pad_token_id on BOTH the outer and
    # any nested text config so pooling never falls back to position -1 (= a PAD token under
    # right padding -> trains on padding -> silent collapse to majority). And abort if a
    # vision tower got built (the text-only path below would not have one) so we never waste
    # H100 hours 4-bit-quantizing + LoRA-adapting an unused vision encoder.
    m.config.pad_token_id = tok.pad_token_id
    if hasattr(m.config, "text_config") and m.config.text_config is not None:
        m.config.text_config.pad_token_id = tok.pad_token_id
    vis = [n for n, _ in m.named_modules() if "visual" in n or "vision" in n]
    assert not vis, (f"vision tower present ({len(vis)} modules, e.g. {vis[:2]}): load the "
                     f"text-only SeqCls class instead of the composite Auto route")
    m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
    lora = LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.05, bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      task_type="SEQ_CLS", modules_to_save=["score"])
    m = get_peft_model(m, lora)
    m.config.use_cache = False
    return m


def train_fold(tr_t, tr_y, va_t, te_t, seed):
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = build_model(tok)
    w = cb_weights(np.asarray(tr_y))
    dl = DataLoader(DS(tr_t, tr_y), batch_size=BS, shuffle=True, collate_fn=collate(tok))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    steps = math.ceil(len(dl) / ACCUM) * EPOCHS
    sched = get_cosine_schedule_with_warmup(opt, int(steps * 0.06), steps)

    @torch.no_grad()
    def predict(texts):
        model.eval(); out = []
        pdl = DataLoader(DS(texts), batch_size=16, shuffle=False, collate_fn=collate(tok))
        for b in pdl:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            logits = model(**b).logits
            out.append(torch.softmax(logits.float(), -1).cpu().numpy())
        return np.concatenate(out)

    ep_out = []
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        for step, b in enumerate(dl):
            b = {k: v.to(DEVICE) for k, v in b.items()}; labels = b.pop("labels")
            logits = model(**b).logits
            loss = F.cross_entropy(logits.float(), labels, weight=w) / ACCUM
            loss.backward()
            if (step + 1) % ACCUM == 0 or (step + 1) == len(dl):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        ep_out.append((predict(va_t), predict(te_t)))
    del model; torch.cuda.empty_cache()
    return ep_out


def run_cv(B, folds, seeds):
    lab, te = B["labeled"], B["test"]
    text = np.array(lab["text"], dtype=object); y = np.array(lab["label"]); fold = np.array(lab["fold"])
    n, nt = len(text), len(te["text"]); ns = len(seeds)
    oof_s = np.zeros((ns, n, 3)); te_s = np.zeros((ns, nt, 3))
    for si, seed in enumerate(seeds):
        for f in folds:
            tr = fold != f; va = np.where(fold == f)[0]
            ep = train_fold(text[tr].tolist(), y[tr], text[va].tolist(), te["text"], seed + f)
            sel = ep[-1:]                                   # take last epoch (EPOCHS=2 -> ep2)
            oof_s[si, va] = np.mean([v for v, _ in sel], 0)
            te_s[si] += np.mean([t for _, t in sel], 0) / len(folds)
            mf = f1_score(y[va], oof_s[si, va].argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)
            print(f"  seed{seed} fold{f}: val-F1={mf:.4f} pred-dist={np.bincount(oof_s[si,va].argmax(1),minlength=3).tolist()}", flush=True)
    return oof_s.mean(0), te_s.mean(0), oof_s, te_s


def main():
    t0 = time.time()
    B = json.load(open("mdeberta_bundle.json", encoding="utf-8"))
    y = np.array(B["labeled"]["label"])
    print(f"Qwen3.5-27B QLoRA evidence | labeled={len(y)} | label dist={np.bincount(y,minlength=3).tolist()}", flush=True)

    # 3-fold screen first (cheap-first). Watch the F1: ~0.5 multi-class = healthy.
    print("=== 3-FOLD SCREEN (abort if it collapses to all-majority) ===", flush=True)
    so, st, so_s, st_s = run_cv(B, [0, 1, 2], SEEDS)
    scr_mask = np.isin(np.array(B["labeled"]["fold"]), [0, 1, 2])
    smf = f1_score(y[scr_mask], so[scr_mask].argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)
    sdist = np.bincount(so[scr_mask].argmax(1), minlength=3)
    print(f"=== SCREEN macro-F1(3cls) = {smf:.4f} pred-dist={sdist.tolist()} ===", flush=True)
    if smf < 0.45 or (sdist > 0).sum() < 2:
        print("-> SCREEN COLLAPSED (macro<0.45 or near-single-class). ABORTING before the full "
              "5-fold to save H100 hours. Fix the model/pooling, do not write the npz.", flush=True)
        return

    print("=== FULL 5-FOLD (1 seed) ===", flush=True)
    oof, test, oof_s, te_s = run_cv(B, [3, 4], SEEDS)
    # fold 3,4 from the full run + folds 0,1,2 reuse the screen predictions (same seed, same
    # train mask) so no fold is trained twice. oof is (n,3); oof_s is (ns,n,3) -> index axis 1.
    oof[scr_mask] = so[scr_mask]
    oof_s[:, scr_mask] = so_s[:, scr_mask]
    # test_probs is the mean over all 5 folds: screen contributed 3/5, this run 2/5.
    test = test * (2 / 5) + st * (3 / 5)
    te_s = te_s * (2 / 5) + st_s * (3 / 5)
    macro = f1_score(y, oof.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)
    cm = confusion_matrix(y, oof.argmax(1), labels=[0, 1, 2])
    print(f"\n=== Qwen-27B OOF macro-F1(3cls) = {macro:.4f} ===\nconfusion:\n{cm}")
    np.savez("qwen27b_evidence_out.npz",
             ids=np.array(B["labeled"]["id"]), test_ids=np.array(B["test"]["id"]),
             fold=np.array(B["labeled"]["fold"]), oof_probs=oof, test_probs=test,
             oof_by_seed=oof_s, test_by_seed=te_s, seeds=np.array(SEEDS),
             best_config="qwen27b-qlora", screen=json.dumps({"qwen27b-qlora": float(macro)}),
             macro3=macro, ev_classes=np.array(EV))
    print(f"wrote qwen27b_evidence_out.npz | total {time.time()-t0:.0f}s")
    print("Download to runs/ and run: python -m esg.build_mdeberta_blend runs/qwen27b_evidence_out.npz")


if __name__ == "__main__":
    main()
