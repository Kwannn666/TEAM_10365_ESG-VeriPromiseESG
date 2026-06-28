"""TAPT/DAPT — continued MLM pretraining of LERT-base on the official ESG corpus
(train+val+test SENTENCES, NO labels used) to domain-adapt the encoder's language before
task fine-tuning. Saves the adapted encoder to runs/tapt_lert/. Run: python -m esg.tapt_pretrain"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForMaskedLM, AutoTokenizer,
                          DataCollatorForLanguageModeling, get_linear_schedule_with_warmup)

from esg.data_utils import load_labeled, load_split
from esg.encoder_lib import DEVICE, set_seed

MODEL = "hfl/chinese-lert-base"
OUT = "runs/tapt_lert"
EPOCHS, MAXLEN, BS, LR = 4, 256, 32, 5e-5


def main():
    set_seed(42)
    df = load_labeled(); te = load_split("test")
    texts = df["data"].tolist() + te["data"].tolist()   # unlabeled text only
    print(f"TAPT corpus = {len(texts)} sentences (train+val+test, NO labels)", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForMaskedLM.from_pretrained(MODEL).to(DEVICE)
    enc = tok(texts, truncation=True, max_length=MAXLEN)

    class DS(Dataset):
        def __len__(self): return len(enc["input_ids"])
        def __getitem__(self, i):
            return {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]}

    coll = DataCollatorForLanguageModeling(tok, mlm=True, mlm_probability=0.15)
    dl = DataLoader(DS(), batch_size=BS, shuffle=True, collate_fn=coll)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = len(dl) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(steps * 0.1), steps)
    model.train()
    for ep in range(EPOCHS):
        losses = []
        for batch in dl:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(loss.item())
        print(f"epoch {ep + 1}/{EPOCHS} mlm_loss={np.mean(losses):.4f}", flush=True)
    model.save_pretrained(OUT); tok.save_pretrained(OUT)
    print(f"saved TAPT encoder -> {OUT}")


if __name__ == "__main__":
    main()
