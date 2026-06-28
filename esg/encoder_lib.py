"""Fine-tuning library: one encoder classification head per task, manual loop."""
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextDS(Dataset):
    def __init__(self, texts, labels=None):
        self.texts = list(texts)
        self.labels = None if labels is None else list(labels)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        item = {"text": self.texts[i]}
        if self.labels is not None:
            item["label"] = self.labels[i]
        return item


def make_collate(tokenizer, max_len):
    def collate(batch):
        enc = tokenizer(
            [b["text"] for b in batch],
            truncation=True, max_length=max_len, padding=True, return_tensors="pt",
        )
        if "label" in batch[0]:
            enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc
    return collate


def class_weights(y: np.ndarray, n_classes: int, cap: float = 20.0) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = counts.sum() / (n_classes * np.maximum(counts, 1.0))
    w = np.minimum(w, cap)
    return w / w.mean()


def train_task(model_name, texts, labels_str, classes, *, epochs=5, lr=2e-5,
               batch_size=16, max_len=512, seed=42, verbose=True):
    set_seed(seed)
    cls2id = {c: i for i, c in enumerate(classes)}
    y = np.array([cls2id[s] for s in labels_str])
    w = torch.tensor(class_weights(y, len(classes)), dtype=torch.float32, device=DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(classes)
    ).to(DEVICE)

    dl = DataLoader(TextDS(texts, y), batch_size=batch_size, shuffle=True,
                    collate_fn=make_collate(tokenizer, max_len))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(dl) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * 0.1), total_steps)

    model.train()
    for ep in range(epochs):
        losses = []
        for batch in dl:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**batch).logits
            loss = F.cross_entropy(logits.float(), labels, weight=w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
        if verbose:
            print(f"    epoch {ep + 1}/{epochs} loss={np.mean(losses):.4f}", flush=True)
    return model, tokenizer


@torch.no_grad()
def predict_proba(model, tokenizer, texts, *, batch_size=64, max_len=512) -> np.ndarray:
    model.eval()
    dl = DataLoader(TextDS(list(texts)), batch_size=batch_size, shuffle=False,
                    collate_fn=make_collate(tokenizer, max_len))
    chunks = []
    for batch in dl:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch).logits
        chunks.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(chunks)


def free(model):
    del model
    torch.cuda.empty_cache()
