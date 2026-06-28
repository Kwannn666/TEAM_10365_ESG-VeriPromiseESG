"""A. evidence_binary_specialist — retrained Yes-vs-No expert (official data only).
LERT-base + weighted focal + R-Drop + minority/hard oversampling, 5-fold x 2 seeds, on
gold promise=Yes & evidence in {Yes,No}. OOF predictions REPLACE the evidence_status
column only (no quality cascade); the evidence column = N/A where V12 promise=No, else
the specialist Yes/No. Bar: OOF evidence-macro-F1 must beat 0.7101 by >= +0.002.
Run: python -m esg.build_evidence_specialist"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.data_utils import NA, RUNS_DIR, load_labeled
from esg.encoder_lib import DEVICE, TextDS, class_weights, free, make_collate, predict_proba, set_seed
from esg.exp_evno import feat_score
from esg.metric import task_f1

MODEL = "hfl/chinese-lert-base"
SEEDS = [42, 1]
GAMMA, RDROP, EPOCHS, MAXLEN = 2.0, 1.0, 6, 256
CLS = ["Yes", "No"]
BAR = 0.7101


def train(texts, y, seed):
    set_seed(seed)
    w = torch.tensor(class_weights(y, 2), dtype=torch.float32, device=DEVICE)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(DEVICE)
    sw = w.cpu().numpy()[y]
    dl = DataLoader(TextDS(texts, y), batch_size=16,
                    sampler=WeightedRandomSampler(sw, len(sw), replacement=True),
                    collate_fn=make_collate(tok, MAXLEN))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = len(dl) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(steps * 0.1), steps)
    model.train()
    for ep in range(EPOCHS):
        for batch in dl:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l1 = model(**batch).logits.float()
                l2 = model(**batch).logits.float()

            def focal(lg):
                ce = F.cross_entropy(lg, labels, weight=w, reduction="none")
                p = torch.softmax(lg, -1).gather(1, labels[:, None]).squeeze(1)
                return ((1 - p) ** GAMMA * ce).mean()
            kl = 0.5 * (F.kl_div(F.log_softmax(l1, -1), F.softmax(l2, -1), reduction="batchmean")
                        + F.kl_div(F.log_softmax(l2, -1), F.softmax(l1, -1), reduction="batchmean"))
            loss = 0.5 * (focal(l1) + focal(l2)) + RDROP * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
    return model, tok


def main():
    df = load_labeled().reset_index(drop=True)
    fold = np.load(f"{RUNS_DIR}/{BLEND[0]}.npz")["fold"]
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    print(f"evidence bar = {BAR}+0.002 = {BAR+0.002:.4f}", flush=True)

    texts = df["data"].tolist()
    gp = df["promise_status"].to_numpy(); ge = df["evidence_status"].to_numpy()
    train_mask = (gp == "Yes") & np.isin(ge, CLS)
    y_all = (ge == "No").astype(int)
    print(f"training subset (gold promise=Yes & evidence Yes/No) = {int(train_mask.sum())}", flush=True)

    oof = np.zeros((len(df), 2))
    for seed in SEEDS:
        for f in sorted(set(fold)):
            tr = (fold != f) & train_mask
            idx = np.where(tr)[0]
            m, tok = train([texts[i] for i in idx], y_all[idx], seed)
            te = np.where(fold == f)[0]
            oof[te] += predict_proba(m, tok, [texts[i] for i in te], max_len=MAXLEN) / len(SEEDS)
            free(m); print(f"  seed{seed} fold{f} done", flush=True)

    spec = np.where(oof[:, 1] > oof[:, 0], "No", "Yes")
    E = v12["evidence_status"].to_numpy().copy()
    active = E != NA  # promise=Yes rows (V12 evidence is Yes/No there)
    E[active] = spec[active]
    e1 = task_f1(df["evidence_status"], E, "evidence_status", "with_na")
    print(f"\nspecialist evidence OOF macro-F1 = {e1:.4f}  ({e1-BAR:+.4f} vs 0.7101)")
    np.save(f"{RUNS_DIR}/evidence_spec_oof.npy", oof)
    print("-> PASS" if e1 >= BAR + 0.002 else f"-> FAIL ({e1-BAR:+.4f} < +0.002)")


if __name__ == "__main__":
    main()
