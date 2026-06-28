"""B. quality_binary_specialist — retrained Clear-vs-Not-Clear expert (official data only).
LERT-base + weighted focal loss + R-Drop + minority/hard oversampling, 5-fold x 2 seeds,
on gold evidence=Yes & quality in {Clear, Not Clear}. OOF Clear/NotClear predictions
replace the Clear/NotClear cells of V12's quality column (V12 keeps the N/A mask); never
predicts Misleading. Bar: OOF quality-macro-F1 must beat current best by >= +0.0025.
Run: python -m esg.build_quality_specialist"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import load_lab
from esg.data_utils import NA, RUNS_DIR, load_labeled, load_split
from esg.encoder_lib import DEVICE, TextDS, class_weights, free, make_collate, predict_proba, set_seed
from esg.exp_evno import feat_score
from esg.make_submission import norm_text
from esg.metric import task_f1

MODEL = "hfl/chinese-lert-base"
SEEDS = [42, 1]
GAMMA, RDROP, EPOCHS, MAXLEN = 2.0, 1.0, 6, 256
CLS = ["Clear", "Not Clear"]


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
    q0 = task_f1(df["evidence_quality"], v12["evidence_quality"], "evidence_quality", "with_na")
    print(f"V12 quality OOF macro-F1 (current best) = {q0:.4f}; bar = {q0+0.0025:.4f}", flush=True)

    texts = df["data"].tolist()
    gq = df["evidence_quality"].to_numpy(); ge = df["evidence_status"].to_numpy()
    train_mask = (ge == "Yes") & np.isin(gq, CLS)
    y_all = (gq == "Not Clear").astype(int)  # 0=Clear,1=NotClear
    print(f"training subset (gold evidence=Yes & Clear/NotClear) = {int(train_mask.sum())}", flush=True)

    oof = np.zeros((len(df), 2))
    for si, seed in enumerate(SEEDS):
        for f in sorted(set(fold)):
            tr = (fold != f) & train_mask
            idx = np.where(tr)[0]
            m, tok = train([texts[i] for i in idx], y_all[idx], seed)
            te = np.where(fold == f)[0]
            pr = predict_proba(m, tok, [texts[i] for i in te], max_len=MAXLEN)
            oof[te] += pr / len(SEEDS)
            free(m)
            print(f"  seed{seed} fold{f} done", flush=True)

    spec_pred = np.where(oof[:, 1] > oof[:, 0], "Not Clear", "Clear")
    Q = v12["evidence_quality"].to_numpy().copy()
    active = np.isin(Q, CLS)
    Q[active] = spec_pred[active]
    q1 = task_f1(df["evidence_quality"], Q, "evidence_quality", "with_na")
    print(f"\nspecialist quality OOF macro-F1 = {q1:.4f}  ({q1-q0:+.4f} vs V12)")
    # precision of specialist Clear/NotClear vs gold on the active subset
    on_active = active & np.isin(gq, CLS)
    acc = (Q[on_active] == gq[on_active]).mean() if on_active.sum() else 0
    print(f"  specialist Clear/NotClear accuracy on gold-active = {acc:.1%}")
    np.save(f"{RUNS_DIR}/quality_spec_oof.npy", oof)
    if q1 >= q0 + 0.0025:
        print(f"-> PASS (>= +0.0025). Build submission with this quality column.")
    else:
        print(f"-> FAIL ({q1-q0:+.4f} < +0.0025). Quality boundary holds; specialist does not beat V12 column.")


if __name__ == "__main__":
    main()
