"""Cross-fitted knowledge distillation (NOT a plain focal/R-Drop specialist).

Teacher = the existing ensemble cascade, used as SOFT probabilities only:
  - evidence: V18's OOF/test column (chain-rule dist [Yes,No,N/A] from p1,p2; argmax
    pinned to V18's deployed label so beta->0 reproduces V18 evidence 0.7101)
  - quality : V12's OOF/test column (chain-rule dist [Clear,NotClear,Misleading,N/A]
    from p1,p2,pq; argmax pinned to V12's deployed label, 0.4738)
  Teacher targets use OOF probabilities (parts(df,"oof")) -> never in-sample logits.

Student = one shared chinese-lert-base encoder + 2 heads (evidence 3-class / quality
  4-class), trained multi-task with hard CE + soft KL. Grid alpha in {0.3,0.5,0.7},
  T in {1.5,2.0} (minimal). 5-fold x 2 seeds, official train+val only.

CROSS-FIT: for held-out fold f, the student is trained on folds != f (gold hard +
  teacher OOF soft) and predicts fold f. Same fold map as the teacher, so each training
  row's teacher target is itself out-of-fold. Test = mean of all 5x2 fold-students.

Saves runs/distill_students.npz (student OOF/test dists per (alpha,T) config) for the
  blend sweep in build_distill_eval.py. Run: python -m esg.build_distill"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModel, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import NA, RUNS_DIR, load_labeled, load_split
from esg.encoder_lib import class_weights, set_seed
from esg.exp_evno import feat_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BACKBONE = "hfl/chinese-lert-base"
EV_CLASSES = ["Yes", "No", NA]
Q_CLASSES = ["Clear", "Not Clear", "Misleading", NA]
GRID = [(a, t) for a in (0.3, 0.5, 0.7) for t in (1.5, 2.0)]
SEEDS = (42, 1)
EPOCHS = 4
BS = 16
MAXLEN = 256
EPS = 1e-6


def force_argmax(dist, label_idx):
    """Swap so dist.argmax == label_idx per row (monotone; keeps the soft shape)."""
    d = dist.copy()
    cur = d.argmax(1)
    bad = cur != label_idx
    r = np.where(bad)[0]
    if len(r):
        tgt = label_idx[r]
        a = d[r, tgt].copy()
        b = d[r, cur[r]].copy()
        d[r, tgt] = b
        d[r, cur[r]] = a
    return d


def teacher_dists(df, pre, ev_label, q_label):
    """3-class evidence + 4-class quality teacher distributions from OOF/test probs,
    argmax pinned to the deployed V18 evidence / V12 quality labels."""
    P = parts(df, pre)
    p1, p2, pq = P[0], P[1], P[3]
    n = len(df)
    ev = np.stack([p1 * p2, p1 * (1 - p2), 1 - p1], 1)
    q = np.stack([p1 * p2 * pq[:, 0], p1 * p2 * pq[:, 1],
                  np.full(n, EPS), 1 - p1 * p2], 1)
    ev = np.clip(ev, EPS, None); ev /= ev.sum(1, keepdims=True)
    q = np.clip(q, EPS, None); q /= q.sum(1, keepdims=True)
    ev_idx = np.array([EV_CLASSES.index(x) for x in ev_label])
    q_idx = np.array([Q_CLASSES.index(x) for x in q_label])
    ev = force_argmax(ev, ev_idx)
    q = force_argmax(q, q_idx)
    assert (ev.argmax(1) == ev_idx).all() and (q.argmax(1) == q_idx).all(), \
        "teacher argmax not pinned to deployed label (tie?)"
    return ev.astype(np.float32), q.astype(np.float32)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(BACKBONE)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.ev_head = nn.Linear(h, len(EV_CLASSES))
        self.q_head = nn.Linear(h, len(Q_CLASSES))

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask,
                       token_type_ids=token_type_ids).last_hidden_state[:, 0]
        out = self.drop(out)
        return self.ev_head(out), self.q_head(out)


class DS(Dataset):
    def __init__(self, texts, idx):
        self.texts = list(texts); self.idx = list(idx)

    def __len__(self): return len(self.texts)

    def __getitem__(self, i): return {"text": self.texts[i], "idx": self.idx[i]}


def collate(tok):
    def f(batch):
        enc = tok([b["text"] for b in batch], truncation=True, max_length=MAXLEN,
                  padding=True, return_tensors="pt")
        enc["idx"] = torch.tensor([b["idx"] for b in batch], dtype=torch.long)
        return enc
    return f


def soft_ce(logits, teacher_p, T):
    """Distillation cross-entropy: -sum softmax_T(teacher)*log_softmax_T(student), x T^2."""
    t = torch.log(teacher_p + EPS) / T
    t = torch.softmax(t, dim=-1)
    logp = F.log_softmax(logits / T, dim=-1)
    return -(t * logp).sum(1).mean() * (T * T)


@torch.no_grad()
def predict(model, tok, texts):
    model.eval()
    dl = DataLoader(DS(texts, range(len(texts))), batch_size=128, shuffle=False,
                    collate_fn=collate(tok))
    ev, q = [], []
    for batch in dl:
        idx = batch.pop("idx")
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            le, lq = model(**batch)
        ev.append(torch.softmax(le.float(), -1).cpu().numpy())
        q.append(torch.softmax(lq.float(), -1).cpu().numpy())
    return np.concatenate(ev), np.concatenate(q)


def train_student(texts, ev_y, q_y, ev_soft, q_soft, ev_w, q_w, alpha, T, seed):
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = Student().to(DEVICE)
    dl = DataLoader(DS(texts, range(len(texts))), batch_size=BS, shuffle=True,
                    collate_fn=collate(tok))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = len(dl) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(steps * 0.1), steps)
    evy = torch.tensor(ev_y, dtype=torch.long, device=DEVICE)
    qy = torch.tensor(q_y, dtype=torch.long, device=DEVICE)
    evs = torch.tensor(ev_soft, device=DEVICE); qs = torch.tensor(q_soft, device=DEVICE)
    evw = torch.tensor(ev_w, dtype=torch.float32, device=DEVICE)
    qw = torch.tensor(q_w, dtype=torch.float32, device=DEVICE)
    model.train()
    for _ in range(EPOCHS):
        for batch in dl:
            idx = batch.pop("idx").to(DEVICE)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                le, lq = model(**batch)
            le, lq = le.float(), lq.float()
            hard = F.cross_entropy(le, evy[idx], weight=evw) + \
                F.cross_entropy(lq, qy[idx], weight=qw)
            soft = soft_ce(le, evs[idx], T) + soft_ce(lq, qs[idx], T)
            loss = alpha * soft + (1 - alpha) * hard
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
    return model, tok


def main():
    t0 = time.time()
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    fold = np.load(f"runs/{BLEND[0]}.npz")["fold"]

    # deployed OOF columns (V18 evidence, V12 quality) for argmax-pinning + baselines
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    v18 = v18.reset_index(drop=True)
    ev_lab = v18["evidence_status"].tolist()
    q_lab = v12["evidence_quality"].tolist()

    ev_soft, q_soft = teacher_dists(df, "oof", ev_lab, q_lab)
    ev_y = np.array([EV_CLASSES.index(x) for x in df["evidence_status"]])
    q_y = np.array([Q_CLASSES.index(x) for x in df["evidence_quality"]])
    texts = df["data"].tolist(); te_texts = te["data"].tolist()
    n, nt = len(df), len(te)

    out = {"fold": fold, "ids": df["id"].astype(int).to_numpy(),
           "te_ids": te["id"].astype(int).to_numpy()}
    print(f"backbone={BACKBONE} grid={len(GRID)} folds=5 seeds={SEEDS} "
          f"=> {len(GRID)*5*len(SEEDS)} trainings", flush=True)

    for (alpha, T) in GRID:
        tag = f"a{alpha}_T{T}"
        s_ev_oof = np.zeros((n, len(EV_CLASSES)), np.float32)
        s_q_oof = np.zeros((n, len(Q_CLASSES)), np.float32)
        s_ev_te = np.zeros((nt, len(EV_CLASSES)), np.float32)
        s_q_te = np.zeros((nt, len(Q_CLASSES)), np.float32)
        ntrain = 0
        for f in range(5):
            tr = np.where(fold != f)[0]
            va = np.where(fold == f)[0]
            ev_w = class_weights(ev_y[tr], len(EV_CLASSES))
            q_w = class_weights(q_y[tr], len(Q_CLASSES))
            for seed in SEEDS:
                model, tok = train_student(
                    [texts[i] for i in tr], ev_y[tr], q_y[tr],
                    ev_soft[tr], q_soft[tr], ev_w, q_w, alpha, T, seed + f)
                ev_p, q_p = predict(model, tok, [texts[i] for i in va])
                s_ev_oof[va] += ev_p / len(SEEDS)
                s_q_oof[va] += q_p / len(SEEDS)
                ev_t, q_t = predict(model, tok, te_texts)
                s_ev_te += ev_t / (5 * len(SEEDS))
                s_q_te += q_t / (5 * len(SEEDS))
                del model; torch.cuda.empty_cache()
                ntrain += 1
            print(f"  [{tag}] fold {f} done ({ntrain} trainings, {time.time()-t0:.0f}s)", flush=True)
        out[f"{tag}_ev_oof"] = s_ev_oof
        out[f"{tag}_q_oof"] = s_q_oof
        out[f"{tag}_ev_te"] = s_ev_te
        out[f"{tag}_q_te"] = s_q_te
        print(f"[{tag}] complete ({time.time()-t0:.0f}s)", flush=True)

    RUNS_DIR.mkdir(exist_ok=True)
    np.savez(RUNS_DIR / "distill_students.npz", **out)
    print(f"saved runs/distill_students.npz ; total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
