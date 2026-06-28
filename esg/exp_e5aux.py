"""GPT experiment 1: E5 embedding + Logistic Regression auxiliary model as a
DIFFERENT signal source (different errors than the fine-tuned encoders), fused
into v9 for evidence & timeline. 5-fold OOF for the aux model (matching encoder
folds), then nested-CV the fusion weight. Accept: mean>+0.001 & min>=0.
Run: python -m esg.exp_e5aux"""
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import TIMELINE_CLASSES, assemble
from esg.data_utils import load_labeled
from esg.metric import weighted_score

W = (0.0, 0.45, 0.15, 0.30)
TL_BIAS = np.array([0.1385, -0.2496, 0.2537, 0.0466])
EV_TAU = 0.40
E5 = "intfloat/multilingual-e5-base"
DEVICE = "cuda"


@torch.no_grad()
def embed(texts, bs=32):
    tok = AutoTokenizer.from_pretrained(E5)
    m = AutoModel.from_pretrained(E5, torch_dtype=torch.float16).to(DEVICE).eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(["query: " + t for t in texts[i:i + bs]], truncation=True,
                  max_length=512, padding=True, return_tensors="pt").to(DEVICE)
        h = m(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        v = (h * mask).sum(1) / mask.sum(1)
        out.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy())
    del m; torch.cuda.empty_cache()
    return np.concatenate(out)


def v9_probs(enc, llm):
    p1 = mix(enc["p1"], llm["o1"], W[0])
    p2 = mix(enc["p2"], llm["o2"], W[1])
    p2 = np.where(np.abs(enc["p2"] - 0.5) > EV_TAU, enc["p2"], p2)
    ptl = mix(enc["ptl"], llm["otl"], W[2]) + TL_BIAS[None, :]
    pq = mix(enc["pq"], llm["oq"], W[3])
    return p1, p2, ptl, pq


def main():
    df = load_labeled().reset_index(drop=True)
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    fold = Z[0]["fold"]
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    enc = dict(p1=avg("oof_p1"), p2=avg("oof_p2"), ptl=avg("oof_ptl"), pq=avg("oof_pq"))
    llm = dict(o1=o1, o2=o2, otl=otl, oq=oq)
    ids = df["id"]

    print("embedding 2000 rows with E5...", flush=True)
    X = embed(df["data"].tolist())
    yes = (df["promise_status"] == "Yes").to_numpy()

    # 5-fold OOF aux probs for evidence (binary) & timeline (4-class), on promise=Yes rows
    aux_p2 = np.full(len(df), 0.5)
    aux_ptl = np.full((len(df), 4), 0.25)
    from sklearn.metrics import f1_score
    for f in sorted(set(fold)):
        tr = (fold != f) & yes
        te = (fold == f)
        # evidence
        lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
        lr.fit(X[tr], (df["evidence_status"][tr] == "Yes").astype(int))
        aux_p2[te] = lr.predict_proba(X[te])[:, 1]
        # timeline
        trt = (fold != f) & yes
        lrt = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
        ytl = df["verification_timeline"][trt].map({c: i for i, c in enumerate(TIMELINE_CLASSES)})
        lrt.fit(X[trt], ytl)
        proba = lrt.predict_proba(X[te])
        full = np.full((te.sum(), 4), 0.0)
        full[:, lrt.classes_] = proba
        aux_ptl[te] = full

    # standalone aux quality (on promise=Yes rows)
    yp_ev = np.where(aux_p2[yes] >= 0.5, "Yes", "No")
    print(f"aux evidence F1 (Yes-rows) = {f1_score(df['evidence_status'][yes], yp_ev, labels=['Yes','No'], average='macro', zero_division=0):.4f}")
    yp_tl = np.array(TIMELINE_CLASSES)[aux_ptl[yes].argmax(1)]
    print(f"aux timeline F1 (Yes-rows) = {f1_score(df['verification_timeline'][yes], yp_tl, labels=TIMELINE_CLASSES, average='macro', zero_division=0):.4f}")

    base = weighted_score(df, assemble(ids, *v9_probs(enc, llm), *FROZEN), "with_na")[0]
    print(f"\nv9 base = {base:.5f}")

    # nested-CV the fusion weight (blend aux into v9 evidence+timeline)
    GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    def fused(idx, w):
        p1, p2, ptl, pq = v9_probs({k: v[idx] for k, v in enc.items()},
                                   {k: v[idx] for k, v in llm.items()})
        p2 = (1 - w) * p2 + w * aux_p2[idx]
        ptl = (1 - w) * ptl + w * aux_ptl[idx]
        return assemble(ids[idx], p1, p2, ptl, pq, *FROZEN)
    allidx = np.arange(len(df))
    full = list(v9_probs(enc, llm))
    pred = assemble(ids, *full, *FROZEN)
    chosen = {}
    for f in sorted(set(fold)):
        tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
        best = (-1, 0.0)
        for w in GRID:
            s = weighted_score(df.iloc[tr], fused(tr, w), "with_na")[0]
            if s > best[0]:
                best = (s, w)
        chosen[f] = best[1]
        held = fused(te, chosen[f])
        pred.loc[pred.index[te], held.columns] = held.values
    delta = weighted_score(df, pred, "with_na")[0] - base
    print(f"[E5+LR fusion] nested-CV delta={delta:+.5f} (chosen w={list(chosen.values())}) "
          f"-> {'ACCEPT' if delta > 0.001 else 'reject'}")


if __name__ == "__main__":
    main()
