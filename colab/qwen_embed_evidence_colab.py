"""COLAB H100 — Qwen3-Embedding-4B FROZEN evidence probe (cheap-first complementarity test).
Extracts instruction-aware last-token embeddings (NO fine-tuning), cross-fits a LogReg evidence
3-class head on the SAME seed42 folds as V18, and writes OOF/test probs in the mDeBERTa-blend
format so the LOCAL esg.build_mdeberta_blend (with arg) can blend + gate + measure rescue-precision.
This answers 'is a totally-different (LLM-embedding) representation complementary?' in ~20-30 min
BEFORE committing 6-10h to a 27B LoRA.

  pip install -q -U transformers accelerate
  python qwen_embed_evidence_colab.py
"""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer

MODEL = "Qwen/Qwen3-Embedding-4B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAXLEN = 512
BS = 16
EV = ["Yes", "No", "N/A"]
INSTRUCT = ("Determine whether the sentence provides concrete supporting evidence "
            "(data, quantified target, executed program, certification) for a corporate "
            "sustainability promise, or no promise applies.")


def last_token_pool(h, mask):
    # Qwen3-Embedding: last non-pad token (left-padding -> just take [:, -1])
    left = mask[:, -1].sum() == mask.shape[0]
    if left:
        return h[:, -1]
    idx = mask.sum(1) - 1
    return h[torch.arange(h.shape[0]), idx]


@torch.no_grad()
def embed(tok, m, texts):
    out = []
    for i in range(0, len(texts), BS):
        batch = [f"Instruct: {INSTRUCT}\nQuery:{t[:MAXLEN]}" for t in texts[i:i + BS]]
        enc = tok(batch, padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to(DEVICE)
        h = m(**enc).last_hidden_state
        e = last_token_pool(h, enc["attention_mask"])
        out.append(F.normalize(e.float(), dim=-1).cpu().numpy())
        if (i // BS) % 20 == 0:
            print(f"  embed {i}/{len(texts)}", flush=True)
    return np.concatenate(out)


def main():
    t0 = time.time()
    b = json.load(open("mdeberta_bundle.json", encoding="utf-8"))
    lab, te = b["labeled"], b["test"]
    y = np.array(lab["label"]); fold = np.array(lab["fold"])
    print(f"loading {MODEL} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    m = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map=DEVICE).eval()

    print("embedding labeled + test ...", flush=True)
    Xl = embed(tok, m, lab["text"]); Xt = embed(tok, m, te["text"])
    n, nt = len(y), len(te["text"])
    oof = np.zeros((n, 3)); test = np.zeros((nt, 3))
    for f in sorted(set(fold.tolist())):
        tr = fold != f; va = np.where(fold == f)[0]
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)
        clf.fit(Xl[tr], y[tr])
        # map sklearn class order -> EV index order
        cols = [list(clf.classes_).index(k) for k in range(3)]
        oof[va] = clf.predict_proba(Xl[va])[:, cols]
        test += clf.predict_proba(Xt)[:, cols] / len(set(fold.tolist()))
        print(f"  fold {f}: val macroF1={f1_score(y[va], oof[va].argmax(1), labels=[0,1,2], average='macro', zero_division=0):.4f}", flush=True)
    macro = f1_score(y, oof.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)
    print(f"\nQwen-embed frozen LogReg OOF macro-F1(3cls) = {macro:.4f}")
    np.savez("qwen_embed_evidence_out.npz",
             ids=np.array(lab["id"]), test_ids=np.array(te["id"]), fold=fold,
             oof_probs=oof, test_probs=test,
             oof_by_seed=oof[None], test_by_seed=test[None], seeds=np.array([42]),
             best_config="qwen3emb-frozen-logreg", screen="{}", macro3=macro,
             ev_classes=np.array(EV))
    print(f"wrote qwen_embed_evidence_out.npz | total {time.time()-t0:.0f}s")
    print("Download to runs/ and run: python -m esg.build_mdeberta_blend runs/qwen_embed_evidence_out.npz")


if __name__ == "__main__":
    main()
