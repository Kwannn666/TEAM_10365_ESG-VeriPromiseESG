"""Retrieval six-shot LLM predictions for evidence/quality/timeline (CSCU recipe).
Embeds with multilingual-e5-base, retrieves 6 similar labeled rows, asks the LLM
for a single JSON with the four labels. Saves per-row hard labels.
Run: python -m esg.llm_fewshot oof  [qwen|haiku|sonnet|opus]
     python -m esg.llm_fewshot test [qwen|haiku|sonnet|opus]"""
import json
import re
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from esg.data_utils import RUNS_DIR, load_labeled, load_split

API_MODELS = {"haiku": "claude-haiku-4-5", "sonnet": "claude-sonnet-4-6",
              "opus": "claude-opus-4-8"}
FEWSHOT_SCHEMA = {
    "type": "object",
    "properties": {
        "promise_status": {"type": "string", "enum": ["Yes", "No"]},
        "evidence_status": {"type": "string", "enum": ["Yes", "No", "N/A"]},
        "evidence_quality": {"type": "string",
                             "enum": ["Clear", "Not Clear", "Misleading", "N/A"]},
        "verification_timeline": {"type": "string",
                                  "enum": ["already", "within_2_years",
                                           "between_2_and_5_years",
                                           "more_than_5_years", "N/A"]},
    },
    "required": ["promise_status", "evidence_status", "evidence_quality",
                 "verification_timeline"],
    "additionalProperties": False,
}

E5 = "intfloat/multilingual-e5-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def embed(texts, prefix, batch_size=32):
    tok = AutoTokenizer.from_pretrained(E5)
    model = AutoModel.from_pretrained(E5, torch_dtype=torch.bfloat16).to(DEVICE).eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok([prefix + t for t in texts[i:i + batch_size]], truncation=True,
                  max_length=512, padding=True, return_tensors="pt").to(DEVICE)
        h = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        v = (h * mask).sum(1) / mask.sum(1)
        out.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out)


def label_block(row):
    return (f"promise_status: {row.promise_status} | "
            f"evidence_status: {row.evidence_status} | "
            f"evidence_quality: {row.evidence_quality} | "
            f"verification_timeline: {row.verification_timeline}")


def main():
    target = sys.argv[1]  # oof | test
    engine = sys.argv[2] if len(sys.argv) > 2 else "qwen"
    df = load_labeled()
    tgt = df if target == "oof" else load_split("test")

    pool_emb = embed(df["data"].tolist(), "passage: ")
    tgt_emb = pool_emb if target == "oof" else embed(tgt["data"].tolist(), "query: ")

    sims = tgt_emb @ pool_emb.T
    if target == "oof":
        np.fill_diagonal(sims, -1)  # never retrieve the row itself
    topk = np.argsort(-sims, axis=1)[:, :6]

    prompts = []
    for i in range(len(tgt)):
        shots = "\n\n".join(
            f"範例{j + 1}：「{df.iloc[k]['data'][:350]}」\n標註：{label_block(df.iloc[k])}"
            for j, k in enumerate(topk[i]))
        prompts.append(
            "你是 ESG 永續承諾驗證的專業標註員。標註規則：\n"
            "- promise_status：段落是否包含對未來的明確承諾（Yes/No）\n"
            "- evidence_status：承諾是否附具體佐證（Yes/No；無承諾填 N/A）\n"
            "- evidence_quality：佐證品質 Clear=資訊充分明確 / Not Clear=資訊缺漏流於表面 / "
            "Misleading=佐證與承諾無明確關聯、似在轉移注意力（無佐證填 N/A）\n"
            "- verification_timeline：以報告發布年為基準，already=已實現或無特定時程 / "
            "within_2_years / between_2_and_5_years / more_than_5_years（無承諾填 N/A）；"
            "多項措施以最長時程為準；科研類預設超過5年；市場擴張類通常2–5年\n\n"
            f"以下是與待標段落最相似的 6 個已標註範例：\n\n{shots}\n\n"
            f"待標段落：「{tgt.iloc[i]['data'][:600]}」\n\n"
            "只輸出 JSON："
            "{\"promise_status\": \"...\", \"evidence_status\": \"...\", "
            "\"evidence_quality\": \"...\", \"verification_timeline\": \"...\"}")

    if engine == "qwen":
        from esg.llm_local import chat_batch
        outs = chat_batch(prompts, max_new_tokens=90, temperature=0.0, batch_size=16)
    else:
        from esg.llm_api import claude_batch
        objs = claude_batch(prompts, schema=FEWSHOT_SCHEMA,
                            model=API_MODELS[engine], max_tokens=120,
                            tag=f"fewshot-{target}")
        outs = [json.dumps(o, ensure_ascii=False) if isinstance(o, dict) else ""
                for o in objs]

    ALLOWED = {
        "promise_status": {"Yes", "No"},
        "evidence_status": {"Yes", "No", "N/A"},
        "evidence_quality": {"Clear", "Not Clear", "Misleading", "N/A"},
        "verification_timeline": {"already", "within_2_years",
                                  "between_2_and_5_years", "more_than_5_years", "N/A"},
    }
    rows = []
    bad = 0
    for rid, o in zip(tgt["id"], outs):
        rec = {"id": str(rid)}
        m = re.search(r"\{.*\}", o, re.S)
        try:
            obj = json.loads(m.group(0))
            for k, ok in ALLOWED.items():
                v = str(obj.get(k, "")).strip()
                rec[k] = v if v in ok else ""
        except Exception:
            bad += 1
            for k in ALLOWED:
                rec[k] = ""
        rows.append(rec)
    print(f"unparseable: {bad}/{len(rows)}", flush=True)

    out = RUNS_DIR / f"llm_fewshot_{target}_{engine}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
