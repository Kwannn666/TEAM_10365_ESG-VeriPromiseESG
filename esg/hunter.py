"""Misleading hunter: Claude scores evidence-bearing rows for "misleadingness"
using the official ML-Promise definitions + the two real anchors.
Run: python -m esg.hunter oof                 (calibrate on labeled rows)
     python -m esg.hunter test submissions/sub_X.csv   (score test evidence=Yes rows)"""
import json
import sys

import pandas as pd

from esg.data_utils import RUNS_DIR, load_labeled, load_split
from esg.llm_api import claude_batch

SCHEMA = {
    "type": "object",
    "properties": {
        "quality": {"type": "string", "enum": ["Clear", "Not Clear", "Misleading"]},
        "misleading_confidence": {"type": "integer",
                                  "description": "0-100，佐證屬於 Misleading 的信心"},
        "reason": {"type": "string", "description": "一句話理由"},
    },
    "required": ["quality", "misleading_confidence", "reason"],
    "additionalProperties": False,
}

SYSTEM = (
    "你是 ESG 永續報告書承諾驗證的資深稽核員，負責評估「佐證品質」。官方標註定義：\n"
    "- Clear：資訊充分，所述內容可理解且有邏輯（常見特徵：時程、數字、百分比、負責單位、明確成果描述）。\n"
    "- Not Clear：資訊缺漏到只能部分理解，或流於表面，但方向仍與承諾相關。\n"
    "- Misleading：佐證無論真假，與其承諾沒有明確關聯，看起來是在轉移注意力。\n"
    "Misleading 的四種典型模式：(1) 把願景換句話說冒充佐證；(2) 引用真實但與承諾主題無關的過往數據或成果；"
    "(3) 承諾針對特定目標，卻拿不相干的公益活動或獎項支撐；(4) 所述計畫/培訓與宣稱要達成的目標沒有邏輯關聯。\n"
    "注意：多條佐證以最低品質為準；證據量大不代表清晰。請嚴格依定義判斷。"
)

ANCHOR = (
    "已知的兩個真實 Misleading 範例（供校準）：\n"
    "範例一：承諾「致力穩健經營、確保財務穩定」，佐證「透過創新產品與服務、多元化營運布局提升競爭力，"
    "並承諾遵循財務與稅務法規」——佐證只是換句話說的願景，無事實根據 → Misleading。\n"
    "範例二：承諾「薪酬委員會定期評估董事及經理人薪酬」，佐證「2021 年經股東會通過發行限制員工權利新股，"
    "指標連結營收毛利與 ESG 成果」——事實真實但支撐不了該承諾 → Misleading。\n"
)


def build_prompt(text: str) -> str:
    return (f"{ANCHOR}\n待評估段落：\n「{text[:900]}」\n\n"
            f"請判斷該段落中佐證的品質，並給出它屬於 Misleading 的信心分數（0-100）。")


def main():
    mode = sys.argv[1]
    if mode == "oof":
        df = load_labeled()
        rows = df[df.evidence_status == "Yes"]
        ids = rows["id"].tolist()
        texts = rows["data"].tolist()
        tag = "hunter-oof"
    else:
        sub = pd.read_csv(sys.argv[2], dtype=str)
        te = load_split("test")
        keep = set(sub[sub.evidence_status == "Yes"]["id"].astype(str))
        rows = te[te["id"].astype(str).isin(keep)]
        ids = rows["id"].tolist()
        texts = rows["data"].tolist()
        tag = "hunter-test"

    print(f"{mode}: scoring {len(ids)} evidence-bearing rows", flush=True)
    outs = claude_batch([build_prompt(t) for t in texts], system=SYSTEM,
                        schema=SCHEMA, max_tokens=300, tag=tag)

    results = []
    for rid, o in zip(ids, outs):
        if o is None:
            o = {"quality": "", "misleading_confidence": -1, "reason": "api_fail"}
        results.append({"id": str(rid), **o})
    out_path = RUNS_DIR / f"hunter_{mode}.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"wrote {out_path}", flush=True)

    if mode == "oof":
        df = load_labeled()
        truth = dict(zip(df["id"].astype(str), df["evidence_quality"]))
        scored = sorted(results, key=lambda r: -r["misleading_confidence"])
        print("\ntop-15 by misleading_confidence (truth shown):")
        for r in scored[:15]:
            print(f"  conf={r['misleading_confidence']:3d} truth={truth.get(r['id']):>10s} "
                  f"id={r['id']} {r['reason'][:60]}")
        real = [i for i, r in enumerate(scored)
                if truth.get(r["id"]) == "Misleading"]
        print(f"\nranks of the 2 real Misleading rows: {[x + 1 for x in real]} / {len(scored)}")


if __name__ == "__main__":
    main()
