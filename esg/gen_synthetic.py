"""Generate synthetic minority-class training data with Qwen, triple-gated.
Run: python -m esg.gen_synthetic w2y 700   |   python -m esg.gen_synthetic misleading 300"""
import json
import random
import re
import sys

from esg.analyze_timeline_rules import rule_label, years_in
from esg.data_utils import DATA_DIR, load_labeled
from esg.llm_local import chat_batch

INDUSTRIES = ["半導體", "金融控股", "電子零組件", "食品", "航運", "電信", "生技醫療",
              "鋼鐵", "紡織", "光電", "水泥", "汽車零件", "零售通路", "營建", "石化",
              "電腦週邊", "觀光餐飲", "造紙", "橡膠", "電機機械"]
TOPICS = ["溫室氣體減量", "再生能源使用", "員工職業安全", "供應鏈管理", "水資源管理",
          "廢棄物循環", "人才培育", "董事會多元化", "資訊安全", "社區公益",
          "產品碳足跡", "性別平等與薪酬", "綠色採購", "生物多樣性", "客戶權益"]


def ngrams(s, n=3):
    s = "".join(s.split())
    return {s[i:i + n] for i in range(max(len(s) - n + 1, 1))}


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def too_similar(text, real_grams, thr=0.35):
    g = ngrams(text)
    return any(jaccard(g, rg) > thr for rg in real_grams)


def gen_w2y(n_candidates):
    df = load_labeled()
    anchors = df[df.verification_timeline == "within_2_years"]["data"].tolist()
    real_grams = [ngrams(t) for t in df["data"]]

    prompts = []
    metas = []
    rng = random.Random(42)
    for i in range(n_candidates):
        ry = rng.choice([2024, 2025])
        ty = ry + rng.choice([1, 2])
        ind = rng.choice(INDUSTRIES)
        topic = rng.choice(TOPICS)
        shot = rng.choice(anchors)
        style = rng.random()
        if style < 0.75:
            time_req = f"文中必須明確出現目標年份「{ty} 年」（或民國 {ty - 1911} 年），且不得出現比 {ty} 更晚的未來年份"
        else:
            time_req = "文中不寫具體年份，改用「兩年內」「明年底前」「短期內」等明確的近期時間詞，且不得出現任何未來年份"
        prompts.append(
            f"你是台灣{ind}業上市公司 {ry} 年永續報告書的撰寫者。以下是一段真實報告書範例供參考文風（勿抄襲內容）：\n"
            f"「{shot[:200]}」\n\n"
            f"請撰寫一段全新的永續承諾段落，主題為「{topic}」，要求：\n"
            f"1. 包含公司對未來行動的明確承諾\n"
            f"2. {time_req}\n"
            f"3. 長度 120–300 字，繁體中文，語氣像真實永續報告書（含具體計畫名稱、數字或單位）\n"
            f"4. 直接輸出段落本文，不要任何前後說明")
        metas.append({"report_year": ry, "target_year": ty})

    texts = chat_batch(prompts, max_new_tokens=420, temperature=0.9, batch_size=8)

    kept, seen_prefix = [], set()
    stats = {"len": 0, "rule": 0, "dup": 0, "sim": 0, "ok": 0}
    for text, meta in zip(texts, metas):
        text = re.sub(r"^[「『\"]|[」』\"]$", "", text.strip())
        if not (80 <= len(text) <= 500):
            stats["len"] += 1
            continue
        rl = rule_label(text, meta["report_year"])
        has_year = bool(years_in(text))
        if has_year and rl != "within_2_years":
            stats["rule"] += 1
            continue
        pre = "".join(text.split())[:60]
        if pre in seen_prefix:
            stats["dup"] += 1
            continue
        if too_similar(text, real_grams):
            stats["sim"] += 1
            continue
        seen_prefix.add(pre)
        kept.append({"data": text, "verification_timeline": "within_2_years",
                     "report_year": meta["report_year"], "has_year": has_year,
                     "source": "qwen2.5-7b-4bit"})
        stats["ok"] += 1
    print("gate stats:", stats, flush=True)

    # LLM self-verification on the survivors (catches relative-term slips)
    ver_prompts = [
        f"以下段落出自某公司 {k['report_year']} 年發布的永續報告書：\n「{k['data']}」\n\n"
        f"請判斷：(a) 是否包含對未來的明確承諾？(b) 以報告發布年 {k['report_year']} 為基準，"
        f"該承諾最晚是否能在 2 年內（含）驗證？\n"
        f"只輸出 JSON：{{\"promise\": \"Yes/No\", \"within_2_years\": \"Yes/No\"}}"
        for k in kept
    ]
    vers = chat_batch(ver_prompts, max_new_tokens=60, temperature=0.0, batch_size=16)
    final = []
    for k, v in zip(kept, vers):
        m = re.search(r'\{.*\}', v, re.S)
        try:
            obj = json.loads(m.group(0))
            if obj.get("promise") == "Yes" and obj.get("within_2_years") == "Yes":
                final.append(k)
        except Exception:
            pass
    print(f"after LLM self-check: {len(final)}/{len(kept)}", flush=True)
    return final


def gen_misleading(n_candidates):
    df = load_labeled()
    real = df[df.evidence_quality == "Misleading"]
    anchors = [f"承諾：{r.promise_string[:120]}\n佐證：{r.evidence_string[:180]}"
               for r in real.itertuples()]
    real_grams = [ngrams(t) for t in df["data"]]
    patterns = [
        "佐證只是把承諾換句話說、看似具體實則沒有任何事實根據",
        "佐證引用真實的過往數據或成果，但與承諾的主題無關，藉此轉移注意力",
        "承諾針對特定目標，佐證卻拿不相干的公益活動或獎項來支撐",
        "佐證描述的計畫/培訓與承諾宣稱要達成的創新或改善沒有邏輯關聯",
    ]
    prompts = []
    rng = random.Random(7)
    for i in range(n_candidates):
        ind = rng.choice(INDUSTRIES)
        topic = rng.choice(TOPICS)
        pat = rng.choice(patterns)
        prompts.append(
            f"你在為研究「漂綠偵測」建立訓練資料。請模擬台灣{ind}業上市公司永續報告書的一個段落，"
            f"主題「{topic}」，段落須同時包含：\n"
            f"1. 一個對未來的明確承諾\n"
            f"2. 一段「具有誤導性」的佐證：{pat}\n"
            f"佐證要寫得表面可信（可含數字、計畫名、年份），但實質無法支撐該承諾。\n"
            f"長度 120–300 字，繁體中文，直接輸出段落本文，不要任何說明。\n"
            f"風格參考（勿抄襲）：\n{rng.choice(anchors)}")

    texts = chat_batch(prompts, max_new_tokens=420, temperature=0.9, batch_size=8)

    kept, seen_prefix = [], set()
    for text in texts:
        text = re.sub(r"^[「『\"]|[」』\"]$", "", text.strip())
        if not (80 <= len(text) <= 500):
            continue
        pre = "".join(text.split())[:60]
        if pre in seen_prefix or too_similar(text, real_grams):
            continue
        seen_prefix.add(pre)
        kept.append(text)

    ver_prompts = [
        f"定義——Misleading（誤導性佐證）：「佐證無論真假，與其承諾沒有明確關聯，看起來是在轉移注意力」；"
        f"Not Clear（模糊佐證）：「佐證資訊缺漏、流於表面但方向仍相關」。\n\n"
        f"段落：「{t}」\n\n"
        f"請判斷該段落中的佐證屬於哪一類。只輸出 JSON："
        f"{{\"has_promise\": \"Yes/No\", \"has_evidence\": \"Yes/No\", \"quality\": \"Clear/Not Clear/Misleading\"}}"
        for t in kept
    ]
    vers = chat_batch(ver_prompts, max_new_tokens=60, temperature=0.0, batch_size=16)
    final = []
    for t, v in zip(kept, vers):
        m = re.search(r'\{.*\}', v, re.S)
        try:
            obj = json.loads(m.group(0))
            if (obj.get("has_promise") == "Yes" and obj.get("has_evidence") == "Yes"
                    and obj.get("quality") == "Misleading"):
                final.append({"data": t, "evidence_quality": "Misleading",
                              "source": "qwen2.5-7b-4bit"})
        except Exception:
            pass
    print(f"after LLM self-check: {len(final)}/{len(kept)}", flush=True)
    return final


def main():
    mode = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    rows = gen_w2y(n) if mode == "w2y" else gen_misleading(n)
    out = DATA_DIR / f"synthetic_{mode}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
