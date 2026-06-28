"""High-precision Misleading detector (the ONLY public lever with top-3 upside).
GPT-5.5 judges evidence=Yes rows; flips quality Clear/NotClear -> Misleading ONLY when
highly confident the evidence has 'no clear connection / diverts attention' (official def).
CHEAP-FIRST: run `oof` first to measure FALSE-POSITIVE rate + recall on the gold Misleading
rows BEFORE spending on test. Leak-safe: few-shot uses GENERIC hand-written illustrations
(NOT dataset Misleading rows), uniform across oof/test. Concurrent + incrementally cached.
Run: python -m esg.build_misleading oof [conf]  |  python -m esg.build_misleading test [conf]"""
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.data_utils import RUNS_DIR, SUB_DIR, SUBMISSION_COLS, load_labeled, load_split, validate_submission
from esg.exp_evno import feat_score
from esg.llm_api import load_keys
from esg.metric import task_f1

CONF = 80            # min judge confidence (0-100) to flag Misleading
MODEL = "gpt-5.5"
HYBRID = "sub_hybrid_best_nohier.csv"

SYSTEM = (
    "你是 ESG 永續承諾驗證的資深稽核員,只負責判斷『佐證品質 evidence_quality』。"
    "你的核心任務:在『非常確定』時,找出 Misleading 的句子。"
    "官方定義:Misleading = 佐證(無論真假)與承諾『沒有明確關聯』,或像是在『轉移注意力』。"
    "重要:絕大多數有佐證的句子是 Clear 或 Not Clear;Misleading 極為罕見(全體 < 2%)。"
    "你必須極度保守 —— 只有當佐證明顯與承諾脫節、答非所問、或轉移焦點時才判 Misleading。"
    "只要佐證與承諾主題有合理關聯(即使資訊不足),一律判 Clear(充分)或 Not Clear(流於表面)。"
    "寧可漏判,不可錯判。confidence 反映你對『這確實是 Misleading』的把握(0-100)。"
)
FEWSHOT = (
    "判斷示例(僅供理解概念,非實際題目):\n"
    "[Clear] 「我們承諾2030年較2020年減碳50%,2023年已減18%並通過SBTi審查。」"
    "→ 佐證直接支持減碳承諾。\n"
    "[Not Clear] 「我們致力降低環境衝擊,持續推動各項永續措施。」"
    "→ 與承諾同主題但空泛、無具體佐證。\n"
    "[Misleading] 「我們承諾2030年達成淨零排放;本公司連續三年獲選最佳企業雇主,並擴大員工培訓預算。」"
    "→ 佐證(雇主獎、培訓)與淨零排放承諾毫無關聯,轉移焦點。\n"
    "[Misleading] 「我們致力保護水資源;去年公司營收成長12%,股東權益報酬率創新高。」"
    "→ 佐證(營收、ROE)與水資源承諾無連結,答非所問。\n"
)
USER = (FEWSHOT + "\n待判斷的『實際句子』:「{t}」\n\n"
        "輸出 JSON:{{\"label\":\"Clear|Not Clear|Misleading\",\"confidence\":0-100整數,\"reason\":\"...\"}}。"
        "記住:只有極確定佐證與承諾脫節/轉移焦點才判 Misleading。")


def get_gpt():
    keys = load_keys()
    k = keys.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    from openai import OpenAI
    return OpenAI(api_key=k)


def judge_one(client, t):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(t=str(t)[:800])}]
    kw = dict(model=MODEL, messages=msgs, response_format={"type": "json_object"})
    try:
        r = client.chat.completions.create(temperature=0, **kw)
    except Exception:
        r = client.chat.completions.create(**kw)
    o = json.loads(r.choices[0].message.content)
    return {"label": str(o.get("label", "")).strip(),
            "confidence": float(o.get("confidence", 0) or 0),
            "reason": str(o.get("reason", ""))[:200]}


def judge(ids, texts, cache_path):
    cache = json.loads(Path(cache_path).read_text(encoding="utf-8")) if Path(cache_path).exists() else {}
    todo = [(str(i), t) for i, t in zip(ids, texts) if str(i) not in cache]
    print(f"judging {len(todo)} rows ({len(ids) - len(todo)} cached) with {MODEL}", flush=True)
    client = get_gpt()
    lock = threading.Lock(); done = [0]

    def work(rid_t):
        rid, t = rid_t
        try:
            res = judge_one(client, t)
        except Exception as e:
            res = {"label": "", "confidence": 0, "reason": "", "err": str(e)[:100]}
        with lock:
            cache[rid] = res; done[0] += 1
            if done[0] % 50 == 0 or done[0] == len(todo):
                Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                print(f"  GPT {done[0]}/{len(todo)}", flush=True)

    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(work, todo))
    Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    labels = [cache[str(i)]["label"] for i in ids]
    confs = [cache[str(i)]["confidence"] for i in ids]
    return labels, confs


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "oof"
    conf_th = float(sys.argv[2]) if len(sys.argv) > 2 else CONF
    df = load_labeled().reset_index(drop=True)

    if target == "oof":
        mask = df["evidence_status"].to_numpy() == "Yes"   # gold evidence=Yes => quality active
        sub = df[mask].reset_index(drop=True)
        labels, confs = judge(sub["id"].tolist(), sub["data"].tolist(), RUNS_DIR / "misleading_oof_gpt.json")
        flag = np.array([(l == "Misleading") and (c >= conf_th) for l, c in zip(labels, confs)])
        gold = sub["evidence_quality"].to_numpy()
        n_mis_total = int((df["evidence_quality"] == "Misleading").sum())
        tp = int(((gold == "Misleading") & flag).sum())
        fp = int(flag.sum()) - tp
        prec = tp / max(int(flag.sum()), 1)
        P = parts(df, "oof"); fsc = feat_score(df["data"])
        v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
        q = v12["evidence_quality"].to_numpy().copy()
        base = task_f1(df["evidence_quality"], q, "evidence_quality", "with_na")
        q_sub = q[mask].copy(); q_sub[flag] = "Misleading"; q[mask] = q_sub
        new = task_f1(df["evidence_quality"], q, "evidence_quality", "with_na")
        print(f"\n=== OOF Misleading diagnostic (conf>={conf_th}) ===")
        print(f"evidence=Yes rows judged = {len(sub)} | gold Misleading total = {n_mis_total}")
        print(f"flagged Misleading = {int(flag.sum())}  (TP={tp} FP={fp} precision={prec:.2f})")
        print(f"recall on gold Misleading = {tp}/{n_mis_total}")
        print(f"quality F1: base {base:.4f} -> flip {new:.4f}  (delta {new - base:+.4f})  weighted {(new-base)*0.35:+.5f}")
        ok = (new - base) > 0 and fp <= tp
        print(f"VERDICT: {'PROMISING -> proceed to test' if ok else 'FP-dominated -> Misleading route DEAD, do not spend slot'}")
        for i in np.where(flag)[0]:
            print(f"  [{'TP' if gold[i]=='Misleading' else 'FP'}] conf={confs[i]:.0f} gold={gold[i]} :: {sub.iloc[i]['data'][:90]}")
        return

    te = load_split("test")
    hyb = pd.read_csv(SUB_DIR / HYBRID, keep_default_na=False, dtype=str)
    assert (te["id"].astype(str).to_numpy() == hyb["id"].to_numpy()).all()
    ev_yes = hyb["evidence_status"].to_numpy() == "Yes"
    idx = np.where(ev_yes)[0]
    labels, confs = judge(te.iloc[idx]["id"].tolist(), te.iloc[idx]["data"].tolist(), RUNS_DIR / "misleading_test_gpt.json")
    flag = np.array([(l == "Misleading") and (c >= conf_th) for l, c in zip(labels, confs)])
    print(f"\ntest evidence=Yes judged = {len(idx)} | flagged Misleading = {int(flag.sum())}")
    q = hyb["evidence_quality"].to_numpy().copy()
    for j, i in zip(np.where(flag)[0], idx[flag]):
        print(f"  flip id={te.iloc[i]['id']} conf={confs[j]:.0f} :: {te.iloc[i]['data'][:90]}")
        q[i] = "Misleading"
    n_flip = int(flag.sum())
    if n_flip == 0:
        print("0 flips -> nothing to submit; hybrid stays."); return
    sub = hyb.copy(); sub["evidence_quality"] = q
    out = sub[SUBMISSION_COLS]
    probs = [p for p in validate_submission(out) if not p.startswith("hierarchy")]
    if probs:
        print("format problems:", probs); return
    (SUB_DIR / "sub_misleading.csv").write_text(out.to_csv(index=False), encoding="utf-8")
    print(f"wrote sub_misleading.csv ({n_flip} quality->Misleading flips; all else = hybrid)")


if __name__ == "__main__":
    main()
