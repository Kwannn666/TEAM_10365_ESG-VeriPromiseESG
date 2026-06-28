"""V21 = GPT-5.5 SPAN-GROUNDED evidence extractor (precision flip, not Yes/No voting).
Distinct from V20-A: instead of asking GPT "is there evidence?" (it over-answers Yes),
we make GPT EXTRACT a concrete evidence span (year/percent/KPI/program/result/resource/
verification-method/verifiable-progress). If it cannot extract a concrete span, the
evidence is genuinely No — grounding the judgment in extractable specifics is harder to
hallucinate than an abstract label.

Base = V18. Candidate pool = rows where V18 still predicts evidence=Yes AND encoder
low-confidence AND >=1 non-GPT source (Sonnet/Haiku/encoder) says No. Flip evidence
Yes->No (quality=N/A) ONLY when GPT has_concrete_evidence=false AND confidence>=0.75.
Touches ONLY evidence. Build iff OOF incremental over V18 > +0.0005 AND evidence F1 up
AND quality not down AND test flips reasonable (<~20). Run: python -m esg.build_v21_span"""
import json
import os
from pathlib import Path

import numpy as np

from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.llm_api import load_keys
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]
MODEL = "gpt-5.5"
ENC_LOW = 0.75       # V18 evidence=Yes but encoder prob-Yes below this = "low confidence"
GPT_CONF = 0.75      # flip only when GPT is confident there is NO concrete evidence
CAND_GUARD = 500     # cost guard: abort if candidate pool exceeds this (confirm first)

SYS = ("你是 ESG 永續報告分析專家。判斷一個繁體中文句子是否包含『具體、可驗證的證據』"
       "支持其永續主張。具體證據＝可指認的：年份、百分比、量化 KPI、已執行的專案/制度/"
       "行動方案、已完成成果、投入資源、查核/驗證方法、可驗證進度。僅有空泛承諾/理念/"
       "願景而無上述具體項目者＝無具體證據。抽取你找到的具體證據片段（無則留空）。只輸出 JSON。")
USER = ('句子：「{t}」\n輸出 JSON：{{"has_concrete_evidence": true或false, '
        '"evidence_span": "具體證據片段，無則空字串", "confidence": 0.0到1.0, "reason": "簡短理由"}}')


def get_gpt():
    keys = load_keys()
    k = keys.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not k:
        return None
    from openai import OpenAI
    return OpenAI(api_key=k)


def v18_of(df, P, fsc, son, hai):
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    return v18


def cand_mask(v18, enc2, ids, son, hai):
    ev = v18["evidence_status"].to_numpy()
    son_no = np.array([son.get(str(i), {}).get("evidence_status") == "No" for i in ids])
    hai_no = np.array([hai.get(str(i), {}).get("evidence_status") == "No" for i in ids])
    no_src = son_no | hai_no | (enc2 < 0.5)
    return (ev == "Yes") & (enc2 < ENC_LOW) & no_src


def extract(client, ids, texts, mask, cache_path):
    cache = json.loads(Path(cache_path).read_text(encoding="utf-8")) if Path(cache_path).exists() else {}
    todo = [(str(i), t) for i, t, m in zip(ids, texts, mask) if m and str(i) not in cache]
    for n, (rid, t) in enumerate(todo, 1):
        kw = dict(model=MODEL, response_format={"type": "json_object"},
                  messages=[{"role": "system", "content": SYS},
                            {"role": "user", "content": USER.format(t=str(t)[:1400])}])
        try:
            r = client.chat.completions.create(temperature=0, **kw)
        except Exception:
            r = client.chat.completions.create(**kw)
        try:
            o = json.loads(r.choices[0].message.content)
            cache[rid] = {"has": bool(o.get("has_concrete_evidence")),
                          "conf": float(o.get("confidence", 0.5)),
                          "span": str(o.get("evidence_span", ""))[:200]}
        except Exception as e:
            cache[rid] = {"has": True, "conf": 0.0, "err": str(e)[:80]}
        if n % 20 == 0 or n == len(todo):
            Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"  GPT {n}/{len(todo)}", flush=True)
    Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache


def apply_flip(v18, ids, mask, gpt):
    out = v18.reset_index(drop=True).copy()
    E = out["evidence_status"].to_numpy().copy()
    Q = out["evidence_quality"].to_numpy().copy()
    n = 0
    for i, rid in enumerate(ids):
        if not mask[i]:
            continue
        g = gpt.get(str(rid))
        if g and (g.get("has") is False) and g.get("conf", 0) >= GPT_CONF:
            E[i] = "No"; Q[i] = NA; n += 1
    out["evidence_status"], out["evidence_quality"] = E, Q
    return out, n


def main():
    df = load_labeled().reset_index(drop=True)
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v18 = v18_of(df, P, fsc, son, hai)
    base = weighted_score(df, v18, "with_na")[0]
    m = cand_mask(v18, P[6], df["id"].tolist(), son, hai)

    te = load_split("test"); TP = parts(te, "te"); tfsc = feat_score(te["data"])
    s_t, h_t = load_lab("llm_fewshot_test_sonnet.json"), load_lab("llm_fewshot_test_haiku.json")
    v18_te = v18_of(te, TP, tfsc, s_t, h_t)
    m_te = cand_mask(v18_te, TP[6], te["id"].tolist(), s_t, h_t)

    print(f"V18 OOF base = {base:.5f}")
    print(f"V21 candidate pool (V18 ev=Yes & enc<{ENC_LOW} & >=1 No-source): "
          f"OOF={int(m.sum())}, test={int(m_te.sum())} (= GPT span calls)")

    client = get_gpt()
    if client is None:
        print("\nNO OPENAI_API_KEY — preview only.")
        return
    if int(m.sum()) + int(m_te.sum()) > CAND_GUARD:
        print(f"\n-> candidate pool {int(m.sum()+m_te.sum())} > guard {CAND_GUARD}; aborting to confirm cost first.")
        return

    print("\nextracting evidence spans on OOF candidates via GPT-5.5...")
    g_oof = extract(client, df["id"].tolist(), df["data"].tolist(), m, "runs/gpt_span_oof.json")
    full, n_oof = apply_flip(v18, df["id"].tolist(), m, g_oof)
    inc = weighted_score(df, full, "with_na")[0] - base
    ef0 = task_f1(df["evidence_status"], v18["evidence_status"], "evidence_status", "with_na")
    ef = task_f1(df["evidence_status"], full["evidence_status"], "evidence_status", "with_na")
    qf0 = task_f1(df["evidence_quality"], v18["evidence_quality"], "evidence_quality", "with_na")
    qf = task_f1(df["evidence_quality"], full["evidence_quality"], "evidence_quality", "with_na")
    print(f"\nGPT flipped {n_oof} OOF rows (has_concrete=false & conf>={GPT_CONF})")
    print(f"OOF incremental over V18 = {inc:+.5f}")
    print(f"  evidence_status  F1 {ef0:.4f} -> {ef:.4f}  ({ef-ef0:+.4f})")
    print(f"  evidence_quality F1 {qf0:.4f} -> {qf:.4f}  ({qf-qf0:+.4f})")
    # precision of GPT's flips vs gold
    g = df["evidence_status"].to_numpy()
    ch = (full["evidence_status"].to_numpy() == "No") & (v18["evidence_status"].to_numpy() == "Yes")
    if ch.sum():
        ok = int((g[ch] == "No").sum())
        print(f"  GPT flip precision (gold=No): {ok}/{int(ch.sum())} = {ok/ch.sum():.1%}")

    ok_accept = inc > 0.0005 and ef > ef0 and qf >= qf0 - 1e-9
    if not ok_accept:
        print(f"\n-> fails acceptance (need inc>+0.0005 & evF1 up & qF1 not down). Do NOT upload V21; V18 stays best.")
        return

    print("\n-> ACCEPT. Extracting test spans + building submission...")
    g_te = extract(client, te["id"].tolist(), te["data"].tolist(), m_te, "runs/gpt_span_test.json")
    sub, n_te = apply_flip(v18_te, te["id"].tolist(), m_te, g_te)
    sub = sub.reset_index(drop=True)
    print(f"test flipped {n_te} rows")
    if n_te > 25:
        print(f"-> test flips {n_te} > 25 (unreasonably many for this conservative rule); NOT uploading. V18 stays.")
        return
    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in TASKS:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v21_span_evidence.csv")
    print("UPLOAD: if public > V18 0.6313020 keep V21, else re-upload sub_v18_committee_evidence_only.csv.")


if __name__ == "__main__":
    main()
