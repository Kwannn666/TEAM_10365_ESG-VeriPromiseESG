"""V22 = GPT quality-RESCUE (inverse of V21): recover rows wrongly cascaded to
evidence_quality=N/A. Base = V18. Candidate = promise=Yes & evidence_status=No (so
quality=N/A) where >=2 of {encoder, Sonnet, Haiku} actually support evidence=Yes
(i.e. the No might be wrong). GPT extracts a concrete evidence span AND judges clarity;
if has_concrete_evidence=true & clarity in {Clear, Not Clear} & confidence>=0.75 we
ADOPT evidence_status=Yes + that clarity. Never touches promise/timeline/Misleading.
Build iff OOF over V18 > +0.0020. No OPENAI_API_KEY -> cost preview only.
Run: python -m esg.build_v22_quality"""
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
CONF = 0.75
CAND_GUARD = 400

SYS = ("你是 ESG 永續報告標註專家。給你一個繁體中文承諾句，請判斷它是否附有『具體、可驗證的證據』"
       "（年份、百分比、KPI、已執行的方案/制度、成果、投入資源、查核方法）。若有，請抽取證據片段，"
       "並評估該證據的清晰度：Clear＝語意明確可驗證；Not Clear＝模糊、連結不明、細節不足。只輸出 JSON。")
USER = ('句子：「{t}」\n輸出 JSON：{{"has_concrete_evidence": true或false, "evidence_span": "片段或空字串", '
        '"clarity": "Clear"或"Not Clear", "confidence": 0.0到1.0}}')


def get_gpt():
    k = load_keys().get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not k:
        return None
    from openai import OpenAI
    return OpenAI(api_key=k)


def v18_of(df, P, fsc, son, hai):
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    return v18.reset_index(drop=True)


def cand_mask(v18, enc2, ids, son, hai):
    pro = v18["promise_status"].to_numpy(); ev = v18["evidence_status"].to_numpy()
    s_y = np.array([son.get(str(i), {}).get("evidence_status") == "Yes" for i in ids])
    h_y = np.array([hai.get(str(i), {}).get("evidence_status") == "Yes" for i in ids])
    votes_yes = (enc2 > 0.5).astype(int) + s_y.astype(int) + h_y.astype(int)
    return (pro == "Yes") & (ev == "No") & (votes_yes >= 2)


def extract(client, ids, texts, mask, path):
    cache = json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}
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
                          "clarity": o.get("clarity"), "conf": float(o.get("confidence", 0.5))}
        except Exception as e:
            cache[rid] = {"has": False, "clarity": None, "conf": 0.0, "err": str(e)[:60]}
        if n % 20 == 0 or n == len(todo):
            Path(path).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"  GPT {n}/{len(todo)}", flush=True)
    Path(path).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache


def apply_rescue(v18, ids, mask, gpt):
    out = v18.reset_index(drop=True).copy()
    E = out["evidence_status"].to_numpy().copy(); Q = out["evidence_quality"].to_numpy().copy()
    n = 0
    for i, rid in enumerate(ids):
        if not mask[i]:
            continue
        g = gpt.get(str(rid))
        if g and g.get("has") and g.get("clarity") in ("Clear", "Not Clear") and g.get("conf", 0) >= CONF:
            E[i] = "Yes"; Q[i] = g["clarity"]; n += 1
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
    print(f"V22 candidate pool (promise=Yes & evidence=No & >=2 sources say Yes): "
          f"OOF={int(m.sum())}, test={int(m_te.sum())} (GPT calls)")
    client = get_gpt()
    if client is None:
        print("NO OPENAI_API_KEY — preview only.")
        return
    if int(m.sum()) + int(m_te.sum()) > CAND_GUARD:
        print(f"-> pool > {CAND_GUARD}; aborting to confirm cost.")
        return

    print("extracting evidence span + clarity on OOF candidates...")
    g_oof = extract(client, df["id"].tolist(), df["data"].tolist(), m, "runs/gpt_quality_oof.json")
    full, n_oof = apply_rescue(v18, df["id"].tolist(), m, g_oof)
    inc = weighted_score(df, full, "with_na")[0] - base
    e0 = task_f1(df["evidence_status"], v18["evidence_status"], "evidence_status", "with_na")
    e1 = task_f1(df["evidence_status"], full["evidence_status"], "evidence_status", "with_na")
    q0 = task_f1(df["evidence_quality"], v18["evidence_quality"], "evidence_quality", "with_na")
    q1 = task_f1(df["evidence_quality"], full["evidence_quality"], "evidence_quality", "with_na")
    print(f"\nrescued {n_oof} OOF rows")
    print(f"OOF incremental over V18 = {inc:+.5f}")
    print(f"  evidence_status  F1 {e0:.4f} -> {e1:.4f}  ({e1-e0:+.4f})")
    print(f"  evidence_quality F1 {q0:.4f} -> {q1:.4f}  ({q1-q0:+.4f})")
    if inc <= 0.0020:
        print("-> <= +0.0020. Do NOT produce submission; V18 stays best.")
        return
    print("-> PASS. building test...")
    g_te = extract(client, te["id"].tolist(), te["data"].tolist(), m_te, "runs/gpt_quality_test.json")
    sub, n_te = apply_rescue(v18_te, te["id"].tolist(), m_te, g_te)
    sub = sub.reset_index(drop=True)
    print(f"test rescued {n_te} rows")
    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in TASKS:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v22_quality_rescue.csv")


if __name__ == "__main__":
    main()
