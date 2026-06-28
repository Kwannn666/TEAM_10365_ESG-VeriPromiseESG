"""V20-A = GPT evidence ADJUDICATOR (precision filter on V18's extra evidence flips).
NOT full voting. V18 added evidence Yes->No flips via the Sonnet/Haiku/encoder 2/3
committee, but they transferred at only ~half (OOF +0.0017 -> public +0.0008) because
~59% are wrong (Sonnet & Haiku share blind spots). GPT is an INDEPENDENT model family:
we ask it to re-judge ONLY those committee flips. Keep the flip if GPT=No; revert to
V12 (evidence=Yes, restore clarity) if GPT=Yes. Cheap: ~one call per committee flip.

Base = V18. Touches ONLY evidence (+cascaded quality). Build iff OOF incremental over
V18 > +0.0005 AND evidence F1 up AND quality not down AND test changes reasonable.
If no OPENAI_API_KEY: prints a COST PREVIEW (how many calls) and exits.
Run: python -m esg.build_v20_adjudicator"""
import json
import os
from pathlib import Path

import numpy as np

from esg.build_v5 import BLEND
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import NA, SUB_DIR, load_labeled, load_split, write_submission
from esg.exp_evno import feat_score
from esg.llm_api import load_keys
from esg.make_submission import norm_text
from esg.metric import task_f1, weighted_score

TASKS = ["promise_status", "evidence_status", "evidence_quality", "verification_timeline"]
MODEL = "gpt-5.5"   # user-referenced; change to an available OpenAI model id if this errors
CONF_TAU = 60       # conservative policy: GPT=Yes with confidence < this is NOT trusted to revert

SYS = ("你是 ESG 永續報告標註專家。判斷一個繁體中文句子的 evidence_status："
       "句子在陳述永續承諾/主張時，是否同時提供支持該主張的『具體證據』"
       "（數據、量化目標、已執行的方案/制度、認證、具體作為）。"
       "有具體證據→Yes；僅有承諾/理念宣示而無具體佐證→No。只輸出 JSON。")
USER = '句子：「{t}」\n輸出 JSON：{{"evidence_status":"Yes"或"No","confidence":0到100整數}}'


def get_gpt():
    keys = load_keys()
    k = keys.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not k:
        return None
    from openai import OpenAI
    return OpenAI(api_key=k)


def v18_of(df, P, fsc, sonnet, haiku):
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], sonnet, haiku,
                               do_pro=False, do_ev=True)
    return v12, v18


def extra_flip_mask(v12, v18):
    return (v12["evidence_status"].to_numpy() == "Yes") & (v18["evidence_status"].to_numpy() == "No")


def adjudicate(client, ids, texts, mask, cache_path):
    cache = json.loads(Path(cache_path).read_text(encoding="utf-8")) if Path(cache_path).exists() else {}
    todo = [(str(i), t) for i, t, m in zip(ids, texts, mask) if m and str(i) not in cache]
    for n, (rid, t) in enumerate(todo, 1):
        msgs = [{"role": "system", "content": SYS},
                {"role": "user", "content": USER.format(t=str(t)[:1200])}]
        kw = dict(model=MODEL, messages=msgs, response_format={"type": "json_object"})
        try:                                            # GPT-5 series may reject temperature override
            r = client.chat.completions.create(temperature=0, **kw)
        except Exception:
            r = client.chat.completions.create(**kw)
        try:
            o = json.loads(r.choices[0].message.content)
            cache[rid] = {"evidence_status": o.get("evidence_status"),
                          "confidence": int(o.get("confidence", 50))}
        except Exception as e:
            cache[rid] = {"evidence_status": None, "confidence": 0, "err": str(e)[:80]}
        if n % 10 == 0 or n == len(todo):
            Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"  GPT {n}/{len(todo)}", flush=True)
    Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache


def apply_policy(v12, v18, ids, mask, gpt, conservative):
    """Revert V18 evidence flip back to V12 where GPT says Yes (i.e. flip was wrong).
    conservative=True: only revert when GPT=Yes AND confidence>=CONF_TAU."""
    out = v18.reset_index(drop=True).copy()
    E = out["evidence_status"].to_numpy().copy()
    Q = out["evidence_quality"].to_numpy().copy()
    v12E = v12["evidence_status"].to_numpy(); v12Q = v12["evidence_quality"].to_numpy()
    n_rev = 0
    for i, rid in enumerate(ids):
        if not mask[i]:
            continue
        g = gpt.get(str(rid))
        if not g or g.get("evidence_status") != "Yes":
            continue
        if conservative and g.get("confidence", 0) < CONF_TAU:
            continue
        E[i] = v12E[i]; Q[i] = v12Q[i]; n_rev += 1   # revert to V12
    out["evidence_status"], out["evidence_quality"] = E, Q
    return out, n_rev


def main():
    df = load_labeled().reset_index(drop=True)
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12, v18 = v18_of(df, P, fsc, son, hai)
    mask = extra_flip_mask(v12, v18)
    base = weighted_score(df, v18, "with_na")[0]

    te = load_split("test"); TP = parts(te, "te"); tfsc = feat_score(te["data"])
    s_t, h_t = load_lab("llm_fewshot_test_sonnet.json"), load_lab("llm_fewshot_test_haiku.json")
    v12_te, v18_te = v18_of(te, TP, tfsc, s_t, h_t)
    mask_te = extra_flip_mask(v12_te, v18_te)

    print(f"V18 OOF base = {base:.5f}")
    print(f"V18 extra evidence flips to adjudicate: OOF={int(mask.sum())}, test={int(mask_te.sum())} "
          f"(total {int(mask.sum()+mask_te.sum())} GPT calls, model={MODEL})")

    client = get_gpt()
    if client is None:
        print("\nNO OPENAI_API_KEY in .secrets/api_keys.env — COST PREVIEW ONLY.")
        print(f"Add a line `OPENAI_API_KEY=sk-...` to .secrets/api_keys.env, then re-run.")
        print(f"This will make ~{int(mask.sum()+mask_te.sum())} short JSON classification calls.")
        return

    print("\nadjudicating OOF flips via GPT...")
    g_oof = adjudicate(client, df["id"].tolist(), df["data"].tolist(), mask, "runs/gpt_adjudicator_oof.json")

    for cons in (False, True):
        full, nrev = apply_policy(v12, v18, df["id"].tolist(), mask, g_oof, cons)
        inc = weighted_score(df, full, "with_na")[0] - base
        ef = task_f1(df["evidence_status"], full["evidence_status"], "evidence_status", "with_na")
        qf = task_f1(df["evidence_quality"], full["evidence_quality"], "evidence_quality", "with_na")
        ef0 = task_f1(df["evidence_status"], v18["evidence_status"], "evidence_status", "with_na")
        qf0 = task_f1(df["evidence_quality"], v18["evidence_quality"], "evidence_quality", "with_na")
        tag = "conservative" if cons else "trust_gpt   "
        print(f"[{tag}] reverted {nrev}/{int(mask.sum())}  incOverV18={inc:+.5f}  "
              f"evF1 {ef0:.4f}->{ef:.4f}  qF1 {qf0:.4f}->{qf:.4f}")

    # choose best policy by OOF incremental that also keeps quality not-down
    cands = []
    for cons in (False, True):
        full, nrev = apply_policy(v12, v18, df["id"].tolist(), mask, g_oof, cons)
        inc = weighted_score(df, full, "with_na")[0] - base
        ef = task_f1(df["evidence_status"], full["evidence_status"], "evidence_status", "with_na")
        qf = task_f1(df["evidence_quality"], full["evidence_quality"], "evidence_quality", "with_na")
        ef0 = task_f1(df["evidence_status"], v18["evidence_status"], "evidence_status", "with_na")
        qf0 = task_f1(df["evidence_quality"], v18["evidence_quality"], "evidence_quality", "with_na")
        ok = inc > 0.0005 and ef > ef0 and qf >= qf0 - 1e-9
        cands.append((inc, cons, ok))
    cands.sort(reverse=True)
    inc, cons, ok = cands[0]
    if not ok:
        print(f"\n-> best policy inc={inc:+.5f} fails acceptance (need >+0.0005 & evF1 up & qF1 not down). "
              f"Do NOT upload V20-A; V18 stays best.")
        return

    print(f"\n-> ACCEPT policy={'conservative' if cons else 'trust_gpt'} (OOF inc {inc:+.5f}). Building test...")
    g_te = adjudicate(client, te["id"].tolist(), te["data"].tolist(), mask_te, "runs/gpt_adjudicator_test.json")
    sub, nrev_te = apply_policy(v12_te, v18_te, te["id"].tolist(), mask_te, g_te, cons)
    sub = sub.reset_index(drop=True)
    print(f"test: reverted {nrev_te}/{int(mask_te.sum())} V18 flips back to V12")
    lab = {norm_text(d): i for d, i in zip(df["data"], df.index)}
    for pos, d in enumerate(te["data"]):
        j = lab.get(norm_text(d))
        if j is not None:
            for col in TASKS:
                sub.iloc[pos, sub.columns.get_loc(col)] = df.iloc[j][col]
    write_submission(sub, SUB_DIR / "sub_v20a_gpt_adjudicator.csv")
    print("UPLOAD: if public > V18 0.6313020 keep V20-A, else re-upload sub_v18_committee_evidence_only.csv.")


if __name__ == "__main__":
    main()
