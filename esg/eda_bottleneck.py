"""Bottleneck-focused EDA (no new models). Writes paper/EDA_bottleneck.md (UTF-8)
+ paper/eda/*.png. Five analyses on train/val/OOF only; any candidate rule must
be nested-CV validated before touching test. Run: python -m esg.eda_bottleneck"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from transformers import AutoTokenizer

from esg.build_v5 import BLEND, FROZEN, llm_arrays, mix
from esg.cascade import assemble
from esg.data_utils import (ACTIVE_CLASSES, NA, ROOT, TASKS, load_labeled,
                            load_split)
from esg.metric import task_f1

EDADIR = ROOT / "paper" / "eda"
EDADIR.mkdir(parents=True, exist_ok=True)
W = (0.0, 0.45, 0.15, 0.30)
EV_TAU = 0.40
md = []  # markdown accumulator

VAGUE = ["持續", "推動", "深化", "落實", "致力", "努力", "積極", "強化", "完善", "優化", "穩健", "兼顧"]
KPI = ["目標", "減少", "降低", "提高", "達成", "減量", "增加", "比率", "百分", "％", "%"]
MONEY = ["億", "萬", "元", "噸", "公噸", "kg", "MW", "度", "兆"]
TL_KW = ["年", "年底", "年內", "兩年", "三年", "五年", "十年", "季", "月", "短期", "中期", "長期", "近期", "未來", "預計", "截至", "之前", "已"]
BIGCLAIM = ["淨零", "碳中和", "減碳", "永續", "ESG", "再生能源", "RE100", "SBTi", "循環經濟", "脫碳", "綠色", "氣候"]


def add(s=""):
    md.append(s)


def count_any(series, words):
    pat = "|".join(re.escape(w) for w in words)
    return series.str.contains(pat, regex=True).mean()


# ---------- v10 OOF predictions ----------
def v10_oof(df):
    Z = [np.load(f"runs/{b}.npz") for b in BLEND]
    avg = lambda k: np.mean([z[k] for z in Z], axis=0)
    oof = json.loads(open("runs/llm_fewshot_oof_sonnet.json", encoding="utf-8").read())
    o1, o2, otl, oq = llm_arrays(oof, df["id"].tolist())
    enc2 = avg("oof_p2")
    p1 = mix(avg("oof_p1"), o1, W[0])
    p2 = np.where(np.abs(enc2 - 0.5) > EV_TAU, enc2, mix(enc2, o2, W[1]))
    ptl = mix(avg("oof_ptl"), otl, W[2])
    pq = mix(avg("oof_pq"), oq, W[3])
    return assemble(df["id"], p1, p2, ptl, pq, *FROZEN)


# ---------- 1. label distribution ----------
def a1_label_dist(tr, va):
    add("## 1. Train / Val 標籤分布\n")
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for ax, task in zip(axes, TASKS):
        cls = ACTIVE_CLASSES[task] + ([NA] if task != "promise_status" else [])
        tc = tr[task].value_counts()
        vc = va[task].value_counts()
        add(f"### {task}\n")
        add("| label | train | train% | val | val% |")
        add("|---|---|---|---|---|")
        for c in cls:
            t, v = int(tc.get(c, 0)), int(vc.get(c, 0))
            flag = " ⚠少數" if t <= 40 else ""
            add(f"| {c}{flag} | {t} | {t/len(tr)*100:.1f}% | {v} | {v/len(va)*100:.1f}% |")
        add("")
        x = np.arange(len(cls))
        ax.bar(x - 0.2, [tc.get(c, 0) for c in cls], 0.4, label="train")
        ax.bar(x + 0.2, [vc.get(c, 0) for c in cls], 0.4, label="val")
        ax.set_xticks(x); ax.set_xticklabels([c[:10] for c in cls], rotation=30, ha="right", fontsize=8)
        ax.set_title(task); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(EDADIR / "01_label_dist.png", dpi=110); plt.close()
    add("![label dist](eda/01_label_dist.png)\n")
    add("> **瓶頸**:Misleading 全 2000 筆僅 3 筆(train 1 / val 1)、within_2_years 僅 34 筆 — Macro-F1 對稀有類等權,這兩類主導分數上限。\n")


# ---------- 2. unlabeled dist comparison ----------
def a2_unlabeled(tr, va, te):
    add("## 2. Train / Val / Test 無標籤分布比較\n")
    splits = {"train": tr, "val": va, "test": te}
    add("### 文本長度(字元)")
    add("| split | mean | median | p95 | max |")
    add("|---|---|---|---|---|")
    for n, d in splits.items():
        L = d["data"].str.len()
        add(f"| {n} | {L.mean():.0f} | {L.median():.0f} | {L.quantile(.95):.0f} | {L.max()} |")
    add("")
    feats = {"year(20xx)": r"20[2-6]\d", "percent": r"[%％]", "number": r"\d"}
    word_feats = {"KPI": KPI, "money/unit": MONEY, "vague": VAGUE,
                  "timeline_kw": TL_KW, "ESG_bigclaim": BIGCLAIM}
    add("### 特徵出現比例(含該特徵的段落佔比）")
    add("| feature | train | val | test | shift? |")
    add("|---|---|---|---|---|")
    rows = {}
    for fn, pat in feats.items():
        vals = {n: d["data"].str.contains(pat, regex=True).mean() for n, d in splits.items()}
        rows[fn] = vals
    for fn, words in word_feats.items():
        vals = {n: count_any(d["data"], words) for n, d in splits.items()}
        rows[fn] = vals
    for fn, vals in rows.items():
        shift = max(vals.values()) - min(vals.values())
        flag = " ⚠" if shift > 0.07 else ""
        add(f"| {fn} | {vals['train']*100:.1f}% | {vals['val']*100:.1f}% | {vals['test']*100:.1f}% | {shift*100:.1f}pt{flag} |")
    add("")
    fig, ax = plt.subplots(figsize=(11, 5))
    fnames = list(rows.keys()); x = np.arange(len(fnames))
    for i, n in enumerate(["train", "val", "test"]):
        ax.bar(x + (i-1)*0.27, [rows[f][n]*100 for f in fnames], 0.27, label=n)
    ax.set_xticks(x); ax.set_xticklabels(fnames, rotation=30, ha="right"); ax.set_ylabel("% rows")
    ax.legend(); ax.set_title("Feature occurrence: train/val/test")
    plt.tight_layout(); plt.savefig(EDADIR / "02_feature_shift.png", dpi=110); plt.close()
    add("![feature shift](eda/02_feature_shift.png)\n")
    add("> shift>7pt 標 ⚠;若 timeline_kw 在 train/val/test 有 shift,正可解釋 timeline logit-bias 為何在 public 失效。\n")


# ---------- 3. v10 OOF error analysis ----------
def a3_errors(df, pred):
    add("## 3. v10 OOF 錯誤分析\n")
    t = df.set_index(df["id"].astype(str))
    p = pred.set_index(pred["id"].astype(str)).loc[t.index]
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    for ax, task in zip(axes, TASKS):
        labels = ACTIVE_CLASSES[task] + ([NA] if task != "promise_status" else [])
        yt, yp = t[task].astype(str), p[task].astype(str)
        add(f"### {task} — per-label P/R/F1")
        add("| label | precision | recall | f1 | support |")
        add("|---|---|---|---|---|")
        pr, rc, f1, sup = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=0)
        for i, c in enumerate(labels):
            add(f"| {c} | {pr[i]:.3f} | {rc[i]:.3f} | {f1[i]:.3f} | {int(sup[i])} |")
        add(f"\nmacro-F1 (with_na) = **{task_f1(yt, yp, task, 'with_na'):.4f}**\n")
        cm = confusion_matrix(yt, yp, labels=labels)
        # top error
        errs = [(labels[i], labels[j], cm[i, j]) for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j] > 0]
        errs.sort(key=lambda x: -x[2])
        if errs:
            add("top errors (true→pred): " + ", ".join(f"{a}→{b}({n})" for a, b, n in errs[:3]) + "\n")
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
        ax.set_xticklabels([c[:8] for c in labels], rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels([c[:8] for c in labels], fontsize=7)
        ax.set_xlabel("pred"); ax.set_ylabel("true"); ax.set_title(task, fontsize=9)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max()/2 else "black")
    plt.tight_layout(); plt.savefig(EDADIR / "03_confusion.png", dpi=110); plt.close()
    add("![confusion](eda/03_confusion.png)\n")
    # clarity / Misleading deep-dive
    cl = df[df.evidence_status == "Yes"]
    pcl = p.loc[cl["id"].astype(str)]
    add("### 清晰度深掘(evidence=Yes 列)")
    add(f"- 真實 Misleading: {int((cl.evidence_quality=='Misleading').sum())} 筆;v10 預測 Misleading: {int((pcl.evidence_quality=='Misleading').sum())} 筆(系統設計為不預測 Misleading)")
    add(f"- 真實 Not Clear: {int((cl.evidence_quality=='Not Clear').sum())};被預測成 Clear 的 Not Clear: "
        f"{int(((cl.evidence_quality.values=='Not Clear') & (pcl.evidence_quality.values=='Clear')).sum())}")
    add("> Misleading F1 結構上=0(僅 3 筆、不可分);Clarity 的可改善空間在 Not Clear↔Clear 邊界。\n")


# ---------- 4. label dependency ----------
def a4_dependency(df):
    add("## 4. 標籤依賴矩陣(train+val 真實標籤)\n")
    pairs = [("promise_status", "evidence_status"),
             ("evidence_status", "evidence_quality"),
             ("evidence_quality", "verification_timeline")]
    for a, b in pairs:
        ct = pd.crosstab(df[a], df[b])
        add(f"### {a} × {b}")
        add(ct.to_markdown())
        add("")
        # high-confidence rule check: any row-cls that maps to one col-cls >=98%
        rownorm = ct.div(ct.sum(1), axis=0)
        for r in rownorm.index:
            mx = rownorm.loc[r].max()
            if mx >= 0.98 and ct.loc[r].sum() >= 20:
                add(f"  - 高信心依賴:`{a}={r}` ⇒ `{b}={rownorm.loc[r].idxmax()}`({mx*100:.1f}%, n={int(ct.loc[r].sum())})")
        add("")
    add("> 已強制的硬規則(promise=No⇒N/A、evidence=No⇒clarity N/A)會顯示為 100% 對應。其餘若出現新的高信心依賴,須先 nested-CV 驗證才可用,且不可看 test 文字人工套用。\n")


# ---------- 5. truncation ----------
def a5_truncation(df, pred):
    add("## 5. 截斷分析(tokenizer 超過 max_length=512）\n")
    tok = AutoTokenizer.from_pretrained("hfl/chinese-lert-base")
    lens = [len(tok(x, truncation=False)["input_ids"]) for x in df["data"]]
    lens = np.array(lens)
    trunc = lens > 512
    add(f"- 超過 512 token 的段落:**{int(trunc.sum())} / {len(df)}({trunc.mean()*100:.1f}%)**")
    add(f"- token 長度:median {int(np.median(lens))}, p95 {int(np.quantile(lens,.95))}, max {int(lens.max())}\n")
    t = df.set_index(df["id"].astype(str))
    p = pred.set_index(pred["id"].astype(str)).loc[t.index]
    add("### truncated vs non-truncated 的 v10 OOF macro-F1")
    add("| task | non-truncated F1 | truncated F1 | n_trunc |")
    add("|---|---|---|---|")
    idx = df["id"].astype(str).values
    for task in TASKS:
        yt, yp = t[task].astype(str), p[task].astype(str)
        nt = task_f1(yt[~trunc], yp[~trunc], task, "with_na")
        tt = task_f1(yt[trunc], yp[trunc], task, "with_na") if trunc.sum() > 5 else float("nan")
        add(f"| {task} | {nt:.4f} | {tt:.4f} | {int(trunc.sum())} |")
    add("")
    worth = trunc.mean() > 0.05
    add(f"> 截斷比例 {trunc.mean()*100:.1f}% → chunking {'可能值得測(>5% 截斷)' if worth else '不值得(截斷極少,影響列數太少)'}。"
        f"若要做須先重訓存 checkpoint 才能 chunk-inference。\n")


def main():
    tr, va, te = load_split("train"), load_split("val"), load_split("test")
    dfl = load_labeled().reset_index(drop=True)
    pred = v10_oof(dfl)
    add("# VeriPromiseESG 2026 — 瓶頸導向 EDA\n")
    add("*由 esg/eda_bottleneck.py 產生。全部基於 train/val/OOF;任何新規則候選須再經 nested-CV,不可直接套 test。*\n")
    a1_label_dist(tr, va)
    a2_unlabeled(tr, va, te)
    a3_errors(dfl, pred)
    a4_dependency(dfl)
    a5_truncation(dfl, pred)
    out = ROOT / "paper" / "EDA_bottleneck.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {out} + {EDADIR}/*.png", flush=True)


if __name__ == "__main__":
    main()
