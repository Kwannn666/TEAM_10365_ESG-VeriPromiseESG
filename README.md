# AI CUP 2026 — ESG 永續承諾驗證競賽　TEAM_10365

四任務（promise_status / verification_timeline / evidence_status / evidence_quality）之 ESG 承諾驗證系統。
最終提交檔 `submissions/sub_mdeberta_evidence_blend.csv`（MD5 `c70f2007948f1178c29deed3a518c572`），
Public 加權 0.6333961（rank 5/143）、Private 加權 0.6416516（rank 14/137）。

> **合規聲明**：所有測試集預測皆由程式自動產生，未經人工標註或修改；最終模型僅使用主辦方官方
> train + validation（共 2000 筆）訓練，未使用任何外部測試標籤或外部標註資料集。詳見報告書「肆、資料處理」。

---

## 一、系統架構（五層決策級 cascade）

| 流程階段 | 程式檔 | 功能（輸入 → 輸出） |
|---|---|---|
| ① 集成 + LLM 融合 | `esg/build_v5.py`（`BLEND`、`mix`） | 5 編碼器 OOF 平均 + Sonnet/Haiku few-shot 加權混合 → 四任務機率 |
| ② 階層 cascade 組裝 | `esg/cascade.py`（`assemble`） | 固定門檻組裝 + 階層 N/A 約束 → 四欄標籤 |
| ③ 保守 No 偵測器（V12） | `esg/build_v13.py`（`build_pred`） | 多訊號一致 + 特徵貧乏才翻 No |
| ④ LLM 委員會（V18） | `esg/build_v18_committee.py`（`committee_flip`） | enc/Sonnet/Haiku 2/3 票 → evidence 翻 No |
| ⑤ mDeBERTa 異質殘差 | `colab/mdeberta_evidence_colab.py` + `esg/build_mdeberta_blend.py` | 巢狀 LOFO 融合 + 七道 gate → evidence 欄 |
| 四欄重組 → 提交檔 | `esg/build_hybrid.py` + `esg/build_mdeberta_blend.py` | per-column 最佳重組 → `sub_mdeberta_evidence_blend.csv` |

詳細演算法與創新性見報告書（圖1、圖2）。

---

## 二、環境

- OS：Linux（Docker 容器）；Python 3.11
- 主要套件見 `requirements.txt`：PyTorch、Hugging Face Transformers、scikit-learn、NumPy、Pandas、
  sentence-transformers（few-shot 檢索用 multilingual-e5-base）、anthropic（Claude few-shot API）。
- 預訓練模型（Hugging Face 自動下載）：`hfl/chinese-lert-base`、`hfl/chinese-roberta-wwm-ext`、
  `hfl/chinese-macbert-base`、`microsoft/mdeberta-v3-base`。
- mDeBERTa 訓練於 Google Colab（H100，fp32）執行；其餘於本機 GPU。

```bash
pip install -r requirements.txt
```

---

## 三、資料放置

將官方資料置於 `data/`：

```
data/vpesg_4k_train_1000.json      # 官方訓練集
data/vpesg4k_val_1000.json         # 官方驗證集
data/vpesg4k_test_2000.json        # 官方測試集（僅輸入，無標籤）
```

---

## 四、重現方式

### A. 快速重現（使用附帶的已訓練中間產物）

倉庫已附 `runs/`（編碼器 CV 機率、LLM few-shot 標籤、mDeBERTa 機率）與 `submissions/sub_hybrid_best_nohier.csv`，
可直接重現最終提交檔，**無需重新訓練**：

```bash
python -m esg.build_mdeberta_blend
# → submissions/sub_mdeberta_evidence_blend.csv
# 預期 MD5 = c70f2007948f1178c29deed3a518c572
```

驗證：
```bash
md5sum submissions/sub_mdeberta_evidence_blend.csv
```

### B. 從零完整重現

```bash
# 1) 5 個中文編碼器之 5-fold CV（產生 runs/cv_*.npz）
python -m esg.run_cv chinese-lert-base        42
python -m esg.run_cv chinese-roberta-wwm-ext  42
python -m esg.run_cv chinese-macbert-base     42
python -m esg.run_cv chinese-lert-base         1
python -m esg.run_cv chinese-roberta-wwm-ext   1

# 2) LLM few-shot（需設定 ANTHROPIC_API_KEY 環境變數；產生 runs/llm_fewshot_*.json）
python -m esg.llm_fewshot oof  sonnet
python -m esg.llm_fewshot oof  haiku
python -m esg.llm_fewshot test sonnet
python -m esg.llm_fewshot test haiku

# 3) 匯出 mDeBERTa 訓練 bundle，於 Colab 訓練（產生 runs/mdeberta_evidence_out.npz）
python -m esg.export_mdeberta_bundle           # → runs/mdeberta_bundle.json
#   上傳 mdeberta_bundle.json 至 Colab，執行 colab/mdeberta_evidence_colab.py，
#   下載 mdeberta_evidence_out.npz 回 runs/

# 4) 建立 hybrid 基底（per-column 重組）
python -m esg.build_hybrid                     # → submissions/sub_hybrid_best_nohier.csv

# 5) mDeBERTa 異質殘差融合 + gate → 最終提交檔
python -m esg.build_mdeberta_blend             # → submissions/sub_mdeberta_evidence_blend.csv
```

---

## 五、關鍵參數（亦見各腳本內）

- 集成：`BLEND` = 上述 5 個 cv npz；LLM 混合權重 `W` =（promise 0.0、evidence 0.45、timeline 0.15、quality 0.30）；
  evidence 高信心保留閘 `|enc−0.5| > 0.40`。
- cascade 門檻 `FROZEN` =（promise 0.5625、evidence 0.20、quality 0.3375）。
- V12 偵測器：evidence-No `(enc2<0.75, feat≤1, Sonnet=No)`；promise-No `(enc1<0.70, feat≤1, Sonnet=No)`。
- V18 委員會：`{enc2<0.5, Sonnet=No, Haiku=No}` 2/3 票（僅 evidence 方向）。
- mDeBERTa：fp32、ENC_LR 3e-5 / HEAD_LR 1e-4、LLRD 0.9、3 epochs（取後 2 平均）、5-fold × 2 seeds、class-balanced CE。
- 融合：巢狀 LOFO 權重選擇；七道 transfer-safe gate（rescue≥0.6、rescued>broke、4/5 折、兩 seed、跨公司、改動 3–40、N/A 漂移<0.5%）。

---

## 六、目錄說明

```
esg/                 核心管線與所有實驗腳本（部署管線見上表；其餘為消融/探索）
colab/               mDeBERTa（與其他）Colab 訓練腳本
runs/                已訓練中間產物（編碼器 CV 機率、LLM 標籤、mDeBERTa 機率、fold 切分）
submissions/         產出之提交檔（最終 = sub_mdeberta_evidence_blend.csv）
data/                官方資料（需自行放置）
paper/               報告書與架構圖
```

> 註：`esg/` 內含本隊探索但未採用之方法（PDF 上下文、跨語言外部殘差、蒸餾等），均於報告「陸、分析與結論」
> 以消融形式誠實揭露；最終提交僅由上表之部署管線產生。**請勿上傳任何 API 金鑰（`.secrets/`）。**
