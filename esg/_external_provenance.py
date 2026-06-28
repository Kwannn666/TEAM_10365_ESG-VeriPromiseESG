"""Provenance + schema for the non-Chinese ML-Promise TRAIN files; deletes the Chinese file."""
import hashlib
import json
from collections import Counter
from pathlib import Path

D = Path("external_dl_quarantine/Training")
OUT = Path("runs/external_promiseeval"); OUT.mkdir(parents=True, exist_ok=True)

zh = D / "PromiseEval_Trainset_Chinese.json"
if zh.exists():
    zh.unlink(); print("DELETED PromiseEval_Trainset_Chinese.json (Chinese fully excluded)")

LANGS = {"English": "PromiseEval_Trainset_English.json", "French": "PromiseEval_Trainset_French.json",
         "Japanese": "PromiseEval_Trainset_Japanese.json", "Korean": "PromiseEval_Trainset_Korean.json"}
prov = {"source_page": "http://MLpromise.nlpfin.com/ (301 -> Google Drive folder 1e4Ntcq3Gs2S7H4jfSwzd_HGvbzAWj37J)",
        "training_folder_id": "1FuBVPCFMq8SRyEWmStIu8c5zyHwDo9eZ", "split": "Training / Trainset",
        "license": "CC BY-NC-SA 4.0", "attribution": "Seki et al., ML-Promise (EMNLP 2025); SemEval-2025 Task 6 PromiseEval",
        "languages_kept": list(LANGS), "languages_excluded": ["Chinese"], "files": {}}
for lang, fn in LANGS.items():
    p = D / fn
    rows = json.loads(p.read_text(encoding="utf-8-sig"))
    ps = Counter(str(r.get("promise_status")) for r in rows)
    es = Counter(str(r.get("evidence_status")) for r in rows)
    prov["files"][lang] = {"file": fn, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                           "rows": len(rows), "keys": list(rows[0].keys()),
                           "promise_status_dist": dict(ps), "evidence_status_dist": dict(es)}
(OUT / "provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(prov, ensure_ascii=False, indent=2))
