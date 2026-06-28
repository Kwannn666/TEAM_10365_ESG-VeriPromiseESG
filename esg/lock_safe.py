"""Lock the current safe Rank-5 submission (Public 0.6333961) + its artifacts into
runs/final_rank5_locked/ with a LOCKED_MANIFEST.json BEFORE any L6 (PDF context) work.
NEVER overwrites the safe submission. Run: python -m esg.lock_safe"""
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

from esg.data_utils import SUB_DIR

LOCK = Path("runs/final_rank5_locked")
LOCK.mkdir(parents=True, exist_ok=True)
SAFE = SUB_DIR / "sub_mdeberta_evidence_blend.csv"
HYB = SUB_DIR / "sub_hybrid_best_nohier.csv"   # pre-mDeBERTa base -> diff isolates the 4 evidence flips
ARTIFACTS = [SAFE, HYB, Path("runs/mdeberta_evidence_out.npz"),
             Path("colab/mdeberta_evidence_colab.py"), Path("esg/build_mdeberta_blend.py")]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    safe = pd.read_csv(SAFE, keep_default_na=False, dtype=str)
    hyb = pd.read_csv(HYB, keep_default_na=False, dtype=str)
    assert (safe["id"].to_numpy() == hyb["id"].to_numpy()).all(), "id order mismatch"
    flips = []
    for i in range(len(safe)):
        if safe["evidence_status"][i] != hyb["evidence_status"][i]:
            flips.append({"id": safe["id"][i],
                          "evidence_from": hyb["evidence_status"][i], "evidence_to": safe["evidence_status"][i],
                          "quality_from": hyb["evidence_quality"][i], "quality_to": safe["evidence_quality"][i]})
    copied = {}
    for a in ARTIFACTS:
        if Path(a).exists():
            dst = LOCK / Path(a).name
            shutil.copy2(a, dst)
            copied[str(a)] = {"locked_copy": str(dst), "md5": md5(a)}
        else:
            copied[str(a)] = {"MISSING": True}
    man = {"public_weighted_score": 0.6333961, "public_rank": 5,
           "safe_submission": str(SAFE), "safe_md5": md5(SAFE),
           "per_column_public": {"promise_status": 0.8077, "evidence_status": 0.7113,
                                 "evidence_quality": 0.4660, "verification_timeline": 0.6358},
           "evidence_flips_vs_hybrid_base": flips, "n_evidence_flips": len(flips),
           "artifacts": copied,
           "rule": "NEVER overwrite sub_mdeberta_evidence_blend.csv; all L6 outputs use NEW filenames"}
    (LOCK / "LOCKED_MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"safe_md5": man["safe_md5"], "n_evidence_flips": len(flips),
                      "flips": flips, "locked_dir": str(LOCK)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
