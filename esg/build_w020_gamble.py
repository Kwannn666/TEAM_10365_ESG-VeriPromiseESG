"""FINAL controlled Public gamble (NO retraining, safe file NEVER written): build an EVIDENCE-ONLY
candidate from the safe submission by replacing ONLY evidence_status with a FIXED w=0.20 mDeBERTa
blend. promise/timeline/quality are copied byte-for-byte from the safe file. Reuses
runs/mdeberta_evidence_out.npz + teacher_dists base + the existing lab() blend. Hard-stops on any
safety violation. Writes candidate + audit + diff + a RESTORE copy of the safe file.
Run: python -m esg.build_w020_gamble"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from esg.build_distill import teacher_dists
from esg.data_utils import SUB_DIR, SUBMISSION_COLS, hierarchy_violations, load_split, validate_submission

EV = ["Yes", "No", "N/A"]
W = 0.20
SAFE_NAME = "sub_mdeberta_evidence_blend.csv"
SAFE_MD5 = "c70f2007948f1178c29deed3a518c572"
HYB_NAME = "sub_hybrid_best_nohier.csv"
NPZ = "runs/mdeberta_evidence_out.npz"
OUTDIR = Path("runs/final_gamble"); OUTDIR.mkdir(parents=True, exist_ok=True)
NON_EV = ["promise_status", "verification_timeline", "evidence_quality"]
LEGAL = {"promise_status": {"Yes", "No"},
         "verification_timeline": {"already", "within_2_years", "between_2_and_5_years", "more_than_5_years", "N/A"},
         "evidence_status": {"Yes", "No", "N/A"},
         "evidence_quality": {"Clear", "Not Clear", "Misleading", "N/A"}}


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def lab(pb, pm, w):
    return np.array(EV, dtype=object)[((1 - w) * pb + w * pm).argmax(1)]


def stop(msg):
    print(f"[HARD-STOP] {msg}")
    raise SystemExit(1)


def main():
    safe_path = SUB_DIR / SAFE_NAME
    actual = md5(safe_path)
    if actual != SAFE_MD5:                                   # hard-stop: safe MD5
        stop(f"safe MD5 mismatch: {actual} != {SAFE_MD5}")
    safe = pd.read_csv(safe_path, keep_default_na=False, dtype=str)

    # fixed w=0.20 evidence (same base + npz + lab as the deployed sweep)
    te = load_split("test")
    Z = np.load(NPZ, allow_pickle=True)
    pm_te = Z["test_probs"]
    hyb = pd.read_csv(SUB_DIR / HYB_NAME, keep_default_na=False, dtype=str)
    pb_te, _ = teacher_dists(te, "te", hyb["evidence_status"].tolist(), hyb["evidence_quality"].tolist())
    if not (te["id"].astype(str).to_numpy() == safe["id"].astype(str).to_numpy()).all():
        stop("test id order != safe id order")               # hard-stop: id/order
    ev_w020 = lab(pb_te, pm_te, W)

    # candidate = safe, evidence_status ONLY replaced
    gamble = safe.copy()
    gamble["evidence_status"] = ev_w020

    changed_by_col = {c: int((gamble[c].to_numpy() != safe[c].to_numpy()).sum())
                      for c in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]}
    for c in NON_EV:
        if changed_by_col[c] != 0:                            # hard-stop: non-evidence changed
            stop(f"non-evidence column changed: {c} ({changed_by_col[c]})")

    diff_mask = gamble["evidence_status"].to_numpy() != safe["evidence_status"].to_numpy()
    add_flips = int(diff_mask.sum())
    transitions = [{"id": safe["id"].iloc[i], "from": safe["evidence_status"].iloc[i],
                    "to": gamble["evidence_status"].iloc[i]} for i in np.where(diff_mask)[0]]
    if add_flips == 0:
        stop("w=0.20 produced 0 additional evidence flips vs safe (nothing to test)")
    if add_flips > 8:                                         # hard-stop: not a small (~3) evidence-only change
        stop(f"w=0.20 produced {add_flips} additional evidence flips vs safe (expected ~3); too many -> abort")

    ids = gamble["id"].astype(str).tolist()
    expected_ids = [str(i) for i in range(12001, 14001)]
    if ids != expected_ids:                                   # hard-stop: id list/order
        stop("id list/order != 12001..14000")
    for c, legal in LEGAL.items():
        bad = set(gamble[c].unique()) - legal
        if bad:                                               # hard-stop: illegal label
            stop(f"illegal labels in {c}: {bad}")
        if (gamble[c].astype(str).str.strip() == "").any():   # hard-stop: missing value
            stop(f"missing/empty value in {c}")

    out = gamble[SUBMISSION_COLS]
    fmt_problems = [p for p in validate_submission(out) if not p.startswith("hierarchy")]
    if fmt_problems:                                          # hard-stop: real format problems (hierarchy = non-blocking)
        stop(f"format problems: {fmt_problems}")
    hv = int(sum(hierarchy_violations(gamble).values()))

    cand_path = SUB_DIR / "sub_mdeberta_evidence_w020_gamble.csv"
    cand_path.write_text(out.to_csv(index=False), encoding="utf-8")
    cand_md5 = md5(cand_path)
    (OUTDIR / "w020_diff.csv").write_text(pd.DataFrame(transitions).to_csv(index=False), encoding="utf-8")

    restore_path = SUB_DIR / "RESTORE_sub_mdeberta_evidence_blend.csv"
    shutil.copy2(safe_path, restore_path)
    restore_md5 = md5(restore_path)
    if restore_md5 != SAFE_MD5:                               # hard-stop: restore integrity
        stop(f"RESTORE copy MD5 mismatch: {restore_md5}")

    non_ev_modified = any(changed_by_col[c] for c in NON_EV)
    schema_pass = (not fmt_problems) and ids == expected_ids and not non_ev_modified
    audit = {"safe_file": str(safe_path), "safe_md5": actual, "safe_md5_expected": SAFE_MD5, "safe_md5_ok": actual == SAFE_MD5,
             "candidate_file": str(cand_path), "candidate_md5": cand_md5, "blend_weight": W,
             "total_changed_cells": int(sum(changed_by_col.values())), "changed_cells_by_column": changed_by_col,
             "non_evidence_columns_modified": non_ev_modified,
             "additional_evidence_flips_vs_safe": add_flips, "evidence_transitions": transitions,
             "hierarchy_violations_nonblocking": hv,
             "schema_audit": {"n_rows": len(gamble), "ids_in_order_12001_14000": ids == expected_ids,
                              "format_problems": fmt_problems, "labels_legal": True, "no_missing": True},
             "restore_file": str(restore_path), "restore_md5": restore_md5, "restore_md5_ok": restore_md5 == SAFE_MD5}
    (OUTDIR / "w020_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"candidate_md5": cand_md5, "changed_cells_by_column": changed_by_col,
                      "evidence_transitions": transitions, "additional_flips_vs_safe": add_flips,
                      "schema_audit": "PASS" if schema_pass else "FAIL",
                      "non_evidence_modified": non_ev_modified, "hierarchy_violations_nonblocking": hv,
                      "safe_md5_ok": actual == SAFE_MD5, "restore_md5_ok": restore_md5 == SAFE_MD5,
                      "can_submit_as_first_shot": schema_pass and 1 <= add_flips <= 8
                      and actual == SAFE_MD5 and restore_md5 == SAFE_MD5}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
