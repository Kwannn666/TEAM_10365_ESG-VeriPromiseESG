"""Data loading & label utilities for VeriPromiseESG 2026."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
SUB_DIR = ROOT / "submissions"

NA = "N/A"
TASKS = ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]
WEIGHTS = {
    "promise_status": 0.20,
    "evidence_status": 0.30,
    "evidence_quality": 0.35,
    "verification_timeline": 0.15,
}
ACTIVE_CLASSES = {
    "promise_status": ["Yes", "No"],
    "verification_timeline": ["already", "within_2_years", "between_2_and_5_years", "more_than_5_years"],
    "evidence_status": ["Yes", "No"],
    "evidence_quality": ["Clear", "Not Clear", "Misleading"],
}
SUBMISSION_COLS = ["id", "promise_status", "verification_timeline", "evidence_status", "evidence_quality"]

FILES = {
    "train": "vpesg_4k_train_1000.json",
    "val": "vpesg4k_val_1000.json",
    "test": "vpesg4k_test_2000.json",
}


def load_split(name: str) -> pd.DataFrame:
    with open(DATA_DIR / FILES[name], encoding="utf-8") as f:
        rows = json.load(f)
    df = pd.DataFrame(rows)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str).str.strip()
    for task in TASKS:
        if task in df.columns:
            df[task] = df[task].replace({"": NA, "nan": NA})
    return df


def load_labeled() -> pd.DataFrame:
    """train + val combined (2000 labeled rows), with a `split` column."""
    tr = load_split("train")
    tr["split"] = "train"
    va = load_split("val")
    va["split"] = "val"
    return pd.concat([tr, va], ignore_index=True)


def apply_hierarchy(df: pd.DataFrame) -> pd.DataFrame:
    """Force the deterministic cascade rules onto a prediction frame."""
    df = df.copy()
    no_promise = df["promise_status"] != "Yes"
    df.loc[no_promise, ["verification_timeline", "evidence_status", "evidence_quality"]] = NA
    no_evidence = df["evidence_status"] != "Yes"
    df.loc[no_evidence, "evidence_quality"] = NA
    return df


def hierarchy_violations(df: pd.DataFrame) -> dict:
    v = {}
    no_p = df["promise_status"] == "No"
    v["promise_No_but_timeline_set"] = int((no_p & (df["verification_timeline"] != NA)).sum())
    v["promise_No_but_evidence_set"] = int((no_p & (df["evidence_status"] != NA)).sum())
    v["promise_No_but_quality_set"] = int((no_p & (df["evidence_quality"] != NA)).sum())
    yes_p = df["promise_status"] == "Yes"
    v["promise_Yes_but_timeline_NA"] = int((yes_p & (df["verification_timeline"] == NA)).sum())
    v["promise_Yes_but_evidence_NA"] = int((yes_p & (df["evidence_status"] == NA)).sum())
    no_e = yes_p & (df["evidence_status"] == "No")
    v["evidence_No_but_quality_set"] = int((no_e & (df["evidence_quality"] != NA)).sum())
    yes_e = df["evidence_status"] == "Yes"
    v["evidence_Yes_but_quality_NA"] = int((yes_e & (df["evidence_quality"] == NA)).sum())
    return v


def validate_submission(sub: pd.DataFrame) -> list:
    """Return list of problems (empty = valid per the official guideline)."""
    problems = []
    if list(sub.columns) != SUBMISSION_COLS:
        problems.append(f"columns wrong: {list(sub.columns)}")
    if len(sub) != 2000:
        problems.append(f"row count {len(sub)} != 2000")
    ids = [str(x) for x in sub["id"]]
    if ids != [str(i) for i in range(12001, 14001)]:
        problems.append("ids are not 12001..14000 in order")
    allowed = {
        "promise_status": {"Yes", "No"},
        "verification_timeline": set(ACTIVE_CLASSES["verification_timeline"]) | {NA},
        "evidence_status": {"Yes", "No", NA},
        "evidence_quality": set(ACTIVE_CLASSES["evidence_quality"]) | {NA},
    }
    for col, ok in allowed.items():
        bad = sorted(set(sub[col].astype(str)) - ok)
        if bad:
            problems.append(f"{col} has illegal values: {bad}")
        if sub[col].astype(str).str.strip().eq("").any():
            problems.append(f"{col} has empty values")
    viol = {k: n for k, n in hierarchy_violations(sub).items() if n > 0}
    if viol:
        problems.append(f"hierarchy violations: {viol}")
    return problems


def write_submission(df: pd.DataFrame, path) -> None:
    sub = df[SUBMISSION_COLS].copy()
    problems = validate_submission(sub)
    if problems:
        raise ValueError("submission invalid:\n" + "\n".join(problems))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False, encoding="utf-8")
    print(f"wrote {path} ({len(sub)} rows, valid)")
