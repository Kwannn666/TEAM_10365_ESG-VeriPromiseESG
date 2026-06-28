"""v9 freeze sanity check (GPT's 8 points). Run: python -m esg.verify_v9"""
import pandas as pd

from esg.data_utils import SUB_DIR, load_split, validate_submission

te = load_split("test")
# keep_default_na=False: read literal "N/A" strings, NOT pandas NaN
v8 = pd.read_csv(SUB_DIR / "sub_v8_classbias.csv", dtype=str, keep_default_na=False)
v9 = pd.read_csv(SUB_DIR / "sub_v9_gate.csv", dtype=str, keep_default_na=False)

print("== 1. row count ==")
print(f"v9 rows={len(v9)} test rows={len(te)} -> {'OK' if len(v9)==len(te)==2000 else 'FAIL'}")

print("\n== 2. id order ==")
ok_id = list(v9['id']) == [str(i) for i in range(12001, 14001)]
print(f"ids 12001..14000 in order -> {'OK' if ok_id else 'FAIL'}")

print("\n== 3. label legality / format ==")
probs = validate_submission(v9)
print(f"validate_submission -> {'OK (no problems)' if not probs else probs}")

print("\n== 4. v9 vs v8 diff counts (per task) ==")
for col in ['promise_status', 'verification_timeline', 'evidence_status', 'evidence_quality']:
    n = int((v8[col] != v9[col]).sum())
    print(f"  {col}: {n} rows changed")

print("\n== 5. evidence label distribution (v8 -> v9) ==")
print("  v8:", v8.evidence_status.value_counts().to_dict())
print("  v9:", v9.evidence_status.value_counts().to_dict())

print("\n== 6. timeline distribution (within_2y should DROP; bias was -0.25) ==")
print("  v8:", v8.verification_timeline.value_counts().to_dict())
print("  v9:", v9.verification_timeline.value_counts().to_dict())

print("\n== 7. trust-gate must NOT touch commitment/timeline; clarity only via evidence cascade ==")
comm_same = (v8.promise_status == v9.promise_status).all()
tl_same = (v8.verification_timeline == v9.verification_timeline).all()
print(f"  commitment identical v8==v9 -> {'OK' if comm_same else 'FAIL'}")
print(f"  timeline identical v8==v9 -> {'OK' if tl_same else 'FAIL'}")
ev_changed = v8.evidence_status != v9.evidence_status
cl_changed = v8.evidence_quality != v9.evidence_quality
clarity_only_via_evidence = bool((cl_changed & ~ev_changed).sum() == 0)
print(f"  clarity changes ONLY where evidence changed -> {'OK' if clarity_only_via_evidence else 'FAIL'} "
      f"(clarity changed={int(cl_changed.sum())}, of which evidence-unchanged={int((cl_changed & ~ev_changed).sum())})")

print("\n== 8. determinism (rebuild byte-identical) — build_v9_gate has no RNG; verify by re-read hash ==")
import hashlib
h = hashlib.md5((SUB_DIR / 'sub_v9_gate.csv').read_bytes()).hexdigest()
print(f"  sub_v9_gate.csv md5={h} (re-run build_v9_gate and compare this hash)")
