"""Diagnose API keys WITHOUT printing secrets: name, prefix(7), length only."""
from esg.llm_api import load_keys

keys = load_keys()
print("keys found:", sorted(keys.keys()))
for k, v in keys.items():
    v = v or ""
    print(f"  {k}: prefix={v[:7]!r} len={len(v)} hasWhitespace={v != v.strip()}")
