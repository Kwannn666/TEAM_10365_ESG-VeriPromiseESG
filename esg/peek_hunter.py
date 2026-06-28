"""Quick look at hunter test scores. Run: python -m esg.peek_hunter"""
import collections
import json

rows = json.loads(open("runs/hunter_test.json", encoding="utf-8").read())
ok = [r for r in rows if r.get("misleading_confidence", -1) >= 0]
ranked = sorted(ok, key=lambda r: -r["misleading_confidence"])
print(f"scored {len(ok)}/{len(rows)} rows; top-10:")
for r in ranked[:10]:
    print(f"  conf={r['misleading_confidence']:3d} quality={r['quality']:>10s} "
          f"id={r['id']} {r['reason'][:55]}")
print("conf>=85:", sum(1 for r in ok if r["misleading_confidence"] >= 85),
      "| quality dist:", dict(collections.Counter(r["quality"] for r in ok)))
