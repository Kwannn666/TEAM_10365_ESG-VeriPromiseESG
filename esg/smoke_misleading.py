"""3-row smoke of the GPT-5.5 Misleading judge to confirm OpenAI key/model/parse work."""
from esg.build_misleading import get_gpt, judge_one
from esg.data_utils import load_labeled

df = load_labeled()
sub = df[df["evidence_status"] == "Yes"].head(3)
client = get_gpt()
for t, g in zip(sub["data"], sub["evidence_quality"]):
    o = judge_one(client, t)
    print(f"gold={g:12s} -> {o['label']} conf={o['confidence']}")
print("SMOKE OK")
