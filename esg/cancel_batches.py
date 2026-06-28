"""Cancel any in-progress Message Batches to halt spend.
Run: python -m esg.cancel_batches"""
from esg.llm_api import get_claude

client = get_claude()
n = 0
for b in client.messages.batches.list(limit=20):
    if b.processing_status in ("in_progress", "canceling"):
        if b.processing_status == "in_progress":
            client.messages.batches.cancel(b.id)
            print(f"cancelled {b.id} (was in_progress, "
                  f"counts={b.request_counts})", flush=True)
            n += 1
        else:
            print(f"{b.id} already canceling", flush=True)
if n == 0:
    print("no in-progress batches to cancel", flush=True)
