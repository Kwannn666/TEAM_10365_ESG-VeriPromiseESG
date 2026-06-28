"""Claude API client for the LLM layer: Batches API (50% price) + structured
outputs (schema-validated JSON, no parse failures).

Keys are read from /workspace/.secrets/api_keys.env (never committed/printed;
the .secrets folder is excluded from the code submission package)."""
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECRETS = ROOT / ".secrets" / "api_keys.env"

DEFAULT_MODEL = "claude-opus-4-8"


def load_keys() -> dict:
    keys = {}
    if SECRETS.exists():
        for line in SECRETS.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                keys[k.strip()] = v.strip().strip('"').strip("'")
    return keys


def get_claude():
    import anthropic
    keys = load_keys()
    if "ANTHROPIC_API_KEY" not in keys:
        raise RuntimeError("ANTHROPIC_API_KEY not found in .secrets/api_keys.env")
    return anthropic.Anthropic(api_key=keys["ANTHROPIC_API_KEY"])


def claude_batch(prompts, *, system="", schema=None, model=DEFAULT_MODEL,
                 max_tokens=400, poll_s=30, tag="job"):
    """Submit prompts via the Message Batches API; return list of output dicts
    (schema mode) or strings, aligned to the input order. None for failures."""
    from anthropic.types.message_create_params import \
        MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = get_claude()
    requests = []
    for i, p in enumerate(prompts):
        params = dict(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": p}],
        )
        if system:
            params["system"] = system
        if schema is not None:
            params["output_config"] = {
                "format": {"type": "json_schema", "schema": schema}
            }
        requests.append(Request(custom_id=f"{tag}-{i}",
                                params=MessageCreateParamsNonStreaming(**params)))

    batch = client.messages.batches.create(requests=requests)
    print(f"batch {batch.id} submitted ({len(requests)} requests)", flush=True)

    while True:
        b = client.messages.batches.retrieve(batch.id)
        if b.processing_status == "ended":
            break
        c = b.request_counts
        print(f"  ...processing={c.processing} ok={c.succeeded} err={c.errored}",
              flush=True)
        time.sleep(poll_s)

    out = [None] * len(prompts)
    n_err = 0
    for result in client.messages.batches.results(batch.id):
        idx = int(result.custom_id.rsplit("-", 1)[1])
        if result.result.type == "succeeded":
            msg = result.result.message
            text = next((blk.text for blk in msg.content if blk.type == "text"), "")
            if schema is not None:
                try:
                    out[idx] = json.loads(text)
                except Exception:
                    n_err += 1
            else:
                out[idx] = text
        else:
            n_err += 1
    print(f"batch done: {len(prompts) - n_err}/{len(prompts)} ok", flush=True)
    return out


def claude_direct(prompts, *, system="", schema=None, model=DEFAULT_MODEL,
                  max_tokens=400):
    """Small-scale direct calls (for prompt iteration); same return shape."""
    client = get_claude()
    out = []
    for p in prompts:
        kwargs = dict(model=model, max_tokens=max_tokens,
                      messages=[{"role": "user", "content": p}])
        if system:
            kwargs["system"] = system
        if schema is not None:
            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": schema}
            }
        resp = client.messages.create(**kwargs)
        text = next((blk.text for blk in resp.content if blk.type == "text"), "")
        out.append(json.loads(text) if schema is not None else text)
    return out
