"""Local Qwen2.5-7B-Instruct wrapper: 4-bit load, batched chat generation."""
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

MODEL = "Qwen/Qwen2.5-7B-Instruct"
_model = None
_tok = None


def load():
    global _model, _tok
    if _model is None:
        _tok = AutoTokenizer.from_pretrained(MODEL)
        bnb = BitsAndBytesConfig(load_in_4bit=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True)
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL, quantization_config=bnb, device_map="cuda:0")
        _model.eval()
    return _model, _tok


@torch.no_grad()
def chat_batch(prompts, system="", max_new_tokens=512, temperature=0.0,
               batch_size=8):
    """prompts: list[str] -> list[str] completions."""
    model, tok = load()
    outs = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        texts = [
            tok.apply_chat_template(
                ([{"role": "system", "content": system}] if system else [])
                + [{"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True)
            for p in chunk
        ]
        enc = tok(texts, return_tensors="pt", padding=True,
                  padding_side="left").to(model.device)
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5) if temperature > 0 else None,
            top_p=0.9 if temperature > 0 else None,
            pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for j, row in enumerate(gen):
            new = row[enc["input_ids"].shape[1]:]
            outs.append(tok.decode(new, skip_special_tokens=True).strip())
    return outs


if __name__ == "__main__":
    import time
    t0 = time.time()
    out = chat_batch(["用繁體中文一句話說明什麼是漂綠（greenwashing）。"])
    print(f"load+gen in {time.time() - t0:.0f}s")
    print(out[0])
    print("VRAM:", torch.cuda.memory_allocated() // 2**20, "MiB")
