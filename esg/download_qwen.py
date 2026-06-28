"""Download the local LLM weights into the workspace HF cache."""
from huggingface_hub import snapshot_download

path = snapshot_download("Qwen/Qwen2.5-7B-Instruct")
print("QWEN_DOWNLOAD_DONE", path)
