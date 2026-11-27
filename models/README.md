# Models (weights not in git)

## Qwen2.5-0.5B-Instruct (for the LLM post-training stage)
- Source: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0), ~0.49B params, 988 MB bf16 safetensors
- Location: models/Qwen2.5-0.5B-Instruct/
- Download:
```python
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='models/Qwen2.5-0.5B-Instruct',
                  allow_patterns=['*.json','*.safetensors','*.txt'])
```
- Load: `AutoModelForCausalLM.from_pretrained("models/Qwen2.5-0.5B-Instruct")` (needs `uv add --project . transformers accelerate`; not yet installed).
- Rationale: small enough for many SFT/GRPO branches on one A100/H100; GSM8K zero-shot accuracy is low-moderate (~30-50% with CoT), leaving headroom for post-training.
