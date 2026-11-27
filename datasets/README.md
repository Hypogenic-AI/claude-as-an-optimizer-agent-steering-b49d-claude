# Downloaded Datasets

Data files are NOT committed to git (see `datasets/.gitignore`). Follow the download
instructions below to reproduce. All were downloaded and validated on 2026-11-27.
Scripts: `scripts/get_data.py` (HF download + samples), `scripts/cifar_to_airbench.py` (tensor conversion).

## 1. CIFAR-10 (primary; stage 1 image classification)

- **Source**: HuggingFace `uoft-cs/cifar10` (original: Krizhevsky 2009)
- **Size**: 50,000 train / 10,000 test, 32x32 RGB, 10 classes (exactly 5,000 / 1,000 per class, verified)
- **Formats available locally**:
  - `datasets/cifar10/` — HF `DatasetDict` (columns `img` (PIL), `label`)
  - `datasets/cifar10_airbench/{train,test}.pt` — airbench format: `{"images": uint8 [N,32,32,3], "labels": int64 [N], "classes": list}`.
    Drop-in for `CifarLoader(path)` in `code/cifar10-airbench/airbench94_muon.py` (pass `"datasets/cifar10_airbench"`).
- **License**: research use (original CIFAR terms)

### Download instructions
```bash
uv add --project . datasets pillow torch
.venv/bin/python scripts/get_data.py            # saves datasets/cifar10, gsm8k, alpaca
mkdir -p datasets/cifar10_airbench && .venv/bin/python scripts/cifar_to_airbench.py
```
Alternative: `torchvision.datasets.CIFAR10(root, download=True)` (the Toronto server was very slow from this cluster — a 170 MB download timed out after 10 min — so the HF mirror is preferred).

### Loading
```python
from datasets import load_from_disk
ds = load_from_disk("datasets/cifar10")           # ds["train"], ds["test"]
import torch
d = torch.load("datasets/cifar10_airbench/train.pt")  # d["images"], d["labels"]
```

### IMPORTANT: validation split
airbench reports *test* accuracy every epoch. The agent must NOT see test accuracy.
Carve a held-out validation split from train (e.g. last 5,000 images, class-balanced, fixed seed)
and expose only train/val metrics to the agent; report test accuracy only at the end.

### Smoke test (verified)
`scripts/airbench94_muon_smoketest.py` (airbench94_muon with local data path, 3 runs) on one cluster GPU
via `srun -p general --gres=gpu:1`: **94.04% ± 0.06 test acc (TTA), ~3.4 s/run** with `TORCHDYNAMO_DISABLE=1`
(torch.compile fails with torch 2.15 in the whitening conv — disable compile or patch).

Samples: `datasets/cifar10/samples/samples.json`.

## 2. GSM8K (stage 2 LLM post-training: SFT / GRPO with verifiable reward)

- **Source**: HuggingFace `openai/gsm8k`, config `main` (MIT license)
- **Size**: 7,473 train / 1,319 test grade-school math word problems
- **Format**: HF DatasetDict, columns `question`, `answer` (rationale ending in `#### <number>`)
- **Location**: `datasets/gsm8k/`
- **Download**: `load_dataset("openai/gsm8k", "main").save_to_disk("datasets/gsm8k")`
- **Use**: SFT on rationales and/or GRPO with exact-match reward on the final number. Carve a ~500-example
  validation split from train for the agent; keep the test set for final reporting.

Sample:
```json
{"question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast ... How much in dollars does she make every day at the farmers' market?",
 "answer": "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\nShe makes 9 * 2 = $<<9*2=18>>18 every day at the farmer's market.\n#### 18"}
```

## 3. Alpaca (optional; stage 2 instruction SFT)

- **Source**: HuggingFace `tatsu-lab/alpaca` (CC BY-NC 4.0)
- **Size**: 52,002 instruction-following examples (train only)
- **Format**: columns `instruction`, `input`, `output`, `text`
- **Location**: `datasets/alpaca/`
- **Download**: `load_dataset("tatsu-lab/alpaca").save_to_disk("datasets/alpaca")`
- **Use**: SFT with held-out loss as the metric (cheap, smooth signal for agent decisions).
  Secondary to GSM8K, because GSM8K has an objective accuracy metric.

## Model for stage 2
See `models/README.md` (Qwen2.5-0.5B-Instruct downloaded locally).
