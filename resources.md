# Resources Catalog

## Summary
These are the resources gathered for "Claude as an Optimizer Agent: Steering Training from Dynamics and Checkpoints": 42 papers, 3 datasets (CIFAR-10 in two formats, GSM8K, Alpaca), 1 base LLM (Qwen2.5-0.5B-Instruct) and 10 cloned repositories.

The synthesis and direction ranking are in `literature_review.md`. Detailed paper notes are in `notes/deep_read_{A,B,C}.md`.

## Papers
Total papers downloaded: 42 (all valid PDFs). The full list, with the reason each is relevant, is in `papers/README.md`.

| Title | Year | File | Key info |
|---|---|---|---|
| Interactive Training | 2025 | papers/2510.02297_interactive_training.pdf | The LLM halves/doubles the LR of a live run. It is a demo, with no tuned baseline. |
| Interactive Training 2 | 2026 | papers/2607.18314_interactive_training_2.pdf | Plan/act/reflect agent with an auditable control plane. Gains are not at equal compute. |
| LLMZero | 2026 | papers/2606.18388_llmzero_adaptive_rl_posttraining.pdf | Closest prior work. Claude Opus plus checkpoint-resume tree search on GRPO; +1–3 pts. |
| Reading the Tea Leaves, Again | 2026 | papers/2611.30141_llms_predict_training_runs.pdf | LLMs forecast curves about as well as LC-PFN, but this doesn't give better stop decisions. |
| Can LLMs beat classical HPO? | 2026 | papers/2603.24647_hpo_vs_llm_autoresearch.pdf | TPE/CMA-ES beat LLMs at equal compute; the Centaur hybrid is best. |
| AgentHPOBench | 2026 | papers/2607.29626_agenthpobench.pdf | Includes an airbench94 task. Agents gain only ~0–0.2 pp on a tuned CIFAR-10 recipe. |
| AOS optimizer switching | 2026 | papers/2608.01997_aos_optimizer_switching.pdf | Recipe for transferring optimizer state when switching. |
| Ephemeral cost of switching optimizers | 2026 | papers/2610.22650_switching_optimizers_llm_stages.pdf | AdamW↔Muon switches are cheap once the LR is re-tuned. |
| Population Based Training | 2017 | papers/1711.09846_population_based_training.pdf | Canonical branch-from-checkpoint controller. |
| airbench (94% CIFAR-10 in 3.29 s) | 2024 | papers/2404.00498_airbench_cifar10.pdf | Our CIFAR-10 substrate. |
| Fantastic Pretraining Optimizers | 2025 | papers/2509.02046_fantastic_pretraining_optimizers.pdf | Tuned AdamW removes most claimed optimizer speedups. |
| Benchmarking Optimizers for LLM Pretraining | 2025 | papers/2509.01440_benchmarking_optimizers_llm.pdf | Recommended hyperparameters for AdamW, Muon and Lion. |
| AlgoPerf | 2023 | papers/2306.07179_algoperf.pdf | Fair-tuning and compute-accounting protocol. |
| LAWA | 2023 | papers/2306.03241_lawa_early_weight_averaging.pdf | Checkpoint averaging can stand in for LR decay. |
| AdamW / Lion / Muon | 2017–25 | papers/1711.05101_adamw.pdf, 2302.06675_lion.pdf, 2502.16982_muon_scalable.pdf | The baseline optimizers. |
| …and 27 more | | papers/README.md | HPO agents, schedules, SWA/soups/merging, GRPO. |

## Datasets
Total: 3 datasets, plus 1 model. Details and download instructions are in `datasets/README.md` and `models/README.md`.

| Name | Source | Size | Task | Location | Notes |
|---|---|---|---|---|---|
| CIFAR-10 (HF) | uoft-cs/cifar10 | 50k train / 10k test | 10-class image classification | datasets/cifar10/ | Balanced classes (verified). |
| CIFAR-10 (airbench tensors) | converted from HF | 154 MB + 31 MB | same | datasets/cifar10_airbench/{train,test}.pt | Drop-in for airbench `CifarLoader`. Smoke test: 94.04% ± 0.06. |
| GSM8K | openai/gsm8k (main) | 7,473 train / 1,319 test | Math reasoning (SFT/GRPO) | datasets/gsm8k/ | Exact-match reward on `#### N`. |
| Alpaca | tatsu-lab/alpaca | 52,002 | Instruction SFT | datasets/alpaca/ | Optional. |
| Qwen2.5-0.5B-Instruct | HF Qwen | 988 MB | Base model for stage 2 | models/Qwen2.5-0.5B-Instruct/ | Apache-2.0. |

## Code Repositories
Total repositories cloned: 10. Details are in `code/README.md`.

| Name | URL | Purpose | Location |
|---|---|---|---|
| cifar10-airbench | github.com/KellerJordan/cifar10-airbench | CIFAR-10 training substrate (SGD and Muon recipes) | code/cifar10-airbench/ |
| Muon | github.com/KellerJordan/Muon | Muon optimizer reference | code/Muon/ |
| lion-pytorch | github.com/lucidrains/lion-pytorch | Lion optimizer | code/lion-pytorch/ |
| schedule_free | github.com/facebookresearch/schedule_free | Schedule-free SGD/AdamW baselines | code/schedule_free/ |
| swa | github.com/timgaripov/swa | SWA and BN-update reference | code/swa/ |
| interactive-training (v2.0.2) | github.com/yuntian-group/interactive-training | Control-plane design for agent-steered live training | code/interactive-training/ |
| LLMZero | github.com/amazon-science/LLMZero | Agent plus checkpoint-resume tree search for GRPO; prompt templates | code/LLMZero/ |
| AgentHPOBench | github.com/OpenMOSS/AgentHPOBench | airbench94 task with TPE/BOHB baselines | code/AgentHPOBench/ |
| autoresearch-automl | github.com/ferreirafabio/autoresearch-automl | Classical HPO and the Centaur hybrid | code/autoresearch-automl/ |
| read-tea-leaves | github.com/colinzhaoust/read-tea-leaves | LLM curve-forecasting benchmark and format | code/read-tea-leaves/ |

## Resource Gathering Notes

### Search Strategy
The paper-finder service (localhost:8000) was not running, and its earlier pipeline attempts also returned 0 results because httpx was missing. I fell back to manual search:
- arXiv API keyword and title queries (`scripts/arxiv_search.py`);
- web search for the newest agent-steering work (2025–2026);
- known foundational papers.

Semantic Scholar returned HTTP 429, so I did not use it.

### Selection Criteria
1. Direct prior work on LLM agents controlling or tuning training.
2. Evidence on whether LLMs can read training curves.
3. Strong-baseline and fair-benchmarking methodology.
4. Checkpoint operations: averaging, merging, WSD.
5. Optimizer switching.
6. Practical substrates: airbench and GSM8K.

### Challenges Encountered
- **Toronto CIFAR server too slow.** The tarball timed out after 10 minutes. I used the HF mirror instead and converted it to airbench format.
- **torch.compile fails.** airbench under torch 2.15 errors at compile time; set `TORCHDYNAMO_DISABLE=1`, which still runs at about 3.4 s/run.
- **No GPU on the login node.** GPUs are available through Slurm. `srun -p general --gres=gpu:1` worked in under a minute (partition `general`, with A100, A40, H100, H200 and L40S nodes).
- **No API keys set** (`ANTHROPIC_API_KEY`, `HF_TOKEN`). The experiment runner, which is Claude itself, will have to make the agent decisions through a file-based control loop. Details are in `literature_review.md` §9.

### Environment
- `.venv` (Python 3.12), managed with `uv add --project .`.
- Installed: torch 2.15, torchvision 0.29.2, datasets, huggingface_hub, pillow, pypdf, arxiv, requests, httpx.
- Not yet installed (needed for stage 2): `transformers`, `accelerate`, `trl` (and possibly `peft`). Install with `uv add --project . transformers accelerate trl`.

## Recommendations for Experiment Design
1. **Primary dataset:** CIFAR-10 on the airbench94 network, with a held-out 5k validation split for the agent and test reported only at the end. Optionally add a longer 30–40 epoch budget for more decision points. Stage 2 is GSM8K with Qwen2.5-0.5B-Instruct.
2. **Baselines:**
   - SGD-Nesterov and Muon use the airbench recipes.
   - AdamW and Lion each get their own grid sweep at the same step budget.
   - Also run best-of-4 static, static + LAWA/EMA, a PBT/greedy branch controller, a rule-based controller (plateau / AdaLRS / AOS) and a random-action controller, all at equal total compute counting every branch.
3. **Metrics:**
   - final test accuracy at a fixed step budget (mean ± 95% CI over paired seeds);
   - steps to reach 94%;
   - recovery from a mis-specified start;
   - agent cost (decisions, tokens, latency).
4. **Code to adapt:**
   - `code/cifar10-airbench/airbench94_muon.py` (segment it for resumability; use fp32 weights for AdamW/Lion);
   - `code/Muon/muon.py` and `code/lion-pytorch`;
   - AOS-style state transfer when switching optimizers;
   - `torch.optim.swa_utils.update_bn` after averaging;
   - IT2/LLMZero prompt and observation formats as templates.
