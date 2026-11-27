# Cloned Repositories

All are shallow clones (`--depth 1`) made on 2026-11-27. They are third-party code: read them before running anything, and run copies from `scripts/` rather than from inside the clones.

## 1. cifar10-airbench (primary CIFAR-10 training substrate)
- URL: https://github.com/KellerJordan/cifar10-airbench
- Location: `code/cifar10-airbench/`
- Key files: `airbench94_muon.py` (current record: 94.01% in about 2.6 s on an A100, 8 epochs, Muon + Nesterov SGD), `airbench96_faster.py`, `legacy/airbench94.py` (Nesterov SGD, triangular LR, Lookahead), `airbench/` (package).
- **Tested:** `scripts/airbench94_muon_smoketest.py`, a copy of airbench94_muon with the data path changed to `datasets/cifar10_airbench`, gives **94.04 ± 0.06% over 3 runs, about 3.4 s/run** on one cluster GPU. It needs `TORCHDYNAMO_DISABLE=1` because torch.compile fails on torch 2.15.
- Changes needed for agent control (see `notes/deep_read_C.md` §1):
  1. Split `main()` into resumable segments (LR is already set per step; optimizers sit in a list).
  2. Checkpoints are about 4 MB. Keep them in GPU/CPU memory, and include `loader.epoch`, the flip mask and the RNG state.
  3. Model parameters are fp16. Use fp32 master weights for AdamW/Lion.
  4. Use a held-out val split, since airbench evaluates on the test set.
  5. Recompute BN statistics after averaging checkpoints.

## 2. Muon (reference optimizer)
- URL: https://github.com/KellerJordan/Muon, at `code/Muon/muon.py`
- Provides `Muon`, `SingleDeviceMuon` and `SingleDeviceMuonWithAuxAdam` (Muon for ≥2D hidden weights, Adam for embeddings, heads, biases and gains). Newton–Schulz orthogonalization with 5 steps by default.
- Install: `uv pip install git+https://github.com/KellerJordan/Muon`, or copy the file.

## 3. lion-pytorch
- URL: https://github.com/lucidrains/lion-pytorch, at `code/lion-pytorch/lion_pytorch/lion_pytorch.py`
- A minimal Lion optimizer (`Lion(params, lr, betas=(0.9,0.99), weight_decay)`). Use an LR 3–10× smaller and a WD 3–10× larger than AdamW.

## 4. schedule_free (Meta)
- URL: https://github.com/facebookresearch/schedule_free
- `SGDScheduleFree` and `AdamWScheduleFree` (Defazio et al. 2405.15682). These are optional strong "no-schedule" baselines. Call `optimizer.train()`/`.eval()` around evaluation, and recompute BN statistics.

## 5. swa (Izmailov et al. reference)
- URL: https://github.com/timgaripov/swa
- Reference SWA training and BN-update code. `torch.optim.swa_utils` (AveragedModel, SWALR, update_bn) is the modern equivalent.

## 6. interactive-training (Interactive Training v1/v2; closest "agent steers a live run" system)
- URL: https://github.com/yuntian-group/interactive-training (checked out at tag **v2.0.2**)
- `src/interactive_training/core/` contains the TrainingSession, knobs, actions, checkpoints and journal. `agents/` contains the plan/act/reflect LLM agent. `recipes/` has optimizer, GAN, Gym and RLVR examples, and `examples/` includes a Muon–AdamW GPT and GRPO Countdown.
- Useful as a design reference for the control-plane API (typed knobs, explicit control points, auditable action journal). Running the core tests needs no GPU: `python tests/run_tests.py`.

## 7. LLMZero (closest prior work for LLM post-training)
- URL: https://github.com/amazon-science/LLMZero (CC BY-NC 4.0; verl 0.9.0-based)
- LLM agents (Claude Opus) propose GRPO hyperparameter changes plus a checkpoint to resume from, in a tree search (now ExTS), with an agentic early stopper.
- Reuse its prompts (paper App. I) and its metric/hyperparameter description files (App. H) as templates for our agent's observation format.

## 8. AgentHPOBench
- URL: https://github.com/OpenMOSS/AgentHPOBench
- Has a ready **`tasks/main/cifar10_airbench94`** task, plus TPE and BOHB baselines in `baselines/{tpe,bohb}/cifar10_airbench94`. Useful as a classical-HPO comparison harness and for intervention-space definitions.

## 9. autoresearch-automl (Centaur; LLM vs classical HPO)
- URL: https://github.com/ferreirafabio/autoresearch-automl
- Implementations of TPE, CMA-ES, SMAC and random search, LLM HPO and the Centaur hybrid (CMA-ES state shared with the LLM). This is a template for a strong classical baseline at equal compute.

## 10. read-tea-leaves
- URL: https://github.com/colinzhaoust/read-tea-leaves
- Benchmark and scorer for LLM forecasting of training curves. Use it to format curves for the agent (prefix + config + description) and as a forecasting/keep-stop baseline.
