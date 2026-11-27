# Deep Read C: CIFAR-10 speedrun testbed, checkpoint averaging, fair optimizer benchmarking, PBT

Scope: airbench (2404.00498, read in full), LAWA (2306.03241, read in full), Fantastic Pretraining Optimizers (2509.02046, main text plus App. C tables), Benchmarking Optimizers for LLM Pretraining (2509.01440, main text, takeaways, App. E tables), AlgoPerf (2306.07179, Secs. 2, 4, 7), PBT (1711.09846, Secs. 3-4). I also inspected `code/cifar10-airbench` and `code/Muon/muon.py`.

Research project: an LLM agent (Claude) watches training dynamics and checkpoints mid-run and decides what to do next (switch optimizer, change LR/WD schedule, roll back or branch, average checkpoints, early stop). It is compared against well-tuned static AdamW / SGD-momentum / Lion / Muon at equal compute. CIFAR-10 first, then LLM post-training.

---

## 1. airbench: "94% on CIFAR-10 in 3.29 Seconds on a Single GPU" (Keller Jordan, 2404.00498)

**Method.** This is a speedrun-optimized training recipe for CIFAR-10. The goal is the shortest A100 wall-clock to at least 94% mean test accuracy. Timing starts at first data access, a GPU warmup on dummy data is allowed, and TTA is allowed. Ingredients, in order of cumulative contribution (epochs-to-94%):
- Baseline: VGG-like net (1.97M params), Nesterov SGD, batch size 1024, label smoothing 0.2, triangular LR (start at 0.2x peak, peak at 20%, then decay), flip plus 2-px reflect-pad translate, flip-TTA. Reaches 94% in **45 epochs / 18.3 s**.
- Frozen **patch-whitening first conv** (2x2, 24 channels: 12 eigenvectors of the patch covariance plus their negations; bias trained for 3 epochs, then frozen). This is the single biggest win: **21 epochs / 8.0 s**.
- **Dirac (identity) init** of convs: 18 epochs / 6.8 s.
- **scalebias** (BN-bias LR x64): 13.5 epochs / 5.1 s.
- **Lookahead** (EMA of weights every 5 steps, with decay schedule 0.95^5 * (t/T)^3): 12.0 epochs / 4.6 s.
- **Multi-crop TTA** (6 views: identity and +-1 px translations, each with its mirror; weights 0.25/0.25/0.125x4): 10.8 epochs / 4.2 s.
- **Alternating flip** (random flip in epoch 1; after that, epochs alternate deterministically between flipped and unflipped): **9.9 epochs / 3.83 s**. With `torch.compile` it drops to **3.29 s** (same math).
- Feature contributions are roughly **additive** in epochs (Fig. 4). Multicrop TTA is the exception.

**Architecture** (airbench94): whiten conv(3->24, k=2, no pad) -> GELU -> 3 ConvGroups (widths 64, 256, 256). Each group is conv3x3 -> maxpool2 -> BN -> GELU -> conv3x3 -> BN -> GELU. Then maxpool3, a linear head (no bias), and scaling by 1/9. BN has no affine weight (bias only), eps=1e-12, and running-stat momentum 0.6 (PyTorch momentum=0.4). Feature maps are 31->15->7->3. The model runs in fp16 with channels_last; BN runs in fp32.

**Datasets.** Main: CIFAR-10. Generalization checks: CIFAR-100, CINIC-10, SVHN, and ImageNet ResNet-18 for altflip.

**Results.**
- airbench94: 94.01% (n=1000), 3.83 s (3.29 s compiled), 3.6e14 FLOPs.
- airbench95: 95.01%, 10.4 s.
- airbench96: 96.05%, 46.3 s.
- Without TTA: 93.2% / 94.4% / 95.6%.
- Variance at n=10,000 (Table 4): airbench94 with TTA has mean 94.01%, **test-set std 0.128%**, and distribution-wise std 0.029%. Without TTA: 93.25%, std 0.157%. 2x epochs gives 94.65%; 1.5x epochs and width gives 94.97%.
- The paper's power analysis: detecting a +0.02% change at p=0.05 (std 0.14%) needs about 133 runs. With airbench94 that is about 7 minutes.
- airbench96 roughly matches a standard ResNet-18 on CIFAR-10 (96.05% vs 96.01%, both with cutout). It beats ResNet-18 on CIFAR-100 by 1.7% with no re-tuning.
- Raw altflip table (n=400 each, 95% CI about +-0.014%): airbench94 without TTA, random/alt flip: 10 ep 93.10/93.28, 20 ep 93.74/93.87, 40 ep 94.01/94.07, 80 ep 94.12/94.16. With TTA: 10 ep 93.95/94.02, 20 ep 94.56/94.65, 40 ep 94.78/94.82.

**Metric and fairness.** Time-to-target (94%) on fixed hardware, with validity defined by the *mean* over many runs. The paper measures the "effective speedup" of a change by fitting a power law `error = c + b*epochs^a` to the baseline's epochs-vs-error curve and asking how many baseline epochs would match the new method's error. Power-law fits are more conservative than linear interpolation (27% vs 52% in their example).

**Code-level recipe details (legacy airbench94.py / `airbench/lib_airbench94.py`).**
- `hyp`: train_epochs 9.9, batch 1024, lr 11.5 ("per 1024 examples", decoupled), momentum 0.85 Nesterov, weight_decay 0.0153 ("per 1024 examples, decoupled from lr"), bias_scaler 64, label_smoothing 0.2, whiten_bias_epochs 3, translate 2, flip, BN momentum 0.6, tta_level 2.
- Decoupled parameterization:
  - `kilostep_scale = 1024*(1+1/(1-mom))` = 7850.7.
  - PyTorch `lr = 11.5/7850.7 = 1.465e-3` on a **sum-reduced** loss, which is equivalent to **lr ~1.50 on a mean loss**.
  - Per-step decay `lr*wd_param = 0.0153*1024/7850.7 ~ 2.0e-3`, which is equivalent to **SGD(lr=1.5, nesterov, m=0.85, weight_decay ~1.33e-3)** on a mean loss.
  - BN biases use lr x64 with the same absolute decay.
- The LR schedule in code is `triangle(start=0.2, peak=0.23, end=0.07)`. It ends at **0.07x, not 0**, which differs from the paper text.
- Lookahead EMA as above.
- Evaluation each epoch is on the **CIFAR-10 test set** (`val_acc` is really test accuracy).

### airbench94_muon.py (current record in repo README)
README: **94.01% mean (n=200), 2.59 s on a 400 W A100, 0.29 PFLOPs** (torch 2.4.1). airbench96_faster: 96.00% in 27.3 s (adds proxy-model data filtering, 45 epochs, cutout 12, translate 4, widths 128/384/512, depth 3; still Nesterov SGD).

Exact recipe (from code):
- **Epochs: 8**, i.e. `total_train_steps = ceil(8*len(loader))` = 8 x 25 = **200 steps**. **Batch size 2000** (drop_last, so 25 steps per epoch, using 50,000 images).
- **Muon** on all 4-D conv filters (whiten conv frozen): `lr=0.24, momentum=0.6, nesterov=True`, **3 Newton-Schulz steps** (bf16, coefficients 3.4445/-4.7750/2.0315), compiled.
  - This Muon is a custom variant: before each update it **renormalizes each filter tensor to Frobenius norm sqrt(out_channels)** (`p.data.mul_(len(p)**0.5/p.norm())`).
  - So there is **no weight decay on filters**; the weight-norm projection replaces it.
- **Nesterov SGD (momentum 0.85, fused)** for the other parameters: whiten bias (lr 0.053, linear decay to 0 over the first 3 epochs, then frozen via detach), BN biases (lr 0.053), head (lr 0.67).
  - wd = 2e-6*2000 = 4e-3, passed as `weight_decay=wd/lr`, so the absolute per-step decay is 4e-3 x (schedule factor).
  - The loss is **sum-reduced** and the head output is divided by width (256) instead of 1/9. Do not transfer these LR numbers to a mean-loss setup.
- **LR schedule:** pure linear decay from 1 to 0 over 200 steps, no warmup. Applied identically to Muon and SGD groups (except the whiten bias, which has its own schedule).
- **No Lookahead/EMA** in the Muon version. Label smoothing 0.2.
- **Augmentation:** alternating flip (random flip mask drawn once at epoch 0, whole set flipped on odd epochs) plus 2-px reflect-pad random translate. Whitening init from 5,000 train images.
- **TTA level 2** (6-view) for the reported accuracy. Per-epoch `val_acc` without TTA is also on the test set.
- `model.compile(mode="max-autotune")`. The compiled model is reused across 200 runs. The first run is a warmup on random labels.
- `research/airbench94_muon_simple.py` is the same recipe using `airbench.CifarLoader`.

### code/Muon/muon.py (reference Muon)
- `muon_update`: momentum `lerp` (EMA form, beta=0.95), Nesterov via `grad.lerp_(momentum, beta)` (note: this **mutates grad in place**), 4-D tensors flattened to (out, in*k*k), **5 NS steps** in bf16, scaled by `max(1, rows/cols)**0.5`.
- Decoupled WD: `p *= 1 - lr*wd`. Defaults: lr 0.02, momentum 0.95, wd 0.
- Classes:
  - `Muon` (distributed; needs `torch.distributed` initialized, so it **fails on a single GPU without init_process_group**).
  - `SingleDeviceMuon`.
  - `MuonWithAuxAdam` / `SingleDeviceMuonWithAuxAdam`: param groups with a `use_muon` flag, and an internal Adam for head, embeddings, and scalars (defaults lr 3e-4, betas (0.9,0.95), eps 1e-10).
- **For our runs use `SingleDeviceMuonWithAuxAdam`**, or the airbench-style Muon plus SGD pair.

### How easily can the loop be wrapped for mid-run switching and checkpointing? (Assessment)
Easy. It is about 450 lines, single file, with no framework.
- **Per-step control already exists.** LR is set explicitly every step (`group["lr"] = initial_lr * factor`). Replacing `factor` with an agent-controlled schedule is trivial. Optimizers live in a list (`optimizers=[opt1, opt2]`), so swapping the list mid-run swaps the optimizer. Each new optimizer needs fresh state; re-initializing Adam's v from zero calls for a short re-warmup.
- **Refactor needed.** `main()` is monolithic: it builds loaders and optimizers and runs all epochs. Split it into `init_run(seed, cfg) -> state` and `train_segment(state, n_steps, opt_cfg) -> metrics`, with an agent decision point between segments.
- **Checkpoint state = model.state_dict()** (about 2M params in fp16, roughly 4 MB, including BN running stats as buffers) **plus optimizer state_dicts, `step`, `loader.epoch`, the epoch-0 random flip mask (`loader.proc_images['flip']`), and the torch/CUDA RNG state.**
  - Snapshots can be kept **in GPU memory** (deepcopy), so rollback and branching cost essentially nothing.
  - For exact reproducibility, either persist `proc_images` or re-seed before the first `__iter__`. The `utils.CifarLoader` forbids changing images or labels after epoch 0.
- **Caveat 1, precision:** the model is `.half()` (pure fp16 params) and Muon/SGD update fp16 weights directly. **AdamW/Lion on fp16 params is unsafe**: eps underflows, there is no master copy, and Lion's sign updates are coarse. For a fair multi-optimizer study, keep fp32 params with bf16/fp16 autocast. Re-time the baseline after that change, since it may cost some speed.
- **Caveat 2, evaluation leak:** airbench reports per-epoch accuracy on the **test set**. The agent must only see a **held-out validation split** carved from train (e.g. 5k of the 50k). That changes the baseline accuracy slightly (45k train), so re-establish baselines on the same split.
- **Caveat 3, torch.compile:** the compiled model is reused across runs (good). Changing parameter dtypes or `requires_grad` (whiten bias freeze is handled via `.detach()`, which is fine) can trigger recompiles. Optimizer swaps do not recompile the model. Muon's NS function is compiled separately.
- **Caveat 4, the run is tiny:** 200 steps in about 2.6 s. LLM-agent latency (seconds per decision) will dwarf GPU time, so **compute must be measured in steps/epochs/FLOPs, not wall clock**. With 8 epochs, agent decision points are naturally per epoch (8 decisions) or per few steps.
  - For a more meaningful dynamics-steering study, consider longer budgets (e.g. airbench94 at 16-40 epochs, or airbench96 at 40-45 epochs). There the static-schedule baseline is less saturated and noisy ±0.15% effects become detectable with ~20-50 seeds.
- **Checkpoint averaging and BN:** averaging weights needs a **BN-statistics recompute** (a forward pass over about 5-10k train images in train mode), or else averaging of the running buffers. SWA requires this, and LAWA (below) flags it as a constraint for BN models. Lookahead in legacy airbench94 averages all float state including BN buffers, which is a usable shortcut.

**Implications for our experiments.**
- Use **airbench94_muon** (Muon static baseline, 8 epochs) and legacy **airbench94** (Nesterov SGD static baseline, 9.9 epochs, Lookahead) as the CIFAR-10 testbeds. Their hyperparameters are already heavily tuned (speedrun-tuned) for time-to-94%, which makes them a demanding "well-tuned static" bar.
- AdamW and Lion baselines on this net do not exist in the repo. We must tune them ourselves with the same budget, using fp32 params.
- Expect the agent's headroom to be small. Run-to-run std is about 0.13% with TTA, so use **n>=20-50 seeds per arm** and report mean ± CI.

---

## 2. LAWA: "Early Weight Averaging meets High Learning Rates for LLM Pre-training" (Sanyal et al., 2306.03241; WANT@NeurIPS'23)

**Method.** LAtest Weight Averaging: keep a FIFO queue of the **last k checkpoints, spaced ν steps apart**, and report their uniform average (post hoc, outside the training trajectory, so training continues unchanged). This is a modification of Kaddour (2022) that decouples `interval` (how often to emit an averaged model) from k and ν.
- Intuition: averaging acts as a **surrogate LR decay** decoupled from the optimizer (Sandler et al.). High LR moves fast along flat directions while oscillating in sharp ones, and averaging cancels the oscillation. Distant checkpoints are more diverse, which helps the "ensemble" effect.

**Setup.**
- nanoGPT-2 small/medium/large (125M/355M/770M) on OpenWebText (9B tokens), 70K steps, batch 131K tokens, seq 1024. AdamW from Sophia's baseline but with **10x the grid-searched LR** (e.g. 6e-3 vs 6e-4 for 125M) and 2x batch.
- Also a post hoc analysis of public **Pythia 1B-12B** checkpoints (saved every 1K steps, 207B tokens), and a 422M UNet diffusion model.
- Baselines: original run; **EMA** (decay 0.9, every step); **SWA** (starting at 75% with a new cosine SWA scheduler, averaging every 10 steps).
- Metrics: validation loss/perplexity; zero-shot Lambada, ARC-e, SciQ, BoolQ, WikiText; FID for diffusion.
- LAWA settings: k=5, ν in {200, 1K} for nanoGPT. For Pythia: interval 3K, k=5, ν=1K, starting at 21K.

**Results.**
- Final validation loss at 70K steps:
  - 125M: orig 2.963 / EMA 2.949 / SWA 2.952 / **LAWA 2.917**.
  - 355M: 2.855 / 2.845 / 2.837 / **2.819**.
  - 770M: 2.977 / 2.968 / 2.961 / **2.908**.
- High-LR runs gain more from LAWA. The LAWA curve of the high-LR run **tracks the curve of a properly tuned low-LR run**, closing the generalization gap.
- Gains are largest early-to-mid training and shrink near the end as the LR schedule decays.
- **Early SWA diverges**: SWA started early in training fails.
- Pythia: LAWA saves up to about 4K GPU-hours to reach a given perplexity. It smooths over loss spikes (Pythia-6.9B), and zero-shot scores improve at 48K-105K steps.
- Ablations (Pythia-1B): k=5 is about as good as k=10 and better than k=2; **ν=1K-2K beats 5K-10K** (recent checkpoints are better).
- Averaging **does not help in the very first phase** (Pythia-1B before about 8K steps). This aligns with when checkpoints become **linearly mode connected**: 2K vs 20K shows a loss barrier, while 10K vs 30K and 80K vs 140K are connected.

**Fair-comparison caveat.** No equal-compute tuning of the baseline LR. LAWA is applied to an intentionally too-high LR, and the low-LR baseline was not re-tuned with the same budget. The gains over a *well-tuned* schedule are small at end of training.

**Implications for us.**
- "Average checkpoints" is a legitimate, nearly free agent action. It is **most valuable mid-run or when LR is high** (or when the agent wants an early-stop model without a decay phase). It adds little at the end of a properly decayed schedule.
- Use **k~5 recent checkpoints at moderate spacing**, only **after linear mode connectivity** is reached (not in the first ~10-15% of training).
- For BN nets (airbench), **recompute BN stats** after averaging.
- An agent "early stop + average" policy should be compared against a static baseline whose schedule is re-tuned for that shorter budget (see AlgoPerf §2.3.3).

---

## 3. "Fantastic Pretraining Optimizers and Where to Find Them" (Wen, Hall, Ma, Liang; 2509.02046)

**Method and protocol (the key reference for "well-tuned static baseline").**
- 11 optimizers: AdamW, NAdamW, Mars, Cautious, Lion, Adam-mini, Muon, Scion, Kron (PSGD), Soap, and Sophia.
- Llama-2-style models of 130M/300M/520M/1.2B (32 layers, seq 4096) at **1x/2x/4x/8x Chinchilla** (20 tokens/param). Data: DCLM-baseline + StarCoder V2 + ProofPile 2. JAX on TPU v5. Metric: **final C4/EN validation loss**, plus 10 downstream tasks.
- **Phase I:** coordinate descent per optimizer, starting from the hyperparameters in that optimizer's paper. Every hyperparameter is swept one at a time over a grid: LR, WD, warmup, β1, β2, ε, grad-clip, batch size, min-LR ratio, and optimizer-specific knobs. A new value is accepted only if loss improves by more than 3e-3. Repeat until no further improvement. This is done in 6 regimes (130M/300M/520M at 1x Chinchilla; 130M at 2x/4x/8x).
- **Phase II:** identify **scaling-sensitive** hyperparameters (those whose near-optimal set, within 6.4e-3 of the best loss, does not share a common value across regimes) and re-sweep only those in 6 more regimes.
  - Sensitive hyperparameters: AdamW (LR, warmup, WD, batch), Lion (LR, β2), Muon (LR only), Soap (LR, warmup, block size), NAdamW (LR, warmup).
- **Phase III:** fit per-hyperparameter scaling laws `h(N,D) = αN^-A D^-B + β` and extrapolate to 1.2B. Predicted hyperparameters land within 3e-3 of a full sweep.
- **Speedup metric:** fit AdamW `L(D) = αD^-B + β` per model size, then map each optimizer's loss to the AdamW-equivalent data budget. Speedup = D_AdamW / D_opt.

**Key findings.**
1. **Under-tuned baselines create fake speedups.** Tuning only the LR of the GPT-3 recipe for a 130M model (6e-4 -> 8e-3) gives about a **2x speedup** over the commonly used AdamW baseline.
2. **Hyperparameters do not transfer across optimizers.** Lion's optimal WD is about **0.6-0.7** versus about **0.1** for AdamW. Kron needs WD about 0.5.
3. **The real speedup is at most about 1.4x** over well-tuned AdamW (130M). Matrix-based optimizers (Muon, Soap, Kron, Scion) give about **1.3x** under 520M. This **shrinks to about 1.1x at 1.2B** (8x Chinchilla), and a scaling-law fit predicts Muon is slightly *worse* than AdamW at 7B / 1x Chinchilla.
4. Variance-reduced Adam variants (NAdamW, Mars, Cautious) give a small but consistent lift. **Lion and Adam-mini track AdamW**, within about 5% slowdown; Lion's gap to AdamW widens with model size.
5. **Muon is best at 1-4x Chinchilla; Soap and Kron overtake it at 8x+** (also at 16x for 130M/300M).
6. **Early loss curves mislead.** Rankings flip during LR decay (Fig. 5: e.g. Muon with WD=0 looks faster early but plateaus). The paper therefore recommends judging **only final checkpoints at the target budget**.
7. Shared phenomena across optimizers: parameter norm tracks the LR schedule when WD > 0; gradient norm *rises* during LR decay without a loss increase; train and eval loss move together for all optimizers (no optimizer-specific generalization gap in this regime).

**Concrete tuned hyperparameters (130M, 1x Chinchilla, from App. C).**
- **AdamW:** lr 8e-3, wd 0.1, β1 0.9, β2 0.98, ε 1e-20 (insensitive), warmup 2000, grad-clip 1, min-LR 0, batch 128 (×4096 tokens).
  - Ablations: lr 4e-3 -> 3.550 vs 3.529; lr 0.032 diverges; warmup 500 diverges; wd 0 -> 3.545, wd 0.2 -> 3.536.
- **Lion:** lr 2e-3 (1e-3 equally good; 4e-3 diverges), β1 0.9, β2 0.95, **wd 0.7** (0.6 best: 3.549 vs 3.570 at wd 0), warmup 2000, batch 128. So LR is about 4-8x smaller than AdamW and WD about 6x larger.
- **Muon:** Muon lr 0.016 (0.008 -> 3.491, 0.032 -> 3.484, 0.128 -> 3.688), Muon momentum 0.95 (0.8 is worse), Adam lr for non-matrix params 0.0032, β1 0.8, β2 0.98, WSD schedule with 80% decay, linear, **no warmup**, wd 0.1 (wd 0 -> 3.532 vs 3.464), batch 128 (256 -> 3.504).
- At 520M, best LRs are about 4e-3 to 8e-3 for AdamW-likes. **Separate LR tuning for Muon's matrix vs embedding/head params** improves Muon.
- Soap (520M): lr 8e-3, β1 0.95, β2 0.99, block 512, wd 0.1, warmup 1000.

**Implications for us.**
- Defines what "well-tuned static" means. Use **per-optimizer coordinate-descent or random search** at equal budget over LR, WD, warmup, β's, and schedule end-value. Never copy one optimizer's WD/LR to another. Evaluate at the **end of the full budget**.
- Directly relevant to the agent: an agent that **switches optimizer or judges branches from early loss** risks being fooled by the "early curves mislead" effect. Branch comparisons should project forward or use an LR-decayed probe (e.g. a quick cooldown) before comparing.
- Expected optimizer-choice effect sizes are modest (1.1-1.4x data efficiency). An agent's claimed gains must clear this bar with a properly tuned baseline.

---

## 4. "Benchmarking Optimizers for Large Language Model Pretraining" (Semenov, Pagliardini, Jaggi; 2509.01440)

**Method.**
- 11 optimizers: AdamW, ADOPT, AdEMAMix, Lion, Signum, Muon, D-Muon (Muon with WD on all params), SOAP, Sophia, SF-AdamW, Prodigy, MARS.
- Llama-like models of 124M, 210M, 583M, 720M dense plus a 520M MoE, trained on FineWeb, GPT-2 tokenizer, seq 512.
- Batches: 124M at 16k / 131k / 262k tokens; 210M at 131k; 583M at 2M; 720M at 1M.
- Horizons: 1-16.8B tokens (124M/210M), 8/16/48B (720M), both below and beyond Chinchilla.
- About 2,900 runs and about 30k GPU-hours.
- **Tuning protocol:** each optimizer is tuned extensively near the Chinchilla horizon (2.1B tokens for 124M, 16B for 720M); hyperparameters are then reused for longer horizons. Results are carried from small to large scale. Cosine schedule by default, **decaying to 0.01x peak** (not 0.1x). WSD uses half the cosine LR, 20% cooldown, and a (1-√x) shape.

**Takeaways (numbered as in the paper).**
- T1/T10: **AdEMAMix and MARS are the best overall**, especially at 720M / 1M batch. D-Muon is consistently strong. Sign-based methods (Lion, Signum) benefit from large batch but **scale poorly** with model size. Sophia diverges at small batch.
- T2: many methods beat AdamW at large batch. Once hyperparameters are re-tuned for the longest horizon, doubling iterations does not change the ranking.
- T3: **weight decay matters**. Large decoupled WD (0.5+) helps short runs; **WD 0.1 is a robust default for long runs**. Plain Muon (no WD on matrices) underperforms. Adding WD to all parameters (D-Muon) fixes it, with a major improvement at all sizes (Fig. 4).
- T4: LR tuned near Chinchilla transfers to 8x longer runs. Sign methods and Sophia diverge at LR 2e-3, while SF-AdamW, SOAP, and D-Muon like the larger LR.
- T5: **warmup about 2k steps** is typical but optimizer-dependent. Sign-based methods, SF-AdamW, and Sophia prefer long warmup (up to 25% of T).
- T6: **scheduler choice is optimizer-dependent.** Cosine is best for most, linear for sign-based/SOAP/MARS, and **WSD for Muon**.
- T8: **decay the LR below 0.1x peak** (0.01x or lower).
- T9: codebase defaults (final LR, z-loss, WD) change both absolute loss and rankings.
- T11: wall-time per step is similar except SOAP, which slows with size.
- T14: **β2 must increase for longer training** (e.g. 0.999 -> 0.9999).
- T15: WSD gives flat gradient-norm trajectories, while cosine/linear show rising gradient norm late in training.

**Best hyperparameters, 124M (bold entries in App. E; small batch 32x512 / large batch 256x512).**
- **AdamW:** lr 5e-4 / 1e-3; warmup 3000 / 2000; wd 0.1 / 0.1; cosine; clip 0.5 / 0.5; β1 0.8 / 0.8; β2 0.999 / 0.999; final LR 1e-2x (cosine).
- **Lion:** lr 1e-4 / 1e-3; warmup 3000 / 32000 (very long); wd 0.5 / 0.1; cosine / linear; β1 0.9 / 0.9; β2 0.99 / 0.99. The Discussion says β1=0.99 is consistently best for Lion; the tables bold 0.9.
- **Muon:** Adam-LR (1-D params) 1e-3; Muon lr 0.01; momentum 0.99 / 0.95; Nesterov; warmup 3000 / 2000; wd 0.1; **WSD**; clip 0.5; 1-D Adam β1 0.8, β2 0.999; NS 5 steps (a=3.4445, b=-4.7750, c=2.0315).
- **D-Muon:** lr 1e-3 (at the D-Muon scale), momentum 0.95, wd 0.1 on all params, Nesterov.
- At 210M: same hyperparameters except **sign-based methods' peak LR halved (1e-3 -> 5e-4)**.

**Implications for us.**
- Second independent confirmation that "well-tuned" means a per-optimizer search over LR, WD, warmup, β's, scheduler type, *and* final-LR fraction.
- Defaults that matter: decay to about 1% of peak; WD 0.1 for AdamW/Muon-family; large WD and small LR for Lion; WSD for Muon.
- **An agent that can change the schedule mid-run is in effect searching over these same knobs online.** A fair baseline must therefore have tuned schedule shape and final LR, or the agent will "win" by fixing a bad default (cf. LR-decay-to-0.1x).
- For LLM post-training, the T14 β2-vs-horizon and T3 WD-vs-horizon interactions are levers the agent could plausibly exploit.

---

## 5. AlgoPerf: "Benchmarking Neural Network Training Algorithms" (Dahl, Schneider, Nado et al.; 2306.07179)

**Method.** A competitive **time-to-result** benchmark on fixed hardware (8x V100).
- Score = wall-clock time to reach a pre-set **validation and test target**.
- 8 fixed workloads: Criteo DLRM, fastMRI U-Net, ImageNet ResNet-50 and ViT, LibriSpeech Conformer and DeepSpeech, OGBG GNN, WMT Transformer. Each has a max runtime.
- Plus **randomized/held-out workload variants** (activation, normalization, or width changes) to penalize brittle methods.
- CIFAR-10 is only a *development* workload, used for the motivating experiments. It is not a scored workload.

**Fair-budget methodology (key points).**
- **Training curves cross**, so curve-vs-curve comparison is ill-posed. Use **time to a fixed, competitive target**.
- **Target setting:** 4 standard algorithms (AdamW, NadamW, Nesterov, Heavy Ball), 200 quasirandom trials each on workload-agnostic search spaces at 0.75x the max runtime. The best configuration is re-run with 20 seeds. Validation target = median best validation error; test target = worst test error among the seeds that hit the validation target.
- **The tuning protocol is part of the algorithm.**
  - The same optimizer with a different search space gives a different result. AdamW Narrow beats AdamW Broad on every workload at 20 trials (Table 6).
  - Tuning for "best error at budget T" differs from tuning for "fastest to target". A longer cosine schedule looks "slower" (Fig. 4: ResNet-50 at 186k vs 233k-step budgets reach the same error).
  - Compare only results tuned for the same criterion.
- **External tuning ruleset:** 20 quasirandom trials from the submission's own search space, × **5 independent studies**. Per study, the fastest trial to the validation target is picked and its time to the test target is scored. Score = median over the 5 studies.
- **Self-tuning ruleset:** zero external trials, all adaptation on the clock, 3x runtime budget. **Our agent is effectively a self-tuning submission**: its decisions happen inside the run.
- **Scoring:** performance profiles ρ(τ), integrated up to τ=4 into a [0,1] benchmark score. Held-out workload failures void the corresponding fixed-workload credit.
- **Submission API:** update_params, data_selection, init_optimizer_state, get_batch_size. Submissions may tune regularization strength already present (dropout, label smoothing, WD) but not add augmentations or architecture changes. They may control BN-statistics updates.
- **Workload sensitivity (CIFAR-10 WRN-28-10):** Nesterov beats AdamW on the standard stride (test error 3.76% vs 4.07%). With 1x1 stride in the last group, Nesterov degrades to 7.26% (initial Hessian max-eigenvalue jumps from 32 to 1052) while AdamW stays at 4.20%. **Nesterov plus 1000-step warmup recovers 3.78%.** Similar flips occur for ResNet-200 with extra BN (Nesterov untrainable; fixed by gradient clipping) and Pre-LN vs Post-LN.
- **Per-workload tuning matters:** Φ(H) ≥ 0.17. Any single shared hyperparameter point is at least 17% worse on some workload.
- **Baselines (Table 13, runtime score):** NadamW 0.85, AdamW 0.60, LAMB 0.25, Adafactor 0.24, SAM 0.12, Nesterov 0 and Heavy Ball 0 (with broad search spaces; an OptList fixes them partly), Shampoo 0.85 (steps).
- Search spaces (Table 8), AdamW/NadamW: LR log[1e-5, 1e-1], WD log[1e-5, 1], 1-β1 log[1e-3, 1], 1-β2 log[1e-3, 1], warmup in {2, 5, 10}%, cosine decay, label smoothing {0, 0.1, 0.2}. Nesterov/HB: LR log[1e-3, 10], WD log[1e-7, 1e-2], warmup 5% + linear decay to {1e-2, 1e-3} x base, decay over [0.8, 1.0] of steps.

**Implications for us.**
- Adopt the **time-to-target (steps/FLOPs to reach X% val acc) plus final-accuracy-at-budget** pair of metrics. Report both, with the static baselines tuned *for the same criterion*.
- Give static baselines an explicit, equal **tuning budget** (e.g. 20 quasirandom trials over a stated search space, repeated over several studies/seeds). Count **all agent-run steps, including discarded branches and rollbacks**, toward the agent's compute.
- The agent resembles a **self-tuning** method. Its natural comparisons are (a) static baselines with *zero* per-workload tuning (defaults) and (b) static baselines with a k-trial tuning budget, at equal total compute.
- Workload variants (e.g. a stride change, no warmup) are good stress tests where *adaptive* intervention (adding warmup or clipping, switching SGD to Adam) could genuinely beat a static configuration.

---

## 6. Population Based Training (Jaderberg et al., DeepMind, 1711.09846)

**Method.** Train a population of N models in parallel, asynchronously.
- `step`: normal gradient steps under hyperparameters h.
- `eval`: periodic evaluation on the true target metric, which may be non-differentiable (BLEU, Inception score).
- `ready`: after enough steps since the last change.
- `exploit`:
  - **truncation selection**: if in the bottom 20%, copy weights and hyperparameters from a random top-20% member; or
  - **t-test selection**: compare against a random member with Welch's t-test on recent scores; or
  - **binary tournament**.
- `explore`: **perturb** each hyperparameter by ×0.8/×1.2 (×0.5/×2 for GANs), or **resample** from the prior.
- Result: an **adaptive hyperparameter schedule** plus model selection within a single training wall-clock.

**Experiments and results** (the baseline is random search with the same number of workers).
- **RL:**
  - DM Lab UNREAL (40 workers): 93% -> **106%** human-normalized.
  - Atari FuN (80 workers): 147% -> **181%** (Ms Pacman 6506 -> 9001).
  - StarCraft II A3C (30 workers): 36% -> 39%.
  - Hyperparameters tuned: LR, entropy cost, unroll length/intrinsic reward. Ready every 1e6-1e7 agent steps.
- **WMT14 En-De Transformer** (32 workers, 400k steps, Adam; LR plus three dropouts; ready every 2k steps; t-test exploit; perturb explore): BLEU newstest2012 23.71 -> **24.23**, test 22.30 -> **22.65**. It rediscovers an LR schedule resembling the hand-tuned warmup-then-decay.
- **CIFAR-10 GAN (WGAN-GP, DCGAN-like;** 45 workers; generator and discriminator LRs tuned separately; ready every 5k steps; truncation selection): CIFAR Inception score 6.39 -> **6.80** (ImageNet IS 6.45 -> 6.89). It learns irregular LR decay.
- **Ablations:**
  - Population ≥ 20 is needed (≤ 10 gives high variance); 20-40 is sufficient.
  - Truncation selection is better than binary tournament.
  - **Copying weights plus hyperparameters together** beats either alone.
  - **Adaptivity matters**: re-running with PBT's final hyperparameters fixed is worse than the PBT schedule.
  - In the toy example, most of the gain comes from **exploit** (copying/branching), with smaller gains from explore.

**Fairness note.** PBT's compute = N workers × full run, the same as the random-search baseline with N workers. It is an equal-compute comparison against *parallel search*, not against a single well-tuned run. Each final model also benefits from model selection on the eval metric.

**Implications for us.**
- PBT is the canonical **non-LLM baseline for "steering training from checkpoints"**: rollback/branch = exploit, LR/WD change = explore.
- Our agent should be compared against a **PBT-style (or simpler: greedy branch-and-select) controller at equal total compute**. Otherwise gains could come from branching/selection alone, not from LLM reasoning. Also compare against a random-action controller.
- PBT shows that the gains come mostly from (a) LR annealing discovered online, and (b) selection among branches. A well-tuned static schedule already captures (a) on supervised tasks; WMT's gain was only +0.35-0.5 BLEU.
- Note PBT's eval uses a validation metric. We must keep the test set untouched (the airbench caveat).

---

## Cross-paper synthesis: what "well-tuned static baseline" should mean for our study

1. **Per-optimizer tuning at equal budget** (Fantastic, Benchmarking, AlgoPerf).
   - Tune LR, WD, warmup, momentum/β's, schedule type, and final-LR fraction for *each* optimizer separately. Hyperparameters do not transfer (Lion WD ≈ 6x AdamW's; Muon wants WSD and WD on matrices).
   - Use a stated search space and a fixed trial count (e.g. 20-30 quasirandom trials, or coordinate descent), and report it.
2. **Tune for the evaluation criterion actually used** (AlgoPerf §2.3.3). If we score "accuracy at budget T", tune the static schedule for budget T (LR decays to ~0 at T). If we score "steps to target", tune for that criterion.
3. **Evaluate at end of budget, not mid-run** (Fantastic §4.2). Curves cross during decay. This also constrains the agent: comparing branches mid-run on raw loss is biased toward high-LR/low-WD choices that look good early.
4. **Equal compute accounting:** count every gradient step the agent spends, including discarded branches, probe runs, and averaging-related BN recomputes. Report wall-clock separately; LLM latency is excluded but reported.
5. **Seeds and statistics:** CIFAR-10 airbench std ≈ 0.13-0.16% per run (airbench Table 4). Use ≥ 20-50 seeds per arm and paired seeds where possible. Report mean ± 95% CI.
6. **Controls for the agent:** (a) a static tuned baseline per optimizer; (b) the best-of-4-optimizers static baseline (oracle choice); (c) a PBT/greedy branch-select controller at equal compute; (d) LAWA/EMA tail-averaging of the static baseline (nearly free; for a fair comparison, give the baseline the same averaging trick); (e) a random-action agent.

## Suggested CIFAR-10 hyperparameters (starting points and search ranges)

These are not directly from the papers above, except where noted. They combine the airbench code, the LLM-benchmark ratios, and widely used CIFAR practice. Treat them as **centers of a tuning grid**, then tune under the equal-budget protocol.

**Testbed A: airbench94 net** (fp32 params plus autocast for non-SGD optimizers; 45k train / 5k val split; budgets of 8-10 epochs as in the speedrun, plus a longer 20-40 epoch budget).
- **SGD-Nesterov** (from airbench, a known-good tuned point): mean-loss-equivalent lr ≈ 1.5, momentum 0.85, wd ≈ 1.3e-3 (coupled), BN-bias LR ×64, label smoothing 0.2. Triangular schedule (0.2x -> 1x at 23% -> 0.07x at end), batch 1024, 9.9 epochs, Lookahead EMA. Grid: lr ×{0.5, 0.7, 1, 1.4, 2}, wd ×{0.5, 1, 2}, momentum {0.8, 0.85, 0.9}.
- **Muon** (from airbench94_muon, a known-good tuned point): Muon lr 0.24, momentum 0.6, Nesterov, 3 NS steps, weight-norm projection, on conv filters. Nesterov SGD (momentum 0.85) for BN biases/whiten bias (lr 0.053) and head (lr 0.67), with sum-reduced loss. Linear decay to 0, no warmup, batch 2000, 8 epochs. Alternative using reference `SingleDeviceMuonWithAuxAdam`: Muon lr {0.01, 0.02, 0.05}, momentum 0.95, wd {0, 0.1 (decoupled ×lr)}; aux Adam lr {1e-3, 3e-3}, betas (0.8–0.9, 0.95–0.99); WSD or linear decay.
- **AdamW:** lr {1e-3, 2e-3, 4e-3, 8e-3}, decoupled wd {0.01, 0.05, 0.1, 0.5}, β1 {0.8, 0.9}, β2 {0.99, 0.999}, warmup {0, 5%, 20%}. Decay to ≤ 1% of peak (Benchmarking T8). BN biases are excluded from WD.
- **Lion:** lr = AdamW lr / {3, 10} (e.g. {1e-4, 3e-4, 1e-3}), wd = AdamW wd × {3, 10} (Fantastic: optimal Lion WD ≈ 0.6-0.7 vs AdamW's 0.1; LR about 4-8x smaller). β1 {0.9, 0.95}, β2 0.99, warmup {5%, 25%} (sign methods like long warmup). Linear decay.

**Testbed B: standard ResNet-18** (if a conventional net is wanted; long-standing CIFAR practice, not from these papers).
- SGD lr 0.1 (batch 128), momentum 0.9 Nesterov, wd 5e-4, cosine, about 200 epochs → about 95-95.5% (96% with cutout, per airbench Table 5 sources).
- AdamW lr 1e-3–3e-3, wd 0.05–0.5.
- Lion lr 1e-4–3e-4, wd 0.5–2.
- Muon (aux AdamW for the first conv, BN, and FC) lr 0.02, momentum 0.95, wd 0.1. Short-budget versions (e.g. 30 epochs) should re-tune LR.

## Key takeaways (10 lines)
1. airbench94_muon: 8 epochs (200 steps), batch 2000, Muon (lr 0.24, momentum 0.6, Nesterov, 3 NS steps, weight-norm projection instead of WD) on conv filters plus Nesterov SGD (momentum 0.85) on biases/head. Linear LR decay to 0, no warmup; label smoothing 0.2; alternating flip + 2-px translate; 6-view TTA. Result: 94.01% (n=200) in 2.59 s on an A100.
2. Legacy airbench94: 9.9 epochs, batch 1024, Nesterov SGD (≈ lr 1.5 on a mean loss, momentum 0.85, wd ≈ 1.3e-3), BN-bias LR ×64, triangular LR (0.2 -> 1 -> 0.07), Lookahead EMA. 94.01% in 3.83 s (3.29 s compiled). Per-run std ≈ 0.13% with TTA (0.16% without).
3. The code is easy to wrap: LR is set per step and optimizers sit in a list. Checkpoints are about 4 MB and can live in GPU memory. Required changes: split `main()` into segments; save loader.epoch, flip mask, and RNG state; use fp32 params for AdamW/Lion (the model is fp16); use a held-out val split (airbench evaluates on the test set); recompute BN stats after averaging.
4. Fantastic Optimizers: properly tuned AdamW erases most claimed 2x speedups. The true best speedup is ≤ 1.4x, shrinking to about 1.1x at 1.2B. Hyperparameters do not transfer between optimizers (Lion WD ≈ 0.6–0.7 vs AdamW 0.1).
5. Mid-run loss curves mislead because rankings flip during LR decay. Judge at end of budget. This applies to the agent's own branch comparisons too: use cooldown probes or forward projections.
6. EPFL benchmark: decay LR to ≤ 1% of peak, WD 0.1 is a robust default, WD on Muon matrices (D-Muon) is crucial, WSD suits Muon, cosine suits AdamW, sign-based methods need long warmup and small LR, and β2 should grow with horizon.
7. AlgoPerf: the tuning protocol is part of the algorithm. Use time-to-target or accuracy-at-budget with baselines tuned for the same criterion, an equal and stated trial budget (20 quasirandom trials × 5 studies), and count all of the agent's compute. The agent effectively belongs to the "self-tuning" ruleset.
8. AlgoPerf's CIFAR WRN example: small architecture changes flip the Nesterov vs AdamW ranking; adding warmup rescues Nesterov. These workload variants are good tests of adaptive intervention.
9. LAWA: averaging the last ~5 checkpoints (~1–2K steps apart) acts as a surrogate LR decay. Gains are large at high LR and mid-run, small after full decay, absent before linear mode connectivity, and SWA started early diverges. Checkpoint averaging is a cheap agent action, best used mid-run or with early stopping.
10. PBT: exploit (copy the best weights) plus explore (perturb hyperparameters ×0.8/×1.2) at equal population compute beats random search. Most of the gain comes from branching/selection and online LR annealing. Our agent must be compared against a PBT/greedy-branch controller and a random-action controller at equal total compute.
