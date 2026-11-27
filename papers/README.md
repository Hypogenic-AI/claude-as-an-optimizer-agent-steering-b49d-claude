# Downloaded Papers (42 PDFs, all validated as readable)

Paper-finder was unavailable (the service was down), so papers were found with the arXiv API and web search.
Deep-read notes are in `notes/deep_read_{A,B,C}.md`. Chunked pages are in `papers/pages/`.
Legend: **[DEEP]** = read in full; others = abstract/skim.

## A. LLM agents steering or tuning training (closest prior work)
1. **[DEEP]** Interactive Training: Feedback-Driven NN Optimization: Zhang, Lu, Deng, 2025 (EMNLP Demo). `2510.02297_interactive_training.pdf`. An LLM (o4-mini) halves or doubles the LR of a live run from loss logs. It is a demo with no tuned baseline.
2. **[DEEP]** Interactive Training 2: Auditable Control Plane for Live Model Training, 2026. `2607.18314_interactive_training_2.pdf`. A plan/act/reflect GPT-5.5 agent; Muon+AdamW GPT val loss 4.797 → 4.429, but as best of 10 rounds (not equal compute).
3. **[DEEP]** LLMZero: Discovering Adaptive Training Strategies for RL Post-Training via LLM Agents, 2026. `2606.18388_llmzero_adaptive_rl_posttraining.pdf`. Claude Opus does tree search over GRPO phases with checkpoint resume and an agentic early stop. It gains +1–3 pts over random/grid search, single seed.
4. **[DEEP]** Reading the Tea Leaves, Again: Can LLMs Predict LM Training Runs?, 2026. `2611.30141_llms_predict_training_runs.pdf`. LLM curve forecasting is roughly as good as LC-PFN. Good forecasts do not automatically give better stop/keep decisions.
5. **[DEEP]** Can LLMs Beat Classical HPO? A Study on autoresearch: Ferreira et al., 2026. `2603.24647_hpo_vs_llm_autoresearch.pdf`. TPE and CMA-ES beat LLM agents at equal compute. The Centaur hybrid (CMA-ES + LLM) wins.
6. **[DEEP]** AgentHPOBench, 2026. `2607.29626_agenthpobench.pdf`. 30 tasks including cifar10-airbench94. Agents "win" only under final-intervention scoring.
7. AgentHPO: LLM Agent for HPO: Liu et al., 2024. `2402.01881_agenthpo.pdf`.
8. Using LLMs for Hyperparameter Optimization: Zhang et al., 2023. `2312.04528_llm_for_hpo.pdf`. GPT-4 beats random search at a budget of 10.
9. LLAMBO: LLMs to Enhance Bayesian Optimization: Liu et al., ICLR 2024. `2402.03921_llambo.pdf`.
10. OPRO: Large Language Models as Optimizers: Yang et al., 2023. `2309.03409_opro_llm_as_optimizers.pdf`.
11. The AI Scientist: Lu et al., 2024. `2408.06292_ai_scientist.pdf`.
12. MLAgentBench: Huang et al., 2023. `2310.03302_mlagentbench.pdf`.
13. MLE-bench: Chan et al., ICLR 2025. `2410.07095_mle_bench.pdf`.

## B. Non-LLM adaptive / online training control (strong controller baselines)
14. **[DEEP]** Population Based Training: Jaderberg et al., 2017. `1711.09846_population_based_training.pdf`. Exploit/explore over checkpoints, the canonical "branch from checkpoints" baseline.
15. PB2: Population-Based Bandits: Parker-Holder et al., 2020. `2002.02518_pb2.pdf`.
16. AdaLRS: Loss-guided adaptive LR search, 2025. `2506.13274_adalrs.pdf`. Uses the loss slope to adjust the LR, with backtracking (rollback).
17. GreedyLR: Dynamic LR scheduling based on loss changes, 2025. `2512.14527_greedylr_dynamic_lr.pdf`.
18. **[DEEP]** AOS: Adaptive Optimizer Switching via Training-State Signals, 2026. `2608.01997_aos_optimizer_switching.pdf`. AdamW→SGD-M switching with momentum-state transfer.
19. Learning an Adaptive LR Schedule (RL controller): Xu et al., 2019. `1909.09712_learned_lr_schedule_rl.pdf`.
20. Hypergradient Descent: Baydin et al., ICLR 2018. `1703.04782_hypergradient_descent.pdf`.
21. Freeze-Thaw Bayesian Optimization: Swersky et al., 2014. `1406.3896_freeze_thaw_bo.pdf`. Learning-curve-based pause/resume.
22. VeLO: learned optimizer at scale: Metz et al., 2022. `2211.09760_velo_learned_optimizer.pdf`.

## C. Static optimizers and baselines
23. AdamW (Decoupled Weight Decay): Loshchilov & Hutter, ICLR 2019. `1711.05101_adamw.pdf`.
24. Lion (Symbolic Discovery of Optimization Algorithms): Chen et al., 2023. `2302.06675_lion.pdf`.
25. Muon is Scalable for LLM Training: Liu et al. (Moonshot), 2025. `2502.16982_muon_scalable.pdf`.
26. **[DEEP]** 94% on CIFAR-10 in 3.29 s (airbench): Keller Jordan, 2024. `2404.00498_airbench_cifar10.pdf`.
27. **[DEEP]** Fantastic Pretraining Optimizers and Where to Find Them: Wen et al., 2025. `2509.02046_fantastic_pretraining_optimizers.pdf`. Well-tuned AdamW removes most claimed speedups.
28. **[DEEP]** Benchmarking Optimizers for LLM Pretraining: Semenov et al., 2025. `2509.01440_benchmarking_optimizers_llm.pdf`.
29. **[DEEP]** AlgoPerf: Benchmarking NN Training Algorithms: Dahl et al., 2023. `2306.07179_algoperf.pdf`. Fair tuning protocol.
30. Schedule-Free (The Road Less Scheduled): Defazio et al., 2024. `2405.15682_schedule_free.pdf`.
31. **[DEEP]** The Ephemeral Cost of Switching Optimizers Across LLM Training Stages, 2026. `2610.22650_switching_optimizers_llm_stages.pdf`.
32. No Train No Gain: Kaddour et al., 2023. `2307.06440_no_train_no_gain.pdf`. Efficient-training tricks vanish under fair budgets.

## D. LR schedules, checkpoint averaging and merging
33. SGDR (warm restarts): Loshchilov & Hutter, 2017. `1608.03983_sgdr.pdf`.
34. SWA: Izmailov et al., 2018. `1803.05407_swa.pdf`.
35. **[DEEP]** LAWA: Early Weight Averaging meets High LRs: Sanyal et al., 2023. `2306.03241_lawa_early_weight_averaging.pdf`.
36. Stop Wasting My Time! (LAWA for ImageNet/BERT): Kaddour, 2022. `2209.14981_stop_wasting_time_lawa.pdf`.
37. Model Soups: Wortsman et al., 2022. `2203.05482_model_soups.pdf`.
38. Model Merging in Pre-training of LLMs: ByteDance Seed, 2025. `2505.12082_model_merging_pretraining.pdf`.
39. MiniCPM (WSD schedule): Hu et al., 2024. `2404.06395_minicpm_wsd.pdf`.
40. Understanding WSD LRs (river valley): Wen et al., 2024. `2410.05192_understanding_wsd_river_valley.pdf`.
41. Anytime Pretraining: horizon-free schedules with WA, 2026. `2602.03702_anytime_pretraining_wa.pdf`.

## E. LLM post-training
42. DeepSeekMath (GRPO): Shao et al., 2024. `2402.03300_deepseekmath_grpo.pdf`.
