| task | metric | seeds | claude_agent | frozen_agent | best static (oracle) | claude - best static, pp [95% CI] (W/T/L) | claude - frozen, pp [95% CI] (W/T/L) | non-default frac | tokens / run | Claude s / run |
|---|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10 (main study, v9) | test acc | 10 | 94.09 | 93.61 | adamw 93.70 | +0.40 [+0.25, +0.55] (10/0/0) | +0.48 [+0.36, +0.61] (10/0/0) | 0.312 | 254,298 | 59.88 |
| CIFAR-100 | test acc | 10 | 73.58 | 71.86 | sgd_momentum 73.55 | +0.03 [-0.36, +0.42] (7/0/3) | +1.73 [+1.45, +2.00] (10/0/0) | 0.312 | 254,994 | 69.72 |
| SVHN | test acc | 10 | 97.44 | 97.06 | adamw 97.13 | +0.31 [+0.24, +0.38] (10/0/0) | +0.38 [+0.34, +0.43] (10/0/0) | 0.338 | 249,480 | 65.51 |
| GSM8K SFT (Qwen2.5-0.5B base) | test exact match | 5 | 35.41 | 33.84 | lion 35.44 | -0.03 [-1.33, +1.26] (2/0/3) | +1.56 [+0.00, +3.12] (4/0/1) | 0.425 | 312,181 | 87.91 |
| 4x4-digit multiplication SFT (Qwen2.5-0.5B base) | test exact match | 5 | 88.84 | 88.86 | adamw 88.90 | -0.06 [-1.91, +1.79] (3/1/1) | -0.02 [-1.80, +1.76] (3/1/1) | 0.25 | 260,516 | 71.24 |

### CIFAR-10 (main study, v9)

| arm | mean test | sd | n | mean val |
|---|---|---|---|---|
| claude_agent | 94.09 |  | 10 |  |
| frozen_agent | 93.61 |  | 10 |  |
| static_adamw | 93.70 |  | 10 |  |
| static_sgd_momentum | 93.38 |  | 10 |  |
| static_lion | 91.34 |  | 10 |  |
| static_muon | 93.45 |  | 10 |  |
| rule_based | 93.60 |  | 10 |  |
| random_controller | 81.65 |  | 3 |  |
- gain_vs_best_static: +0.40 [+0.25, +0.55] (10/0/0); per seed {'0': 0.61, '1': 0.63, '2': 0.41, '3': 0.63, '4': 0.6, '5': 0.17, '6': 0.19, '7': 0.33, '8': 0.29, '9': 0.1}
- gain_vs_frozen: +0.48 [+0.36, +0.61] (10/0/0); per seed {'0': 0.41, '1': 0.42, '2': 0.51, '3': 0.83, '4': 0.55, '5': 0.59, '6': 0.47, '7': 0.28, '8': 0.57, '9': 0.21}
- frozen_vs_best_static: -0.09 [-0.24, +0.06] (4/0/6); per seed {'0': 0.2, '1': 0.21, '2': -0.1, '3': -0.2, '4': 0.05, '5': -0.42, '6': -0.28, '7': 0.05, '8': -0.28, '9': -0.11}
- gain_vs_rule: +0.49 [+0.31, +0.67] (10/0/0); per seed {'0': 0.56, '1': 0.29, '2': 0.4, '3': 1.02, '4': 0.51, '5': 0.63, '6': 0.36, '7': 0.24, '8': 0.7, '9': 0.21}
- agent: {"n_runs": 10, "n_decisions": 80, "nondefault_fraction": 0.312, "action_type_counts": {"set_regularization": 10, "continue": 55, "set_averaging": 10, "average": 5}, "probe_type_counts": {}, "tool_usage_rate_per_decision": {}, "race_available_decisions": 50, "race_adoptions": 0, "empty_or_failed_responses": 0, "tokens_per_run": 254298.0, "claude_latency_s_per_run": 59.88, "claude_calls_per_run": 8.0, "run_wall_s_mean": null}

### CIFAR-100

| arm | mean test | sd | n | mean val |
|---|---|---|---|---|
| claude_agent | 73.58 | 0.41 | 10 | 73.82 |
| frozen_agent | 71.86 | 0.26 | 10 | 72.10 |
| static_adamw | 72.25 | 0.36 | 10 | 72.44 |
| static_sgd_momentum | 73.55 | 0.43 | 10 | 73.78 |
| static_lion | 66.77 | 0.30 | 10 | 67.22 |
| static_muon | 72.02 | 0.15 | 10 | 72.22 |
| rule_based | 71.86 | 0.27 | 10 | 72.19 |
| random_controller | 61.27 | 15.85 | 10 | 61.41 |
| scripted_pilot_best | 73.52 | 0.32 | 10 | 73.73 |
- gain_vs_best_static: +0.03 [-0.36, +0.42] (7/0/3); per seed {'0': 0.4, '1': 0.18, '2': -0.26, '3': -1.33, '4': 0.26, '5': -0.35, '6': 0.37, '7': 0.28, '8': 0.3, '9': 0.43}
- gain_vs_best_static_by_val: +0.03 [-0.36, +0.42] (7/0/3); per seed {'0': 0.4, '1': 0.18, '2': -0.26, '3': -1.33, '4': 0.26, '5': -0.35, '6': 0.37, '7': 0.28, '8': 0.3, '9': 0.43}
- gain_vs_frozen: +1.73 [+1.45, +2.00] (10/0/0); per seed {'0': 1.71, '1': 1.52, '2': 1.37, '3': 1.35, '4': 2.48, '5': 1.28, '6': 2.09, '7': 1.64, '8': 1.74, '9': 2.07}
- frozen_vs_best_static: -1.70 [-2.01, -1.39] (0/0/10); per seed {'0': -1.31, '1': -1.34, '2': -1.63, '3': -2.68, '4': -2.22, '5': -1.63, '6': -1.72, '7': -1.36, '8': -1.44, '9': -1.64}
- gain_vs_scripted_pilot_best: +0.07 [-0.02, +0.15] (4/5/1); per seed {'0': 0.0, '1': -0.05, '2': 0.0, '3': 0.0, '4': 0.18, '5': 0.0, '6': 0.0, '7': 0.01, '8': 0.24, '9': 0.28}
- gain_vs_rule: +1.73 [+1.47, +1.99] (10/0/0); per seed {'0': 1.92, '1': 1.6, '2': 1.41, '3': 1.28, '4': 2.29, '5': 1.18, '6': 2.09, '7': 1.66, '8': 1.91, '9': 1.92}
- agent: {"n_runs": 10, "n_decisions": 80, "nondefault_fraction": 0.312, "action_type_counts": {"set_regularization": 10, "continue": 55, "set_averaging": 9, "average": 6}, "probe_type_counts": {}, "tool_usage_rate_per_decision": {}, "race_available_decisions": 50, "race_adoptions": 0, "empty_or_failed_responses": 0, "tokens_per_run": 254994.0, "claude_latency_s_per_run": 69.72, "claude_calls_per_run": 8.0, "run_wall_s_mean": 203.7}

### SVHN

| arm | mean test | sd | n | mean val |
|---|---|---|---|---|
| claude_agent | 97.44 | 0.06 | 10 | 96.57 |
| frozen_agent | 97.06 | 0.04 | 10 | 96.09 |
| static_adamw | 97.13 | 0.07 | 10 | 96.21 |
| static_sgd_momentum | 96.95 | 0.08 | 10 | 95.99 |
| static_lion | 96.49 | 0.10 | 10 | 95.71 |
| static_muon | 97.10 | 0.08 | 10 | 96.12 |
| rule_based | 97.03 | 0.04 | 10 | 96.20 |
| random_controller | 96.07 | 1.64 | 10 | 95.15 |
| scripted_pilot_best | 97.44 | 0.06 | 10 | 96.56 |
- gain_vs_best_static: +0.31 [+0.24, +0.38] (10/0/0); per seed {'0': 0.142, '1': 0.223, '2': 0.384, '3': 0.369, '4': 0.288, '5': 0.315, '6': 0.307, '7': 0.496, '8': 0.265, '9': 0.323}
- gain_vs_best_static_by_val: +0.31 [+0.24, +0.38] (10/0/0); per seed {'0': 0.142, '1': 0.223, '2': 0.384, '3': 0.369, '4': 0.288, '5': 0.315, '6': 0.307, '7': 0.496, '8': 0.265, '9': 0.323}
- gain_vs_frozen: +0.38 [+0.34, +0.43] (10/0/0); per seed {'0': 0.315, '1': 0.296, '2': 0.446, '3': 0.338, '4': 0.419, '5': 0.396, '6': 0.38, '7': 0.496, '8': 0.357, '9': 0.4}
- frozen_vs_best_static: -0.07 [-0.11, -0.03] (1/1/8); per seed {'0': -0.173, '1': -0.073, '2': -0.061, '3': 0.031, '4': -0.131, '5': -0.081, '6': -0.073, '7': 0.0, '8': -0.092, '9': -0.077}
- gain_vs_scripted_pilot_best: +0.01 [-0.01, +0.02] (5/3/2); per seed {'0': 0.0, '1': 0.035, '2': 0.0, '3': 0.008, '4': 0.023, '5': 0.023, '6': 0.012, '7': 0.0, '8': -0.019, '9': -0.012}
- gain_vs_rule: +0.41 [+0.36, +0.46] (10/0/0); per seed {'0': 0.38, '1': 0.323, '2': 0.476, '3': 0.346, '4': 0.476, '5': 0.442, '6': 0.415, '7': 0.526, '8': 0.353, '9': 0.38}
- agent: {"n_runs": 10, "n_decisions": 80, "nondefault_fraction": 0.338, "action_type_counts": {"set_regularization": 10, "set_averaging": 10, "continue": 53, "average": 7}, "probe_type_counts": {}, "tool_usage_rate_per_decision": {}, "race_available_decisions": 50, "race_adoptions": 0, "empty_or_failed_responses": 0, "tokens_per_run": 249480.1, "claude_latency_s_per_run": 65.51, "claude_calls_per_run": 8.0, "run_wall_s_mean": 206.3}

### GSM8K SFT (Qwen2.5-0.5B base)

| arm | mean test | sd | n | mean val |
|---|---|---|---|---|
| claude_agent | 35.41 | 1.09 | 5 | 48.68 |
| frozen_agent | 33.84 | 0.78 | 5 | 43.28 |
| static_adamw | 34.83 | 0.47 | 5 | 43.64 |
| static_lion | 35.44 | 0.51 | 5 | 48.08 |
| rule_based | 35.41 | 0.76 | 5 | 46.24 |
| random_controller | 34.03 | 1.40 | 5 | 43.76 |
| scripted_pilot_best | 35.06 | 1.05 | 5 | 43.40 |
- gain_vs_best_static: -0.03 [-1.33, +1.26] (2/0/3); per seed {'0': -0.379, '1': -1.44, '2': -0.303, '3': 0.758, '4': 1.213}
- gain_vs_best_static_by_val: -0.03 [-1.33, +1.26] (2/0/3); per seed {'0': -0.379, '1': -1.44, '2': -0.303, '3': 0.758, '4': 1.213}
- gain_vs_frozen: +1.56 [+0.00, +3.12] (4/0/1); per seed {'0': 1.289, '1': -0.455, '2': 1.82, '3': 2.729, '4': 2.426}
- frozen_vs_best_static: -1.59 [-2.19, -0.99] (0/0/5); per seed {'0': -1.668, '1': -0.986, '2': -2.123, '3': -1.971, '4': -1.213}
- gain_vs_scripted_pilot_best: +0.35 [-0.45, +1.15] (4/0/1); per seed {'0': 0.227, '1': 0.076, '2': 0.455, '3': -0.379, '4': 1.365}
- gain_vs_rule: -0.00 [-1.68, +1.68] (3/0/2); per seed {'0': -1.061, '1': -1.744, '2': 1.061, '3': 0.379, '4': 1.365}
- agent: {"n_runs": 5, "n_decisions": 40, "nondefault_fraction": 0.425, "action_type_counts": {"switch_optimizer": 5, "continue": 23, "set_averaging": 5, "average": 7}, "probe_type_counts": {"average_eval": 18, "averaging_eval": 2, "lookahead": 2}, "tool_usage_rate_per_decision": {"average_eval": 0.2, "averaging_eval": 0.05, "lookahead": 0.025}, "race_available_decisions": 25, "race_adoptions": 0, "empty_or_failed_responses": 0, "tokens_per_run": 312180.8, "claude_latency_s_per_run": 87.91, "claude_calls_per_run": 9.8, "run_wall_s_mean": 872.5}
- starting model (untouched base, same prompt/decoding): {'val_em': 0.442, 'test_em': 0.3411675511751327}

### 4x4-digit multiplication SFT (Qwen2.5-0.5B base)

| arm | mean test | sd | n | mean val |
|---|---|---|---|---|
| claude_agent | 88.84 | 0.82 | 5 | 92.12 |
| frozen_agent | 88.86 | 1.30 | 5 | 91.64 |
| static_adamw | 88.90 | 1.24 | 5 | 91.72 |
| static_lion | 86.04 | 0.75 | 5 | 88.88 |
| rule_based | 88.86 | 1.00 | 5 | 91.48 |
| random_controller | 49.78 | 43.42 | 5 | 50.80 |
| scripted_pilot_best | 89.10 | 0.85 | 5 | 92.12 |
- gain_vs_best_static: -0.06 [-1.91, +1.79] (3/1/1); per seed {'0': 0.0, '1': 0.3, '2': -2.6, '3': 1.2, '4': 0.8}
- gain_vs_best_static_by_val: -0.06 [-1.91, +1.79] (3/1/1); per seed {'0': 0.0, '1': 0.3, '2': -2.6, '3': 1.2, '4': 0.8}
- gain_vs_frozen: -0.02 [-1.80, +1.76] (3/1/1); per seed {'0': 0.0, '1': 0.9, '2': -2.5, '3': 0.6, '4': 0.9}
- frozen_vs_best_static: -0.04 [-0.57, +0.49] (1/1/3); per seed {'0': 0.0, '1': -0.6, '2': -0.1, '3': 0.6, '4': -0.1}
- gain_vs_scripted_pilot_best: -0.26 [-1.97, +1.45] (3/0/2); per seed {'0': -0.9, '1': 0.2, '2': -2.2, '3': 1.5, '4': 0.1}
- gain_vs_rule: -0.02 [-1.18, +1.14] (3/0/2); per seed {'0': 0.3, '1': -1.3, '2': -0.6, '3': 1.1, '4': 0.4}
- agent: {"n_runs": 5, "n_decisions": 40, "nondefault_fraction": 0.25, "action_type_counts": {"continue": 30, "set_averaging": 5, "average": 4, "adopt_race": 1}, "probe_type_counts": {"race": 1}, "tool_usage_rate_per_decision": {"race": 0.025}, "race_available_decisions": 25, "race_adoptions": 1, "empty_or_failed_responses": 0, "tokens_per_run": 260516.0, "claude_latency_s_per_run": 71.24, "claude_calls_per_run": 8.2, "run_wall_s_mean": 721.8}
- starting model (untouched base, same prompt/decoding): {'val_em': 0.002, 'test_em': 0.004}
