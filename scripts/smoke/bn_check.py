"""Does the 5k BN recompute itself hurt? Non-evaluation seeds 1000-1002, validation split only."""
import copy, json, sys, torch
sys.path.insert(0, "src")
import harness as H, run_arms as R
data = H.load_data(); tuned = json.load(open("results/tuning/tuned.json"))
start = dict(family="adamw", lr=tuned["adamw"]["lr"], wd=H.DEFAULT_WD["adamw"])
res = []
for seed in [1000, 1001, 1002]:
    def pol(tr, k, final, ac):
        if final: return {"final": "current"}, None
        return ({"type": "set_averaging", "mode": "ema", "decay": 0.99} if k == 3 else {"type": "continue"}), None
    tr, _ = R.run_controlled(data, seed, start, pol)       # no end_frac: main line == frozen
    r = dict(seed=seed, current_running_bn=H.evaluate(tr.model, data)["val_acc"])
    m = copy.deepcopy(tr.model); tr.budget += 10**6; tr.recompute_bn(m); r["current_recomputed_bn"] = H.evaluate(m, data)["val_acc"]
    a = tr._avg_model(); r["ema_averaged_bn"] = H.evaluate(a, data)["val_acc"]
    tr.recompute_bn(a); r["ema_recomputed_bn"] = H.evaluate(a, data)["val_acc"]
    res.append(r); print(r, flush=True)
json.dump(res, open("results/smoke_v3/bn_check.json", "w"), indent=1)
