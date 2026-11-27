"""v3 smoke checks (run inside Slurm): averaging must not perturb the main line; action/probe/final parse and apply;
compute <= budget. Uses the tuning seed 1000 (validation split only)."""
import json, os, sys, torch
sys.path.insert(0, "src")
import harness as H
import run_arms as R

data = H.load_data()
tuned = json.load(open("results/tuning/tuned.json"))
start = dict(family="adamw", lr=tuned["adamw"]["lr"], wd=H.DEFAULT_WD["adamw"])
SEED = 1000
same = lambda a, b: all(torch.equal(a.model.state_dict()[k], b.model.state_dict()[k]) for k in a.model.state_dict())
out = {}

st = R.run_static(data, SEED, "adamw", start["lr"])
fr, _ = R.run_controlled(data, SEED, start, R.frozen_policy)
out["frozen_eq_static_adamw"] = same(st, fr)

# averaging ON at 45% WITHOUT end_frac, final=current -> main line + final must be bit-identical to frozen
def pol_on_noend(tr, k, final, ac):
    if final:
        return {"final": "current"}, None
    return ({"type": "set_averaging", "mode": "ema", "decay": 0.99} if k == 2 else {"type": "continue"}), None
a1, _ = R.run_controlled(data, SEED, start, pol_on_noend)
out["avg_on_final_current_eq_frozen"] = same(a1, fr)
out["avg_on_compute"] = a1.compute
out["approx_hist_len"] = len(a1.avg["hist"])

# averaging ON at 60% without end_frac, final = averaging with bn=averaged (free): main line == frozen, compute == frozen,
# final model == the model whose val is shown in the report
pre = {}
def pol_bnavg(tr, k, final, ac):
    if final:
        pre["shown"] = tr.avg_eval_approx()
        pre["mainline_eq_frozen"] = all(torch.equal(tr.model.state_dict()[k_], fr.model.state_dict()[k_]) for k_ in fr.model.state_dict())
        return {"final": "averaging", "bn": "averaged"}, None
    return ({"type": "set_averaging", "mode": "ema", "decay": 0.99} if k == 3 else {"type": "continue"}), None
a3, _ = R.run_controlled(data, SEED, start, pol_bnavg)
ev3 = H.evaluate(a3.model, data)
out["bnavg_mainline_eq_frozen"] = pre["mainline_eq_frozen"]
out["bnavg_compute"] = a3.compute
out["bnavg_final_val_equals_shown"] = abs(ev3["val_acc"] - pre["shown"]["val_acc"]) < 1e-4
out["bnavg_shown_vs_frozen"] = (pre["shown"], H.evaluate(fr.model, data))

# full path: set_averaging + end_frac at 75%, probe at 90%, final averaging (cached after final probe)
def pol_full(tr, k, final, ac):
    if final:
        out["final_probe"] = tr.probe_averaging()
        return {"final": "averaging", "bn": "recompute"}, None
    if k == 4:
        return {"type": "set_averaging", "mode": "swa", "every": 5, "end_frac": (H.BUDGET - H.BN_RECOMPUTE) / H.BUDGET}, None
    if k == 5:
        out["mid_probe"] = tr.probe_averaging()
        out["mid_approx"] = tr.avg_eval_approx()
    return {"type": "continue"}, None
a2, _ = R.run_controlled(data, SEED, start, pol_full)
out["full_compute"] = a2.compute
out["full_events"] = a2.events
out["full_final_val"] = H.evaluate(a2.model, data)
out["final_probe_reused"] = abs(out["full_final_val"]["val_acc"] - out["final_probe"]["averaging_bn_recomputed_val_acc"]) < 1e-4
out["report_excerpt"] = R.report(a2, tuned, True, True).split("## In-run running average")[1][:1500]
# random controller exercises set_averaging parse path
for s in range(3):
    rc, _ = R.run_controlled(data, s, start, R.make_random_policy(s, tuned))
    out[f"random_seed{s}"] = dict(compute=rc.compute, events=[e["type"] for e in rc.events])
    assert rc.compute <= H.BUDGET
assert a1.compute <= H.BUDGET and a2.compute <= H.BUDGET
print(json.dumps(out, indent=1, default=str))
os.makedirs("results/smoke_v3", exist_ok=True)
json.dump(out, open("results/smoke_v3/smoke_checks.json", "w"), indent=1, default=str)
assert out["bnavg_mainline_eq_frozen"] and out["bnavg_final_val_equals_shown"] and out["bnavg_compute"] == fr.compute
assert out["frozen_eq_static_adamw"] and out["avg_on_final_current_eq_frozen"] and out["final_probe_reused"]
print("SMOKE OK")
