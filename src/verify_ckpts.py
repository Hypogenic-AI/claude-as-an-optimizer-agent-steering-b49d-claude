"""Reload EVERY manifest checkpoint via src/cifar_model.py (scorer-style) on CUDA and on CPU and check val accuracy matches
the run record (validation split only), compute <= budget, and that required arms come first in the manifest."""
import importlib.util, json, sys, os, time, torch
sys.path.insert(0, "src"); import harness as H
spec = importlib.util.spec_from_file_location("cm", "src/cifar_model.py"); cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
data = H.load_data(); man = json.load(open("results/cifar10_runs.json")); bad = 0; n_ok = {"cuda": 0, "cpu": 0}
REQ = ["claude_agent", "frozen_agent", "static_adamw", "static_sgd_momentum", "static_lion", "static_muon"]
arms = [r["arm"] for r in man["runs"]]
n_req = sum(a in REQ for a in arms)
order_ok = all(a in REQ for a in arms[:n_req]) and [a for a in arms[:n_req]] == sorted(arms[:n_req], key=REQ.index)
print("budget", man["compute_budget_per_run"], "required-arms-first", order_ok, "n_required_runs", n_req)
DEVS = os.environ.get("VERIFY_DEVS", "cuda,cpu").split(",")
NSH, SH = int(os.environ.get("VERIFY_NSHARDS", "1")), int(os.environ.get("VERIFY_SHARD", "0"))   # optional CPU sharding
runs_ = [r for i, r in enumerate(man["runs"]) if i % NSH == SH]
for dev in DEVS:
    t0 = time.time()
    for r in runs_:
        m = cm.build_model(); m.load_state_dict(torch.load(r["checkpoint"], weights_only=True)); m.to(dev).eval()
        with torch.no_grad():
            lg = torch.cat([cm.predict_logits(m, x.to(dev)) for x in data["val_u8"].split(1000)])
        acc = (lg.argmax(1).cpu() == data["val_y"].cpu()).float().mean().item()
        rec = json.load(open(f"results/runs/{r['arm']}_seed{r['seed']}.json"))["val_acc"]
        ok = abs(acc - rec) < 2e-3 and r["compute_used"] <= man["compute_budget_per_run"]
        bad += not ok; n_ok[dev] += ok
        if not ok: print("MISMATCH", dev, r["arm"], r["seed"], acc, rec)
    print(dev, f"{n_ok[dev]}/{len(runs_)} ok (shard {SH}/{NSH}), {time.time() - t0:.0f}s")
print("runs", len(runs_), "bad", bad, "order_ok", order_ok)
assert bad == 0 and order_ok and man["compute_budget_per_run"] == H.BUDGET
