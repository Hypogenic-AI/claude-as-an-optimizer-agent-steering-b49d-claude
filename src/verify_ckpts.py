"""Reload every manifest checkpoint via src/cifar_model.py (scorer-style) and check val accuracy matches the run record (validation split only)."""
import importlib.util, json, sys, os, torch
sys.path.insert(0, "src"); import harness as H
spec = importlib.util.spec_from_file_location("cm", "src/cifar_model.py"); cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
data = H.load_data(); man = json.load(open("results/cifar10_runs.json")); bad = 0
for dev in ["cuda", "cpu"]:
    for r in (man["runs"] if dev == "cuda" else man["runs"][:3]):
        m = cm.build_model(); m.load_state_dict(torch.load(r["checkpoint"], weights_only=True)); m.to(dev).eval()
        with torch.no_grad():
            lg = torch.cat([cm.predict_logits(m, x.to(dev)) for x in data["val_u8"].split(1000)])
        acc = (lg.argmax(1).cpu() == data["val_y"].cpu()).float().mean().item()
        rec = json.load(open(f"results/runs/{r['arm']}_seed{r['seed']}.json"))["val_acc"]
        ok = abs(acc - rec) < 2e-3 and r["compute_used"] <= man["compute_budget_per_run"]
        bad += not ok
        if not ok or dev == "cpu": print(dev, r["arm"], r["seed"], acc, rec, ok)
print("runs", len(man["runs"]), "bad", bad)
