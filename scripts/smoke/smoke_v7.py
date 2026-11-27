"""v7 smoke checks (run inside Slurm only; tuning seed 1000, validation split only; test.pt is never loaded).

  python scripts/smoke/smoke_v7.py checks  -> (1) frozen run == v6 smoke frozen val (code path unchanged) and frozen ==
                                              set_regularization{defaults} at every decision (bit-identical weights);
                                              (2) pilot table present/complete; pilot cfg 'cutout 0 @5%' and 'cutout 8 @5%'
                                              reproduce v6 smoke scripted_table_lr / frozen_cutout_diag on seed 1000;
                                              (3) the rendered prompt (all three Claude provenances) contains the pilot table.
  python scripts/smoke/smoke_v7.py claude  -> the Claude run completed; every prompt contains the pilot table; decisions parsed.
"""
import json, os, sys, torch
sys.path.insert(0, "src")
import harness as H
import run_arms as R

OUT = "results/smoke_v7"
os.makedirs(OUT, exist_ok=True)
mode = sys.argv[1]
SEED = 1000
TITLE = "Regularisation pilot (tuning seed 1000"

if mode == "checks":
    data = H.load_data()
    tuned = json.load(open(R.TUNED))
    v6 = json.load(open("results/smoke_v6/smoke_checks.json"))
    start = dict(R.START_TRANSFERRED)
    same = lambda a, b: all(torch.equal(a.model.state_dict()[k], b.model.state_dict()[k]) for k in a.model.state_dict())
    out = {}
    fr, _ = R.run_controlled(data, SEED, start, R.frozen_policy)
    noop = R.make_scripted_policy({k: {"type": "set_regularization", "cutout": 0, "label_smoothing": 0.2}
                                   for k in range(len(H.DECISION_FRACS))})
    nr, _ = R.run_controlled(data, SEED, start, noop)
    out["frozen_eq_setreg_defaults"] = same(fr, nr)
    out["frozen_val"] = H.evaluate(fr.model, data)["val_acc"]
    out["frozen_val_v6_smoke"] = v6["val"]["frozen"]["val_acc"]
    out["frozen_matches_v6"] = out["frozen_val"] == out["frozen_val_v6_smoke"]
    del nr
    p = json.load(open(R.REG_PILOT))
    out["pilot_n"] = len(p["runs"]); out["pilot_seed"] = p["seed"]
    out["pilot"] = [{k: r[k] for k in ("cutout", "label_smoothing", "from_frac", "val_acc", "val_loss", "final_acc_gap", "compute_used")}
                    for r in p["runs"]]
    out["pilot_cfg0_eq_v6_scripted_table_lr"] = abs(p["runs"][0]["val_acc"] - round(v6["val_scripted_table_lr"], 4)) < 1e-9
    out["pilot_cfg2_eq_v6_frozen_cutout_diag"] = abs(p["runs"][2]["val_acc"] - round(v6["val_frozen_cutout_diag"], 4)) < 1e-9
    reps = {name: R.report(fr, tuned, True, False, prov) for name, prov in
            [("transferred", R.PROV_TRANSFERRED), ("tuned", R.PROV_TUNED)]}
    reps["no_ckpt"] = R.report(fr, tuned, False, False, R.PROV_TRANSFERRED)
    out["pilot_in_report"] = {k: TITLE in v for k, v in reps.items()}
    out["tuned_label_honest"] = "transferred-start trajectory" in reps["tuned"]
    out["continue_sentence_kept"] = "'continue' is the right call" in R.SYSTEM
    out["example_pilot_block"] = reps["transferred"].split("## Per-epoch curve")[0][-1400:]
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open(f"{OUT}/smoke_checks.json", "w"), indent=1, default=str)
    assert out["frozen_eq_setreg_defaults"] and out["frozen_matches_v6"]
    assert out["pilot_n"] == len(R.PILOT_GRID) == 9 and out["pilot_seed"] == 1000
    assert all(r["compute_used"] <= H.BUDGET for r in out["pilot"])
    assert out["pilot_cfg0_eq_v6_scripted_table_lr"] and out["pilot_cfg2_eq_v6_frozen_cutout_diag"]
    assert all(out["pilot_in_report"].values()) and out["tuned_label_honest"] and out["continue_sentence_kept"]
    print("SMOKE CHECKS OK")

elif mode == "claude":
    lp = f"{OUT}/agent_logs/claude_agent_seed1000.jsonl"
    rows = [json.loads(l) for l in open(lp)]
    run = json.load(open(f"{OUT}/runs/claude_agent_seed1000.json"))
    parsed = [R.parse_json(r["response"].split("=====ROUND=====")[-1]) is not None for r in rows]
    res = dict(n_rows=len(rows), actions=[r["action"] for r in rows], nondefault=[not r["is_default"] for r in rows],
               pilot_in_prompt=all(TITLE in r["prompt"] for r in rows), parsed=parsed,
               probes=[r.get("probes", []) for r in rows], tokens=[r["tokens"] for r in rows],
               latency_s=[r["latency_s"] for r in rows], compute_used=run["compute_used"], val_acc=run["val_acc"],
               events=run["events"], reasons=[R.reason_snippet(r["response"], 600) for r in rows[:3]])
    print(json.dumps(res, indent=1))
    json.dump(res, open(f"{OUT}/claude_checks.json", "w"), indent=1)
    assert len(rows) == len(H.DECISION_FRACS) + 1 and res["pilot_in_prompt"] and parsed[0]
    assert run["compute_used"] <= H.BUDGET
    print("SMOKE CLAUDE OK")
