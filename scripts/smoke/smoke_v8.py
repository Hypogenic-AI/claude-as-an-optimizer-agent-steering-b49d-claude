"""v8 smoke checks (run inside Slurm only; tuning seed 1000, validation split only; test.pt is never loaded).

  python scripts/smoke/smoke_v8.py checks  -> (1) defaults bit-identical to frozen: frozen == set_regularization{defaults} at
                                              every decision == compound no-op {set_regularization defaults + base_lr 4e-3 +
                                              wd 0.05} at every decision; frozen val == v7 smoke frozen val.
                                              (2) the compound action applies the LR rescale, the wd and the regularisation
                                              together from the next step: state right after apply, the LR/wd actually used
                                              by the first step, and bit-identical weights vs. applying set_lr, set_wd and
                                              set_regularization one after another at the same point.
                                              (3) pilot v2 complete (11 configs x 3 seeds); seed-1000 rows reproduce v7 pilot /
                                              v6 frozen_cutout_diag where the configs coincide (recorded, not asserted).
                                              (4) the rendered prompt (all three Claude variants) contains the pilot-v2 table,
                                              the compound-action text and the end_frac sentence; 'continue' sentence kept.
  python scripts/smoke/smoke_v8.py claude  -> the Claude run completed; every prompt contains the pilot-v2 table; decisions parse.
"""
import json, os, sys, torch
sys.path.insert(0, "src")
import harness as H
import run_arms as R

OUT = "results/smoke_v8"
os.makedirs(OUT, exist_ok=True)
mode = sys.argv[1]
SEED = 1000
TITLE = "Regularisation pilot (tuning seeds 1000, 1001, 1002"
COMPOUND_TXT = "Compound actions: one decision can set several fields at once."
ENDFRAC_TXT = "An end_frac reserve is only useful if you will finalise with bn: recompute"

if mode == "checks":
    data = H.load_data()
    tuned = json.load(open(R.TUNED))
    v7 = json.load(open("results/smoke_v7/smoke_checks.json"))
    v7p = json.load(open(R.REG_PILOT_V7))
    start = dict(R.START_TRANSFERRED)
    same = lambda a, b: all(torch.equal(a.model.state_dict()[k], b.model.state_dict()[k]) for k in a.model.state_dict())
    out = {}
    # (1) defaults == frozen
    fr, _ = R.run_controlled(data, SEED, start, R.frozen_policy)
    nd = len(H.DECISION_FRACS)
    noop = R.make_scripted_policy({k: {"type": "set_regularization", "cutout": 0, "label_smoothing": 0.2} for k in range(nd)})
    nr, _ = R.run_controlled(data, SEED, start, noop)
    out["frozen_eq_setreg_defaults"] = same(fr, nr); del nr
    cnoop = R.make_scripted_policy({k: {"type": "set_regularization", "cutout": 0, "label_smoothing": 0.2,
                                        "base_lr": start["lr"], "wd": start["wd"]} for k in range(nd)})
    cr, _ = R.run_controlled(data, SEED, start, cnoop)
    out["frozen_eq_compound_noop"] = same(fr, cr); del cr
    out["frozen_val"] = H.evaluate(fr.model, data)["val_acc"]
    out["frozen_val_v7_smoke"] = v7["frozen_val"]
    out["frozen_matches_v7"] = out["frozen_val"] == out["frozen_val_v7_smoke"]

    # (2) compound action semantics at the 5% decision
    m0 = int(H.DECISION_FRACS[0] * H.BUDGET) // H.BS * H.BS
    comp = {"type": "set_regularization", "cutout": 16, "label_smoothing": 0.0, "base_lr": 0.008, "wd": 0.1}
    A = H.Trainer(data, SEED, "adamw", start["lr"], start["wd"]); A.train_until(m0)
    B = H.Trainer(data, SEED, "adamw", start["lr"], start["wd"]); B.train_until(m0)
    ref = H.Trainer(data, SEED, "adamw", 0.008, start["wd"])          # fresh 8e-3 plan: LR the rescaled plan must follow
    appA = A.apply(dict(comp))
    B.apply({"type": "set_lr", "base_lr": 0.008}); B.apply({"type": "set_wd", "wd": 0.1})
    B.apply({"type": "set_regularization", "cutout": 16, "label_smoothing": 0.0})
    c = A.compute
    st = dict(applied=appA, compute=c, lr_now=A.current_lr(), lr_fresh_8e3_plan=ref.lr_at(c), base_lr=A.base_lr,
              cutout=A.cutout, label_smoothing=A.label_smoothing,
              wd_groups=sorted({g["weight_decay"] for o, _ in A.opts for g in o.param_groups}))
    A.step()        # first step after the decision: check the LR / wd actually used
    st["first_step_lr_used"] = A.opts[0][0].param_groups[0]["lr"]
    st["first_step_lr_expected"] = ref.lr_at(c)
    st["lr_eq_fresh_plan_ahead"] = all(abs(A.lr_at(t) - ref.lr_at(t)) <= 1e-12 * max(1.0, ref.lr_at(t))
                                       for t in range(c, H.BUDGET, 25 * H.BS))
    B.step()
    for _ in range(39):
        A.step(); B.step()
    st["compound_eq_sequential_after_40_steps"] = same(A, B)
    out["compound"] = st
    out["compound_ok"] = (abs(st["lr_now"] - st["lr_fresh_8e3_plan"]) <= 1e-12 and st["cutout"] == 16 and
                          st["label_smoothing"] == 0.0 and st["wd_groups"] == [0.1] and
                          abs(st["first_step_lr_used"] - st["first_step_lr_expected"]) <= 1e-12 and
                          st["lr_eq_fresh_plan_ahead"] and st["compound_eq_sequential_after_40_steps"])
    del A, B, ref

    # (3) pilot v2 completeness + reproduction of v7 / v6 numbers on seed 1000 (recorded, not asserted)
    p = json.load(open(R.REG_PILOT_V2))
    out["pilot_n_configs"] = len(p["configs"]); out["pilot_seeds"] = p["seeds"]
    out["pilot"] = [{k: c_[k] for k in ("cutout", "label_smoothing", "wd", "from_frac", "val_acc_mean", "val_acc_sd", "val_loss_mean", "n")}
                    for c_ in p["configs"]]
    out["pilot_compute_max"] = max(r["compute_used"] for c_ in p["configs"] for r in c_["per_seed"].values())
    key = lambda c_: (c_["cutout"], c_["label_smoothing"], c_["from_frac"])
    v7rows = {key(r): r["val_acc"] for r in v7p["runs"]}
    repro = {}
    for c_ in p["configs"]:
        if c_["wd"] == R.PILOT_WD0 and key(c_) in v7rows:
            repro[f"c{c_['cutout']}_ls{c_['label_smoothing']:g}_from{c_['from_frac']:g}"] = dict(
                v8_seed1000=c_["per_seed"]["1000"]["val_acc"], v7_pilot=v7rows[key(c_)],
                equal=c_["per_seed"]["1000"]["val_acc"] == v7rows[key(c_)])
    out["pilot_seed1000_vs_v7_pilot"] = repro
    c83 = next(c_ for c_ in p["configs"] if key(c_) == (8, 0.2, 0.05) and c_["wd"] == R.PILOT_WD0)
    v6diag = json.load(open("results/smoke_v6/smoke_checks.json"))["val_frozen_cutout_diag"]
    out["pilot_c8_ls02_seed1000_eq_v6_frozen_cutout_diag"] = dict(v8=c83["per_seed"]["1000"]["val_acc"], v6=round(v6diag, 4),
                                                                   equal=c83["per_seed"]["1000"]["val_acc"] == round(v6diag, 4))
    out["scripted_pilot_best_cfg"] = R.pilot_best_cfg()
    out["scripted_pilot_best_actions"] = {str(k): v for k, v in R.pilot_actions(out["scripted_pilot_best_cfg"]).items()}

    # (4) prompt content
    reps = {name: R.report(fr, tuned, True, False, prov) for name, prov in
            [("transferred", R.PROV_TRANSFERRED), ("tuned", R.PROV_TUNED)]}
    reps["no_ckpt"] = R.report(fr, tuned, False, False, R.PROV_TRANSFERRED)
    out["pilot_v2_in_report"] = {k: TITLE in v and "n = 3 seeds per row" in v for k, v in reps.items()}
    out["tuned_label_honest"] = "transferred-start trajectory" in reps["tuned"]
    out["continue_sentence_kept"] = "'continue' is the right call" in R.SYSTEM
    out["compound_text_in_system"] = COMPOUND_TXT in R.SYSTEM and '"base_lr":0.008,"wd":0.1}' in R.SYSTEM
    out["end_frac_sentence_in_system"] = ENDFRAC_TXT in R.SYSTEM
    out["example_pilot_block"] = reps["transferred"].split("## Per-epoch curve")[0][-2200:]
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open(f"{OUT}/smoke_checks.json", "w"), indent=1, default=str)
    assert out["frozen_eq_setreg_defaults"] and out["frozen_eq_compound_noop"] and out["frozen_matches_v7"]
    assert out["compound_ok"]
    assert out["pilot_n_configs"] == len(R.PILOT_GRID_V2) == 11 and out["pilot_seeds"] == [1000, 1001, 1002]
    assert all(c_["n"] == 3 for c_ in out["pilot"]) and out["pilot_compute_max"] <= H.BUDGET
    assert all(out["pilot_v2_in_report"].values()) and out["tuned_label_honest"] and out["continue_sentence_kept"]
    assert out["compound_text_in_system"] and out["end_frac_sentence_in_system"]
    print("SMOKE CHECKS OK")

elif mode == "claude":
    lp = f"{OUT}/agent_logs/claude_agent_seed1000.jsonl"
    rows = [json.loads(l) for l in open(lp)]
    run = json.load(open(f"{OUT}/runs/claude_agent_seed1000.json"))
    parsed = [R.parse_json(r["response"].split("=====ROUND=====")[-1]) is not None for r in rows]
    res = dict(n_rows=len(rows), actions=[r["action"] for r in rows], nondefault=[not r["is_default"] for r in rows],
               pilot_v2_in_prompt=all(TITLE in r["prompt"] for r in rows),
               compound_text_in_prompt=all(COMPOUND_TXT in r["prompt"] for r in rows), parsed=parsed,
               probes=[r.get("probes", []) for r in rows], tokens=[r["tokens"] for r in rows],
               latency_s=[r["latency_s"] for r in rows], compute_used=run["compute_used"], val_acc=run["val_acc"],
               events=run["events"], reasons=[R.reason_snippet(r["response"], 600) for r in rows[:3]])
    print(json.dumps(res, indent=1))
    json.dump(res, open(f"{OUT}/claude_checks.json", "w"), indent=1)
    assert len(rows) == len(H.DECISION_FRACS) + 1 and res["pilot_v2_in_prompt"] and res["compound_text_in_prompt"] and parsed[0]
    assert run["compute_used"] <= H.BUDGET
    print("SMOKE CLAUDE OK")
