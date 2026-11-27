"""v6 smoke checks (run inside Slurm only; tuning seed 1000, validation split only; test.pt is never loaded).

  python scripts/smoke/smoke_v6.py checks  -> (1) frozen == run with set_regularization{cutout 0, ls 0.2} at every decision
                                              (bit-identical weights); (2) cutout leaves the data-order/flip/translate stream
                                              byte-identical (generator state + batches) and actually masks pixels;
                                              (3) combined set_regularization + base_lr applies both; (4) diagnostics and
                                              random controller stay within budget; (5) gap readout present in history.
  python scripts/smoke/smoke_v6.py claude  -> the Claude run completed; prompt contains the gap readout + action doc.
"""
import json, os, sys, time, torch
sys.path.insert(0, "src")
import harness as H
import run_arms as R

OUT = "results/smoke_v6"
os.makedirs(OUT, exist_ok=True)
mode = sys.argv[1]
SEED = 1000

if mode == "checks":
    data = H.load_data()
    tuned = json.load(open(R.TUNED))
    start = dict(R.START_TRANSFERRED)
    same = lambda a, b: all(torch.equal(a.model.state_dict()[k], b.model.state_dict()[k]) for k in a.model.state_dict())
    out = dict(budget=H.BUDGET, start=start)
    t0 = time.time()
    fr, _ = R.run_controlled(data, SEED, start, R.frozen_policy)
    out["secs_frozen_run"] = round(time.time() - t0, 1)
    noop = R.make_scripted_policy({k: {"type": "set_regularization", "cutout": 0, "label_smoothing": 0.2}
                                   for k in range(len(H.DECISION_FRACS))})
    nr, _ = R.run_controlled(data, SEED, start, noop)
    out["frozen_eq_setreg_defaults"] = same(fr, nr)
    out["val"] = dict(frozen=H.evaluate(fr.model, data), setreg_defaults=H.evaluate(nr.model, data))
    out["gap_readout_in_history"] = all("train_eval_acc" in h for h in fr.history)
    out["frozen_final_gap"] = {k: fr.history[-1][k] for k in ("train_eval_acc", "train_eval_loss", "val_acc", "val_loss")}
    out["frozen_gap_curve"] = [(h["epoch"], round(h["train_eval_acc"] - h["val_acc"], 4)) for h in fr.history]
    del nr

    # (2) cutout does not perturb the main stream
    a = H.Trainer(data, SEED, "adamw", 4e-3, 0.05); b = H.Trainer(data, SEED, "adamw", 4e-3, 0.05)
    b.apply({"type": "set_regularization", "cutout": 8})
    xa, xb = [], []
    for i in range(120):
        xa.append(a.stream.next()); xb.append(b.stream.next())
    out["stream_batches_identical"] = all(torch.equal(p[0], q[0]) and torch.equal(p[1], q[1]) for p, q in zip(xa, xb))
    a.train_until(200 * H.BS); b.train_until(200 * H.BS)
    out["stream_gen_state_identical_after_200_steps"] = bool(torch.equal(a.stream.gen.get_state(), b.stream.gen.get_state()))
    out["stream_perm_identical"] = bool(torch.equal(a.stream.perm, b.stream.perm)) and a.stream.pos == b.stream.pos
    out["weights_differ_with_cutout"] = not same(a, b)
    xc = H.cutout(xa[0][0], 8, H.cutout_gen(SEED))
    frac = float((xc == 0).all(1).float().mean() - (xa[0][0] == 0).all(1).float().mean())
    out["cutout8_masked_pixel_frac"] = round(frac, 4)    # expected ~ <= 64/1024 = 0.0625 (border clipping lowers it)
    out["cutout_deterministic"] = bool(torch.equal(xc, H.cutout(xa[0][0], 8, H.cutout_gen(SEED))))
    out["snap"] = dict(c7=H.snap_cutout(7), c100=H.snap_cutout(100), ls05=H.clip_ls(0.5), lsneg=H.clip_ls(-1))
    del a, b, xa, xb

    # (3) combined action used by frozen_cutout_diag
    c = H.Trainer(data, SEED, "adamw", 4e-3, 0.05); c.compute = int(0.05 * H.BUDGET) // H.BS * H.BS
    app = c.apply(R.FROZEN_CUTOUT_DIAG[0])
    out["combined_action"] = dict(applied=app, cutout=c.cutout, base_lr=c.base_lr)
    pr = c.probe_lookahead(5, cutout=12, label_smoothing=0.1)
    out["probe_reg"] = {k: pr[k] for k in ("cutout", "label_smoothing", "compute_charged")}
    del c

    # (4) budgets
    comp = dict(frozen=fr.compute)
    for name, pol in [("scripted_table_lr", R.make_scripted_policy(R.SCRIPTED_TABLE_LR)),
                      ("frozen_cutout_diag", R.make_scripted_policy(R.FROZEN_CUTOUT_DIAG))]:
        t0 = time.time()
        d, _ = R.run_controlled(data, SEED, start, pol)
        comp[name] = d.compute
        out[f"val_{name}"] = H.evaluate(d.model, data)["val_acc"]
        out[f"events_{name}"] = d.events
        out[f"secs_{name}"] = round(time.time() - t0, 1)
        out[f"final_gap_{name}"] = round(d.history[-1]["train_eval_acc"] - d.history[-1]["val_acc"], 4)
        del d
    for s in range(2):
        rc, _ = R.run_controlled(data, s, start, R.make_random_policy(s, tuned))
        comp[f"random_seed{s}"] = rc.compute
        out[f"random_seed{s}_events"] = rc.events
        del rc
    out["compute"] = comp
    out["all_compute_le_budget"] = all(v <= H.BUDGET for v in comp.values())
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open(f"{OUT}/smoke_checks.json", "w"), indent=1, default=str)
    assert out["frozen_eq_setreg_defaults"], "set_regularization with defaults is not bit-identical to frozen"
    assert out["stream_batches_identical"] and out["stream_gen_state_identical_after_200_steps"] and out["stream_perm_identical"]
    assert out["weights_differ_with_cutout"] and 0.02 < frac < 0.07 and out["cutout_deterministic"]
    assert out["combined_action"]["cutout"] == 8 and abs(out["combined_action"]["base_lr"] - 8e-3) < 1e-12
    assert out["probe_reg"]["cutout"] == 12 and out["probe_reg"]["label_smoothing"] == 0.1
    assert out["gap_readout_in_history"] and out["all_compute_le_budget"]
    print("SMOKE CHECKS OK")

elif mode == "claude":
    lp = f"{OUT}/agent_logs/claude_agent_seed1000.jsonl"
    rows = [json.loads(l) for l in open(lp)]
    run = json.load(open(f"{OUT}/runs/claude_agent_seed1000.json"))
    res = dict(n_rows=len(rows), actions=[r["action"] for r in rows], nondefault=[not r["is_default"] for r in rows],
               gap_in_prompt=all("## Generalisation gap" in r["prompt"] for r in rows),
               setreg_doc_in_prompt=all('"type":"set_regularization"' in r["prompt"] for r in rows),
               probes=[r.get("probes", []) for r in rows], tokens=[r["tokens"] for r in rows],
               latency_s=[r["latency_s"] for r in rows], compute_used=run["compute_used"], val_acc=run["val_acc"],
               events=run["events"], example_gap_block=rows[3]["prompt"].split("## Generalisation gap")[1][:1800])
    print(json.dumps(res, indent=1))
    json.dump(res, open(f"{OUT}/claude_checks.json", "w"), indent=1)
    assert len(rows) == len(H.DECISION_FRACS) + 1 and res["gap_in_prompt"] and res["setreg_doc_in_prompt"]
    assert run["compute_used"] <= H.BUDGET
    print("SMOKE CLAUDE OK")
