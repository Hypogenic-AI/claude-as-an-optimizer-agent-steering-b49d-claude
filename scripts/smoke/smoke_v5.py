"""v5 smoke checks (run inside Slurm only; tuning seed 1000, validation split only; test.pt is never loaded).

  python scripts/smoke/smoke_v5.py checks   -> frozen_agent (transferred start AdamW 4e-3) == static_adamw@4e-3 bit-identical;
                                               every compute_used <= budget; set_lr base_lr rescales the remaining schedule;
                                               4-view TTA deterministic, N=1 safe, CPU == CUDA; CPU timing vs v3/v4 TTA
  python scripts/smoke/smoke_v5.py memory   -> Claude run completed, 8 decisions logged, memory block from the 2nd prompt on
"""
import importlib.util, json, os, sys, time, torch
import torch.nn.functional as F
sys.path.insert(0, "src")
import harness as H
import run_arms as R

OUT = "results/smoke_v5"
os.makedirs(OUT, exist_ok=True)
mode = sys.argv[1]

if mode == "checks":
    data = H.load_data()
    tuned = json.load(open(R.TUNED))
    start = dict(R.START_TRANSFERRED)
    SEED = 1000
    same = lambda a, b: all(torch.equal(a.model.state_dict()[k], b.model.state_dict()[k]) for k in a.model.state_dict())
    out = dict(budget=H.BUDGET, decision_fracs=H.DECISION_FRACS, start=start, tuned_table=R.TUNED)
    t0 = time.time()
    st = R.run_static(data, SEED, start["family"], start["lr"])
    out["secs_static_run"] = round(time.time() - t0, 1)
    fr, _ = R.run_controlled(data, SEED, start, R.frozen_policy)
    out["frozen_eq_static_adamw_4e-3"] = same(st, fr)
    out["compute"] = dict(static=st.compute, frozen=fr.compute)
    out["val"] = dict(static=H.evaluate(st.model, data), frozen=H.evaluate(fr.model, data))
    out["v4_tuning_val_adamw_4e-3_6view"] = 0.9316
    rb, _ = R.run_controlled(data, SEED, start, R.make_rule_policy())
    out["compute"]["rule_based"] = rb.compute
    d, _ = R.run_controlled(data, SEED, start, R.make_fixed_avg_policy("ema", 0.75, 0.99, bn="recompute"))
    out["compute"]["diag_ema_bnrecompute"] = d.compute
    for s in range(2):
        rc, _ = R.run_controlled(data, s, start, R.make_random_policy(s, tuned))
        out["compute"][f"random_seed{s}"] = rc.compute
    out["all_compute_le_budget"] = all(v <= H.BUDGET for v in out["compute"].values())

    # set_lr semantics: base_lr must make the remaining schedule equal the planned schedule with that peak lr
    a = H.Trainer(data, SEED, "adamw", 4e-3, 0.05); b = H.Trainer(data, SEED, "adamw", 8e-3, 0.05)
    marks = [int(f * H.BUDGET) // H.BS * H.BS for f in H.DECISION_FRACS]
    a.compute = b.compute = marks[0]
    a.apply({"type": "set_lr", "base_lr": 8e-3})
    grid = range(marks[0], H.BUDGET + 1, 50 * H.BS)
    err = max(abs(a.lr_at(c) - b.lr_at(c)) / max(1e-12, b.lr_at(c) or 1e-12) for c in grid)
    a2 = H.Trainer(data, SEED, "adamw", 4e-3, 0.05); a2.compute = marks[0]; a2.apply({"type": "set_lr", "lr_scale": 2.0})
    err2 = max(abs(a2.lr_at(c) - b.lr_at(c)) / max(1e-12, b.lr_at(c) or 1e-12) for c in grid)
    w = H.Trainer(data, SEED, "adamw", 4e-3, 0.05); w.compute = 20 * H.BS; w.apply({"type": "set_lr", "base_lr": 8e-3})  # inside warmup
    errw = max(abs(w.lr_at(c) - b.lr_at(c)) / max(1e-12, b.lr_at(c) or 1e-12) for c in range(20 * H.BS, H.BUDGET, 10 * H.BS))
    a3 = H.Trainer(data, SEED, "adamw", 4e-3, 0.05); a3.compute = marks[0]; a3.apply({"type": "set_lr", "lr": 8e-3})
    lrs3 = [a3.lr_at(c) for c in grid]
    out["set_lr"] = dict(base_lr_max_rel_err=err, lr_scale_max_rel_err=err2, base_lr_in_warmup_max_rel_err=errw,
                         lr_form_lr_now=lrs3[0], lr_form_not_constant=lrs3[0] > lrs3[len(lrs3) // 2] > 0,
                         base_lr_after=a.base_lr, lr_at_5pct_base8e3=a.current_lr())
    del a, b, a2, a3, w, rb, d

    # TTA through the scorer-style import path
    spec = importlib.util.spec_from_file_location("cm", "src/cifar_model.py")
    cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
    m = cm.build_model(); m.load_state_dict({k: v.float().cpu() if v.is_floating_point() else v.cpu()
                                             for k, v in fr.model.state_dict().items()})
    m.eval()
    x = data["val_u8"]
    y = data["val_y"].cpu()

    def flip_only(model, imgs):     # v3 predictor
        v = cm.preprocess(imgs, torch.float32)
        return (0.5 * (model(v) + model(v.flip(-1)))).float()

    def six_view(model, imgs):      # v4 predictor
        v = cm.preprocess(imgs, torch.float32)
        mir = lambda u: 0.5 * (model(u) + model(u.flip(-1)))
        return (0.5 * mir(v) + 0.25 * mir(cm._translate(v, -1, -1)) + 0.25 * mir(cm._translate(v, 1, 1))).float()

    with torch.no_grad():
        m.cuda()
        g1 = torch.cat([cm.predict_logits(m, bt) for bt in x.split(1000)]).cpu()
        g2 = torch.cat([cm.predict_logits(m, bt) for bt in x.split(1000)]).cpu()
        one = cm.predict_logits(m, x[:1]).cpu()
        m.cpu()
        torch.set_num_threads(5)
        xc = x.cpu()
        c = torch.cat([cm.predict_logits(m, bt) for bt in xc.split(1000)])
        x10k = torch.cat([xc, xc])          # 10k images for the CPU timing check
        timing = {}
        for name, fn in [("fliponly_v3", flip_only), ("sixview_v4", six_view), ("fourview_v5", cm.predict_logits)]:
            fn(m, x10k[:1000])  # warm-up
            t = time.time()
            for bt in x10k.split(1000):
                fn(m, bt)
            timing[name] = round(time.time() - t, 2)
        f = torch.cat([flip_only(m, bt) for bt in xc.split(1000)])
        s6 = torch.cat([six_view(m, bt) for bt in xc.split(1000)])
    out["tta"] = dict(shape=list(g1.shape), dtype=str(g1.dtype), cuda_deterministic=bool(torch.equal(g1, g2)),
                      n1_ok=list(one.shape) == [1, 10],
                      cpu_cuda_argmax_agree=float((g1.argmax(1) == c.argmax(1)).float().mean()),
                      cpu_cuda_max_abs_logit_diff=float((g1 - c).abs().max()),
                      val_acc_4view_cuda=float((g1.argmax(1) == y).float().mean()),
                      val_acc_4view_cpu=float((c.argmax(1) == y).float().mean()),
                      val_acc_6view_cpu=float((s6.argmax(1) == y).float().mean()),
                      val_acc_fliponly_cpu=float((f.argmax(1) == y).float().mean()),
                      cpu_secs_10k_threads5=timing,
                      ratio_4view_over_fliponly=round(timing["fourview_v5"] / timing["fliponly_v3"], 2),
                      ratio_6view_over_fliponly=round(timing["sixview_v4"] / timing["fliponly_v3"], 2))
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open(f"{OUT}/smoke_checks.json", "w"), indent=1, default=str)
    assert out["frozen_eq_static_adamw_4e-3"], "frozen != static"
    assert out["all_compute_le_budget"], "compute over budget"
    assert err < 1e-9 and err2 < 1e-9 and errw < 1e-9 and out["set_lr"]["lr_form_not_constant"], "set_lr semantics"
    assert out["tta"]["cuda_deterministic"] and out["tta"]["n1_ok"]
    assert out["tta"]["cpu_cuda_argmax_agree"] >= 0.999, "CPU/CUDA predictions differ"
    assert out["tta"]["ratio_4view_over_fliponly"] <= 2.3, "4-view TTA too slow -> fall back to 3 views"
    print("SMOKE CHECKS OK")

elif mode == "memory":
    res = {}
    for arm in ("claude_agent", "claude_agent_no_ckpt"):
        lp = f"{OUT}/agent_logs/{arm}_seed1000.jsonl"
        if not os.path.exists(lp):
            continue
        rows = [json.loads(l) for l in open(lp)]
        tag = "## Your previous decisions in this run"
        res[arm] = dict(n_rows=len(rows), memory_in_prompt=[tag in r["prompt"] for r in rows],
                        provenance_in_prompt=all("reused at this 30-epoch budget" in r["prompt"] for r in rows),
                        nondefault=[not r["is_default"] for r in rows], actions=[r["action"] for r in rows],
                        steps=[r["step"] for r in rows],
                        tokens=[r["tokens"] for r in rows], latency_s=[r["latency_s"] for r in rows],
                        example_memory_block=rows[-1]["prompt"].split(tag)[1][:2500] if len(rows) > 1 else None)
        run = json.load(open(f"{OUT}/runs/{arm}_seed1000.json"))
        res[arm]["compute_used"] = run["compute_used"]; res[arm]["val_acc"] = run["val_acc"]; res[arm]["events"] = run["events"]
        assert not res[arm]["memory_in_prompt"][0], "memory block must be absent at the first decision"
        assert all(res[arm]["memory_in_prompt"][1:]), "memory block missing in a later prompt"
        assert res[arm]["provenance_in_prompt"], "provenance line missing"
        assert run["compute_used"] <= H.BUDGET
    assert "claude_agent" in res
    print(json.dumps(res, indent=1))
    json.dump(res, open(f"{OUT}/memory_checks.json", "w"), indent=1)
    print("SMOKE MEMORY OK")
