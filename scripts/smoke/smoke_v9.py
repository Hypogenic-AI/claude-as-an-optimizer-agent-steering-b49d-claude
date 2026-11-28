"""v9 smoke checks (run inside Slurm only; tuning seed 1000 unless stated, validation split only; test.pt is never loaded).

  python scripts/smoke/smoke_v9.py checks  -> (1) no race => bit-identical to v8: frozen (seed 1000) val == v8 smoke frozen val;
                                              frozen seed 0 val == v8 frozen_agent_seed0; scripted_pilot_best seed 1000 ==
                                              the pilot-v2 argmax row (seed 1000).
                                              (2) both race branches see byte-identical batches (first batch + generator
                                              states; identical candidates -> identical weights / traces).
                                              (3) adopt_race i == applying candidate i on the main line + H epochs (weights,
                                              optimizer state, averaging shadow, regularisation, val), LR continuity, and
                                              the compressed schedule ends exactly at the budget.
                                              (4) cap / availability / max-races / discard-all fallback rules.
                                              (5) full runs: scripted race policy and scripted_pilot_best_short end with
                                              compute_used == budget; discarded compute logged.
                                              (6) prompt contains the race documentation, the race-budget line, the pilot
                                              table and the kept v8 sentences.
                                              (7) a race decision parses end-to-end through the Claude policy (mocked
                                              call_claude): race result in the log, adopt_race applied, probe_compute set.
  python scripts/smoke/smoke_v9.py claude  -> the real Claude run completed; prompts contain the race doc; decisions parse.
"""
import json, os, sys, torch
sys.path.insert(0, "src")
import harness as H
import run_arms as R

OUT = "results/smoke_v9"
os.makedirs(OUT, exist_ok=True)
mode = sys.argv[1]
SEED = 1000
RACE_TXT = "A race measures an H-epoch effect, longer than a look-ahead but shorter than the full run."
TITLE = "Regularisation pilot (tuning seeds 1000, 1001, 1002"


def sd_equal(a, b):
    return all(torch.equal(a[k], b[k]) for k in a) and a.keys() == b.keys()


def opt_equal(A, B):
    for (oa, _), (ob, _) in zip(A.opts, B.opts):
        sa, sb = oa.state_dict(), ob.state_dict()
        if sa["param_groups"] != sb["param_groups"]:
            return False
        for k in sa["state"]:
            for kk, v in sa["state"][k].items():
                w = sb["state"][k][kk]
                if torch.is_tensor(v) and not torch.equal(v, w):
                    return False
    return True


def avg_equal(A, B):
    if (A.avg is None) != (B.avg is None):
        return False
    return A.avg is None or (sd_equal(A.avg["sd"], B.avg["sd"]) and A.avg["n"] == B.avg["n"])


if mode == "checks":
    data = H.load_data()
    tuned = json.load(open(R.TUNED))
    v8 = json.load(open("results/smoke_v8/smoke_checks.json"))
    start = dict(R.START_TRANSFERRED)
    out = {}
    # (1) no race -> bit-identical to v8
    fr, _ = R.run_controlled(data, SEED, start, R.frozen_policy)
    out["frozen_val"] = H.evaluate(fr.model, data)["val_acc"]
    out["frozen_val_v8_smoke"] = v8["frozen_val"]
    out["frozen_matches_v8"] = out["frozen_val"] == v8["frozen_val"]
    f0, _ = R.run_controlled(data, 0, start, R.frozen_policy)
    v8f0 = json.load(open("results/v8_previous/runs/frozen_agent_seed0.json"))
    out["frozen_seed0_val"] = H.evaluate(f0.model, data)["val_acc"]
    out["frozen_seed0_matches_v8"] = out["frozen_seed0_val"] == v8f0["val_acc"] and int(f0.compute) == v8f0["compute_used"]
    del f0
    pb_cfg = R.pilot_best_cfg()
    acts = R.pilot_actions(pb_cfg)
    pb, _ = R.run_controlled(data, SEED, start, R.make_scripted_policy(acts))
    pv2 = json.load(open(R.REG_PILOT_V2))
    row = next(c for c in pv2["configs"] if all(c[k] == pb_cfg[k] for k in pb_cfg))
    out["scripted_pilot_best_seed1000_val"] = round(H.evaluate(pb.model, data)["val_acc"], 4)
    out["pilot_v2_argmax_row_seed1000"] = row["per_seed"]["1000"]["val_acc"]
    out["scripted_pilot_best_matches_v8_pilot"] = out["scripted_pilot_best_seed1000_val"] == out["pilot_v2_argmax_row_seed1000"]
    out["no_race_sched_has_no_u0"] = "u0" not in pb.sched and pb.race_discarded == 0 and pb.races == []
    del pb

    # base state at the 15% decision: pilot action at 5% + EMA from 5% (so the averaging shadow is covered too)
    m = [int(f * H.BUDGET) // H.BS * H.BS for f in H.DECISION_FRACS]
    def base_state():
        T = H.Trainer(data, SEED, start["family"], start["lr"], start["wd"])
        T.train_until(m[0]); T.apply(dict(acts[0])); T.apply({"type": "set_averaging", "mode": "ema", "decay": 0.99})
        T.train_until(m[1]); T.save_ckpt()
        return T
    base = base_state()
    c0 = base.compute

    # (2) identical batches across branches
    b1, b2 = base.fork(), base.fork()
    x1, y1 = b1.stream.next(); x2, y2 = b2.stream.next()
    xm, ym = base.fork().stream.next()
    out["fork_first_batch_identical"] = bool(torch.equal(x1, x2) and torch.equal(y1, y2) and torch.equal(x1, xm))
    out["fork_cutout_gen_identical"] = bool(torch.equal(b1.cut_gen.get_state(), b2.cut_gen.get_state()))
    out["fork_shares_data_not_model"] = b1.data is base.data and b1.model is not base.model and b1.ckpts is base.ckpts
    del b1, b2
    T = base.fork()
    A = {"type": "set_wd", "wd": 0.1}
    r = T.race(1, [A, dict(A)], 1)
    out["identical_candidates_race"] = {k: r[k] for k in ("epochs", "compute_if_adopt", "compute_if_discard_all")}
    br = T._race_pending["branches"]
    out["identical_candidates_same_weights"] = sd_equal(br[0].model.state_dict(), br[1].model.state_dict())
    out["identical_candidates_same_trace"] = r["branches"][0]["val_trace_per_half_epoch"] == r["branches"][1]["val_trace_per_half_epoch"]
    out["race_does_not_touch_main"] = T.compute == c0 and sd_equal(T.model.state_dict(), base.model.state_dict())
    T.apply({"type": "continue"})      # discard both -> 90,000 charged
    out["discard_all"] = dict(compute=T.compute, expected=c0 + 2 * H.EPOCH, discarded=T.race_discarded,
                              weights_unchanged=sd_equal(T.model.state_dict(), base.model.state_dict()))
    out["discard_all_ok"] = T.compute == c0 + 2 * H.EPOCH and T.race_discarded == 2 * H.EPOCH and out["discard_all"]["weights_unchanged"]
    lr_before = base.current_lr()
    out["discard_lr_continuity"] = dict(before=lr_before, after=T.current_lr())
    out["discard_lr_continuity_ok"] = abs(T.current_lr() - lr_before) <= 1e-12 * max(1.0, lr_before)
    del T

    # (3) adoption == main-line application, for a non-trivial candidate and for 'continue'
    adopt = {}
    for H_, cand, idx in [(1, {"type": "set_regularization", "label_smoothing": 0.0, "wd": 0.1}, 1), (2, "continue", 0)]:
        T1, T2 = base.fork(), base.fork()
        other = {"type": "set_lr", "lr_scale": 0.7}
        cands = ["continue", cand] if cand != "continue" else ["continue", other]
        r = T1.race(H_, cands, 1)
        app = T1.apply({"type": "adopt_race", "index": idx})
        if cand != "continue":
            T2.apply(dict(cand))
        T2.train_until(c0 + H_ * H.EPOCH)
        D = H_ * H.EPOCH
        e = dict(candidate=cand, H=H_, applied=app,
                 weights_equal=sd_equal(T1.model.state_dict(), T2.model.state_dict()),
                 opt_equal=opt_equal(T1, T2), avg_equal=avg_equal(T1, T2),
                 reg_equal=(T1.cutout, T1.label_smoothing, T1.wd) == (T2.cutout, T2.label_smoothing, T2.wd),
                 val_equal=H.evaluate(T1.model, data)["val_acc"] == H.evaluate(T2.model, data)["val_acc"],
                 race_reported_val=r["branches"][idx]["val_acc"], t2_val=round(H.evaluate(T2.model, data)["val_acc"], 4),
                 compute=T1.compute, expected_compute=c0 + H_ * H.EPOCH + D, discarded=T1.race_discarded,
                 lr_t1_now=T1.current_lr(), lr_t2_now=T2.current_lr())
        e["lr_continuity"] = abs(e["lr_t1_now"] - e["lr_t2_now"]) <= 1e-12 * max(1.0, e["lr_t2_now"])
        # compressed schedule: T1's LR at c == T2's planned LR at the uniformly time-compressed point; 0 at the budget
        c1, c2 = T1.compute, T2.compute
        rate = (H.BUDGET - c2) / (H.BUDGET - c1)
        pts = list(range(c1, H.BUDGET, 50 * H.BS))
        e["compression_max_abs_err"] = max(abs(T1.lr_at(c) - T2.lr_at(c2 + (c - c1) * rate)) for c in pts)
        e["lr_at_budget"] = T1.lr_at(H.BUDGET)
        e["lr_last_step_positive"] = T1.lr_at(H.BUDGET - H.BS) > 0
        T1.train_until(H.BUDGET)
        e["final_compute"] = T1.compute
        e["main_line_steps"] = (T1.compute - T1.race_discarded) // H.BS
        e["ok"] = (e["weights_equal"] and e["val_equal"] and e["race_reported_val"] == e["t2_val"] and e["opt_equal"] and e["avg_equal"] and e["reg_equal"] and e["lr_continuity"] and
                   e["compute"] == e["expected_compute"] and e["discarded"] == D and e["compression_max_abs_err"] < 1e-12 and
                   e["lr_at_budget"] == 0.0 and e["lr_last_step_positive"] and e["final_compute"] == H.BUDGET)
        adopt[f"H{H_}_{'continue' if cand == 'continue' else 'action'}"] = e
        del T1, T2
    out["adopt"] = adopt

    # (4) rules
    rules = {}
    T = base.fork()
    rules["k0_refused"] = "error" in T.race(1, ["continue", A], 0)
    rules["k6_refused"] = "error" in T.race(1, ["continue", A], 6)
    rules["H4_refused"] = "error" in T.race(4, ["continue", A], 1)
    rules["three_candidates_refused"] = "error" in T.race(1, ["continue", A, A], 1)
    rules["continue_only_refused"] = "error" in T.race(1, ["continue", "continue"], 1)
    rules["bad_type_refused"] = "error" in T.race(1, ["continue", {"type": "switch_optimizer", "optimizer": "muon"}], 1)
    rules["two_actions_H2_refused_by_cap"] = "error" in T.race(2, [A, dict(A, wd=0.2)], 1)
    r = T.race(2, ["continue", A], 1)
    rules["continue_vs_A_H2_allowed"] = "error" not in r and r["discard_all_allowed"] is False
    rules["second_race_same_decision_refused"] = "error" in T.race(1, ["continue", A], 1)
    T.apply({"type": "set_lr", "lr_scale": 1.0})     # non-adopt answer -> discard all would be 180k > cap -> keep 'continue'
    rules["fallback"] = T.races[-1]
    rules["fallback_ok"] = T.races[-1]["adopted"] == 0 and T.race_discarded == 2 * H.EPOCH and T.races[-1]["note"] is not None
    st = T.race_status(2)
    rules["after_90k_status"] = st
    r2 = T.race(1, ["continue", A], 2)
    T.apply({"type": "adopt_race", "index": 1})
    rules["second_race_adopted"] = T.races[-1]["adopted"] == 1 and T.race_discarded == 3 * H.EPOCH
    rules["third_race_refused"] = "error" in T.race(1, ["continue", A], 3) and not T.race_status(3)["available"]
    rules["adopt_without_race_is_continue"] = T.apply({"type": "adopt_race", "index": 0}) == {"type": "continue"}
    rules["compute_after"] = T.compute
    rules["compute_le_budget"] = T.compute <= H.BUDGET
    U = base.fork(); U.race(3, ["continue", A], 1); U.apply({"type": "adopt_race", "index": 1})
    rules["H3_adopt_uses_full_cap"] = U.race_discarded == H.RACE_DISCARD_CAP and not U.race_status(2)["available"]
    del U
    rules["ok"] = all(v for k, v in rules.items() if k.endswith(("refused", "allowed", "_ok", "adopted", "is_continue", "le_budget", "full_cap")))
    out["rules"] = rules
    del T, base

    # (5) full runs through run_controlled
    def race_policy(tr, k, final, allow_ckpt):
        if final:
            return {"final": "current"}, None
        if k == 0:
            return dict(acts[0]), None
        if k in (1, 3):
            res = tr.race(1, ["continue", {"type": "set_wd", "wd": 0.1}], k)
            assert "error" not in res, res
            best = max(range(2), key=lambda i: res["branches"][i]["val_acc"])
            return {"type": "adopt_race", "index": best}, None
        return {"type": "continue"}, None
    T, _ = R.run_controlled(data, SEED, start, race_policy)
    out["full_race_run"] = dict(compute_used=T.compute, discarded=T.race_discarded, races=T.races,
                                val=H.evaluate(T.model, data)["val_acc"],
                                event_types=[(e["compute"], e["type"]) for e in T.events])
    out["full_race_run_ok"] = T.compute == H.BUDGET and T.race_discarded == 2 * H.EPOCH and len(T.races) == 2
    del T
    S, _ = R.run_controlled(data, SEED, start, R.make_short_policy(acts))
    out["scripted_pilot_best_short"] = dict(compute_used=S.compute, discarded=S.race_discarded,
                                            val=round(H.evaluate(S.model, data)["val_acc"], 4),
                                            minus_scripted_pilot_best_pp=round(100 * (H.evaluate(S.model, data)["val_acc"] - out["scripted_pilot_best_seed1000_val"]), 3))
    out["short_ok"] = S.compute == H.BUDGET and S.race_discarded == R.SHORT_DISCARD
    del S
    Rr, _ = R.run_controlled(data, SEED, start, R.make_random_policy(SEED, tuned))
    out["random_controller"] = dict(compute_used=Rr.compute, races=Rr.races, n_events=len(Rr.events))
    out["random_ok"] = Rr.compute <= H.BUDGET
    del Rr

    # (6) prompt
    rep1 = R.report(fr, tuned, True, False, R.PROV_TRANSFERRED, 1)
    rep0 = R.report(fr, tuned, True, False, R.PROV_TRANSFERRED, 0)
    out["race_doc_in_system"] = RACE_TXT in R.SYSTEM and '{"probe":"race","epochs":H,"candidates":[A,B]}' in R.SYSTEM and "__" not in R.SYSTEM
    out["race_in_probe_help"] = '"probe":"race"' in R.PROBE_HELP.format(n=R.MAX_PROBES)
    out["race_line_in_report"] = "Branch race budget: races used 0/2" in rep1 and "available at this decision: yes" in rep1 and \
        "available at this decision: no" in rep0
    out["v8_text_kept"] = ("'continue' is the right call" in R.SYSTEM and "Compound actions: one decision can set several fields at once." in R.SYSTEM
                           and "An end_frac reserve is only useful if you will finalise with bn: recompute" in R.SYSTEM and TITLE in rep1)
    out["max_probes"] = R.MAX_PROBES

    # (7) mocked Claude: race request -> adopt
    calls = []
    def fake(prompt):
        calls.append(prompt)
        if "This is the FINAL decision" in prompt:
            return 'ok\n```json\n{"final":"current"}\n```', 0.0, 0
        if "## Branch race pending" in prompt:
            return 'adopt\n```json\n{"type":"adopt_race","index":1}\n```', 0.0, 0
        if "race available at this decision: yes" in prompt and "races used 0/2" in prompt:
            return ('test wd\n```json\n{"probes":[{"probe":"race","epochs":1,"candidates":["continue",'
                    '{"type":"set_regularization","wd":0.1}]}]}\n```'), 0.0, 0
        return 'keep\n```json\n{"type":"continue"}\n```', 0.0, 0
    R.call_claude = fake
    lp = f"{OUT}/mock_claude_seed{SEED}.jsonl"
    T, logs = R.run_controlled(data, SEED, start, R.make_claude_policy(tuned, "mock"), True, lp)
    rows = [json.loads(l) for l in open(lp)]
    rr = [r_ for r_ in rows if any(p.get("type") == "race" for p in r_["probes"])]
    out["mock"] = dict(n_rows=len(rows), decision_indices=[r_["decision_index"] for r_ in rows],
                       race_rows=[dict(k=r_["decision_index"], action=r_["action"], is_default=r_["is_default"],
                                       probe_compute=r_["probe_compute"], race=r_.get("race")) for r_ in rr],
                       compute_used=T.compute, memory_has_race='"type": "race"' in rows[-2]["prompt"])
    out["mock_ok"] = (len(rr) == 1 and rr[0]["action"]["type"] == "adopt_race" and not rr[0]["is_default"] and
                      rr[0]["probe_compute"] == H.EPOCH and T.compute == H.BUDGET and rr[0]["decision_index"] == 1)
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open(f"{OUT}/smoke_checks.json", "w"), indent=1, default=str)
    assert out["frozen_matches_v8"] and out["frozen_seed0_matches_v8"] and out["scripted_pilot_best_matches_v8_pilot"]
    assert out["no_race_sched_has_no_u0"]
    assert out["fork_first_batch_identical"] and out["fork_cutout_gen_identical"] and out["fork_shares_data_not_model"]
    assert out["identical_candidates_same_weights"] and out["identical_candidates_same_trace"] and out["race_does_not_touch_main"]
    assert out["discard_all_ok"] and out["discard_lr_continuity_ok"]
    assert all(e["ok"] for e in adopt.values()), adopt
    assert rules["ok"], rules
    assert out["full_race_run_ok"] and out["short_ok"] and out["random_ok"]
    assert out["race_doc_in_system"] and out["race_in_probe_help"] and out["race_line_in_report"] and out["v8_text_kept"]
    assert out["mock_ok"], out["mock"]
    print("SMOKE CHECKS OK")

elif mode == "claude":
    lp = f"{OUT}/agent_logs/claude_agent_seed1000.jsonl"
    rows = [json.loads(l) for l in open(lp)]
    run = json.load(open(f"{OUT}/runs/claude_agent_seed1000.json"))
    parsed = [R.parse_json(r["response"].split("=====ROUND=====")[-1]) is not None for r in rows]
    res = dict(n_rows=len(rows), decision_indices=[r["decision_index"] for r in rows], actions=[r["action"] for r in rows],
               nondefault=[not r["is_default"] for r in rows], race_doc_in_prompt=all(RACE_TXT in r["prompt"] for r in rows),
               pilot_v2_in_prompt=all(TITLE in r["prompt"] for r in rows), parsed=parsed,
               probes=[r.get("probes", []) for r in rows], probe_compute=[r["probe_compute"] for r in rows],
               races=run.get("races"), race_discarded=run.get("race_discarded"), tokens=[r["tokens"] for r in rows],
               latency_s=[r["latency_s"] for r in rows], compute_used=run["compute_used"], val_acc=run["val_acc"],
               events=run["events"], reasons=[R.reason_snippet(r["response"], 600) for r in rows])
    print(json.dumps(res, indent=1, default=str))
    json.dump(res, open(f"{OUT}/claude_checks.json", "w"), indent=1, default=str)
    assert res["race_doc_in_prompt"] and res["pilot_v2_in_prompt"] and parsed[0]
    assert run["compute_used"] <= H.BUDGET
    print("SMOKE CLAUDE OK")
