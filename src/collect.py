"""Build results/cifar10_runs.json (scorer manifest) and a validation-split analysis (results/analysis.json, figures/).

Only the 5k validation split carved from the training set is used here; the CIFAR-10 test split is never read.
"""
import glob, json, os, sys
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import harness as H
from run_arms import CLAUDE_MODEL

# v5: manifest order = REQUIRED arms first (arm-major, seeds ascending), then recommended arms, so a time-limited scorer
# always evaluates every required (arm, seed) before any recommended run.
REQUIRED = ["claude_agent", "frozen_agent", "static_adamw", "static_sgd_momentum", "static_lion", "static_muon"]
RECOMMENDED = ["rule_based", "random_controller", "best_val_checkpoint", "claude_agent_no_ckpt"]
ARM_ORDER = REQUIRED + RECOMMENDED


def load(dirn):
    runs = {}
    for f in glob.glob(f"{dirn}/*.json"):
        r = json.load(open(f)); runs[(r["arm"], r["seed"])] = r
    return runs


def paired(a, b, runs, seeds):
    d = np.array([100 * (runs[(a, s)]["val_acc"] - runs[(b, s)]["val_acc"]) for s in seeds])
    if len(d) < 2:
        return None
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    t = stats.t.ppf(0.975, len(d) - 1)
    p = stats.ttest_1samp(d, 0).pvalue if d.std() > 0 else 1.0
    return dict(mean_pp=round(m, 3), ci95=[round(m - t * se, 3), round(m + t * se, 3)], p=float(p), n=len(d),
                wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()))


def action_stats(pattern):
    rows = [json.loads(l) for f in sorted(glob.glob(pattern)) for l in open(f)]
    if not rows:
        return {}
    types = {}
    for r in rows:
        t = r["action"].get("type"); types[t] = types.get(t, 0) + 1
    probes = [pr for r in rows for pr in r.get("probes", [])]
    ptypes = {}
    for pr in probes:
        t = pr.get("type", "error"); ptypes[t] = ptypes.get(t, 0) + 1
    return dict(n_decisions=len(rows), probe_types=ptypes, n_probe_calls=len(probes), nondefault_fraction=round(float(np.mean([not r["is_default"] for r in rows])), 3),
                action_types=types, probe_requests=sum(r["prompt"].count("=====ROUND=====") for r in rows),
                mean_latency_s=round(float(np.mean([r["latency_s"] for r in rows])), 2),
                mean_tokens=round(float(np.mean([r["tokens"] for r in rows]))),
                total_probe_compute=int(sum(r["probe_compute"] for r in rows)),
                **per_run_costs(pattern))


def per_run_costs(pattern):
    """v4: Claude cost per RUN (sum over its decision points), plus memory-block presence."""
    per = []
    for f in sorted(glob.glob(pattern)):
        rows = [json.loads(l) for l in open(f)]
        per.append(dict(tokens=sum(r["tokens"] for r in rows), latency_s=sum(r["latency_s"] for r in rows),
                        n_probes=sum(len(r.get("probes", [])) for r in rows),
                        n_nondefault=sum(not r["is_default"] for r in rows),
                        memory_prompts=sum("## Your previous decisions in this run" in r["prompt"] for r in rows)))
    if not per:
        return {}
    mean = lambda k: round(float(np.mean([p[k] for p in per])), 2)
    return dict(per_run=dict(n_runs=len(per), mean_tokens=mean("tokens"), mean_latency_s=mean("latency_s"),
                             mean_probes=mean("n_probes"), mean_nondefault=mean("n_nondefault"),
                             runs_with_any_probe=sum(p["n_probes"] > 0 for p in per),
                             total_memory_prompts=sum(p["memory_prompts"] for p in per)))


def main():
    runs = load("results/runs")
    seeds = sorted({s for (a, s) in runs if a == "claude_agent"})
    manifest = dict(compute_unit="training examples processed (forward+backward), incl. probes and discarded branches",
                    compute_budget_per_run=H.BUDGET,
                    agent_command=f"claude -p --output-format json --model {CLAUDE_MODEL}", runs=[])
    for arm in ARM_ORDER:
        for s in seeds:
            r = runs.get((arm, s))
            if r is None:
                continue
            e = dict(arm=arm, seed=s, checkpoint=r["checkpoint"], compute_used=r["compute_used"])
            if arm.startswith("claude_agent"):
                e["decision_log"] = r["decision_log"]
            manifest["runs"].append(e)
    ma = [e["arm"] for e in manifest["runs"]]
    nreq = sum(a in REQUIRED for a in ma)
    assert all(a in REQUIRED for a in ma[:nreq]), "required arms must come first in the manifest"
    assert max(e["compute_used"] for e in manifest["runs"]) <= H.BUDGET, "compute_used exceeds the budget"   # v9
    json.dump(manifest, open("results/cifar10_runs.json", "w"), indent=1)

    an = dict(note="VALIDATION split (5k carved from train) only; test accuracy is measured by the external scorer.",
              seeds=seeds, arms={}, paired_vs_claude={}, actions={})
    for arm in ARM_ORDER:
        v = [100 * runs[(arm, s)]["val_acc"] for s in seeds if (arm, s) in runs]
        if v:
            an["arms"][arm] = dict(n=len(v), mean=round(np.mean(v), 3), std=round(np.std(v, ddof=1), 3) if len(v) > 1 else 0)
    common = lambda a: [s for s in seeds if (a, s) in runs and ("claude_agent", s) in runs]
    for arm in ARM_ORDER[1:]:
        if common(arm):
            an["paired_vs_claude"][arm] = paired("claude_agent", arm, runs, common(arm))
    an["actions"]["claude_agent"] = action_stats("results/agent_logs/claude_agent_seed*.jsonl")
    an["actions"]["claude_agent_no_ckpt"] = action_stats("results/agent_logs/claude_agent_no_ckpt_seed*.jsonl")

    # untuned-start experiments (D2): sgd_low -> results/misspec, adamw_default -> results/misspec_adamw_default
    def misspec_block(dirn):
        ms = load(dirn)
        if not ms:
            return None, None, None
        mseeds = sorted({s for (a, s) in ms if a == "claude_misspec"})
        blk = dict(arms={a: dict(mean=round(100 * np.mean([ms[(a, s)]["val_acc"] for s in mseeds if (a, s) in ms]), 3),
                                 n=sum((a, s) in ms for s in mseeds))
                         for a in ["claude_misspec", "frozen_misspec", "rule_misspec"]},
                   paired={b: paired("claude_misspec", b, ms, [s for s in mseeds if (b, s) in ms])
                           for b in ["frozen_misspec", "rule_misspec"]},
                   actions=action_stats(f"{dirn}/claude_misspec_seed*.jsonl"),
                   decisions=[dict(seed=json.load(open(f))["seed"], events=json.load(open(f))["events"])
                              for f in sorted(glob.glob(f"{dirn}/claude_misspec_seed*.json"))])
        for b in ["static_adamw", "static_muon"]:      # tuned static comparators on the same seeds (main run)
            ss = [s for s in mseeds if (b, s) in runs and ("claude_misspec", s) in ms]
            if ss:
                d = np.array([100 * (ms[("claude_misspec", s)]["val_acc"] - runs[(b, s)]["val_acc"]) for s in ss])
                blk["paired"][b] = dict(mean_pp=round(d.mean(), 3), n=len(d))
        return blk, ms, mseeds
    an["misspec"], ms, mseeds = misspec_block("results/misspec")
    an["misspec_adamw_default"], ms2, mseeds2 = misspec_block("results/misspec_adamw_default")

    # v3: in-run averaging usage by Claude, and averaging-on vs averaging-off split of the paired gain vs frozen
    def averaging_block(arm):
        per = []
        for s in seeds:
            if (arm, s) not in runs:
                continue
            ev = runs[(arm, s)]["events"]
            lp = runs[(arm, s)].get("decision_log")
            rows = [json.loads(l) for l in open(lp)] if lp and os.path.exists(lp) else []
            fin = rows[-1]["action"] if rows and rows[-1]["action"].get("final") else {"final": "current"}
            per.append(dict(seed=s, set_averaging=[e for e in ev if e["type"] == "set_averaging"],
                            final=fin.get("final"), final_note=fin.get("note"),
                            other_nondefault=[e["type"] for e in ev if e["type"] not in ("set_averaging", "continue")],
                            gain_vs_frozen_pp=round(100 * (runs[(arm, s)]["val_acc"] - runs[("frozen_agent", s)]["val_acc"]), 3)
                            if ("frozen_agent", s) in runs else None))
        grp = {}
        for name, sel in [("final_averaging", lambda p: p["final"] == "averaging"),
                          ("final_not_averaging", lambda p: p["final"] != "averaging")]:
            g = [p["gain_vs_frozen_pp"] for p in per if sel(p) and p["gain_vs_frozen_pp"] is not None]
            grp[name] = dict(n=len(g), mean_gain_vs_frozen_pp=round(float(np.mean(g)), 3) if g else None)
        return dict(per_seed=per, groups=grp,
                    n_seeds_enabled=sum(bool(p["set_averaging"]) for p in per),
                    n_seeds_final_averaging=sum(p["final"] == "averaging" for p in per))
    an["averaging"] = {a: averaging_block(a) for a in ["claude_agent", "claude_agent_no_ckpt", "random_controller"]}

    # v3 diagnostic arms (NOT in the manifest): frozen + fixed averaging rule
    dg = load("results/diagnostics")
    if dg:
        an["diagnostics"] = {}
        for arm in sorted({a for (a, s) in dg}):
            ss = [s for s in seeds if (arm, s) in dg and ("frozen_agent", s) in runs]
            d = np.array([100 * (dg[(arm, s)]["val_acc"] - runs[("frozen_agent", s)]["val_acc"]) for s in ss])
            bias = [100 * (dg[(arm, s)]["bn_averaged_val_acc_at_end"] - dg[(arm, s)]["val_acc"]) for s in ss
                    if dg[(arm, s)].get("bn_averaged_val_acc_at_end") is not None]
            tmp = {**runs, **{(arm, s): dg[(arm, s)] for s in ss}}
            an["diagnostics"][arm] = dict(
                n=len(ss), val_mean=round(100 * float(np.mean([dg[(arm, s)]["val_acc"] for s in ss])), 3),
                paired_vs_frozen=paired(arm, "frozen_agent", tmp, ss),
                paired_vs_static_adamw=paired(arm, "static_adamw", tmp, [s for s in ss if ("static_adamw", s) in runs]),
                bn_averaged_minus_final_pp=dict(mean=round(float(np.mean(bias)), 3), max_abs=round(float(np.max(np.abs(bias))), 3)) if bias else None,
                compute_used_max=max(dg[(arm, s)]["compute_used"] for s in ss))
    # v5: best static arm (by mean val) and Claude's paired gain over it
    st_means = {a: an["arms"][a]["mean"] for a in REQUIRED[2:] if a in an["arms"]}
    if st_means:
        bs = max(st_means, key=st_means.get)
        an["best_static"] = dict(arm=bs, mean=st_means[bs], paired_claude_minus_best_static=an["paired_vs_claude"].get(bs))

    # v5: what Claude did per seed (non-continue events with their budget fraction), LR repairs in particular
    def intervention_block(arm, rdict, ss):
        per = []
        for s in ss:
            if (arm, s) not in rdict:
                continue
            ev = [dict(frac=round(e["compute"] / H.BUDGET, 3), **{k: v for k, v in e.items() if k != "compute"})
                  for e in rdict[(arm, s)]["events"] if e.get("type") != "continue" or len(e) > 2]
            lr_ev = [e for e in ev if "base_lr" in e or "lr" in e]
            per.append(dict(seed=s, events=ev, first_lr_change=lr_ev[0] if lr_ev else None))
        n_lr = sum(p["first_lr_change"] is not None for p in per)
        return dict(per_seed=per, n_seeds_lr_change=n_lr,
                    first_lr_change_fracs=[p["first_lr_change"]["frac"] for p in per if p["first_lr_change"]])
    an["interventions"] = {a: intervention_block(a, runs, seeds) for a in ["claude_agent", "claude_agent_no_ckpt"]}

    # v5 optional UNSCORED diagnostic: claude_tuned_start (Claude from the tuned 30-epoch optimum; frozen twin = static_<best>)
    tsr = load("results/diagnostics/runs")
    if tsr:
        ss = sorted(s for (a, s) in tsr if a == "claude_tuned_start")
        twin = tsr[("claude_tuned_start", ss[0])].get("frozen_twin", "static_adamw")
        tmp = {**runs, **tsr}
        an["claude_tuned_start"] = dict(
            note="UNSCORED diagnostic: same v5 harness, start = tuned 30-epoch optimum; frozen twin = " + twin,
            n=len(ss), val_mean=round(100 * float(np.mean([tsr[("claude_tuned_start", s)]["val_acc"] for s in ss])), 3),
            paired_vs_frozen_twin=paired("claude_tuned_start", twin, tmp, [s for s in ss if (twin, s) in runs]),
            paired_vs_claude_agent=paired("claude_tuned_start", "claude_agent", tmp, [s for s in ss if ("claude_agent", s) in runs]),
            actions=action_stats("results/diagnostics/agent_logs/claude_tuned_start_seed*.jsonl"),
            interventions=intervention_block("claude_tuned_start", tsr, ss))

    # v6: regularisation lever (set_regularization) usage, generalisation gap, and the tool-vs-decision decomposition
    allr = {**runs, **{k: v for k, v in (dg or {}).items()}}
    def reg_block(arm, rdict):
        per = []
        for s in seeds:
            if (arm, s) not in rdict:
                continue
            r = rdict[(arm, s)]
            ev = [dict(frac=round(e["compute"] / H.BUDGET, 3), **{k: v for k, v in e.items() if k not in ("compute", "type")})
                  for e in r["events"] if e.get("type") == "set_regularization"]
            h = r["history"]
            per.append(dict(seed=s, set_regularization=ev,
                            final_cutout=h[-1].get("cutout"), final_label_smoothing=h[-1].get("label_smoothing"),
                            gain_vs_frozen_pp=round(100 * (r["val_acc"] - runs[("frozen_agent", s)]["val_acc"]), 3)
                            if ("frozen_agent", s) in runs else None,
                            gain_vs_scripted_table_lr_pp=round(100 * (r["val_acc"] - allr[("scripted_table_lr", s)]["val_acc"]), 3)
                            if ("scripted_table_lr", s) in allr else None,
                            gain_vs_frozen_cutout_diag_pp=round(100 * (r["val_acc"] - allr[("frozen_cutout_diag", s)]["val_acc"]), 3)
                            if ("frozen_cutout_diag", s) in allr else None,
                            gain_vs_scripted_pilot_best_pp=round(100 * (r["val_acc"] - allr[("scripted_pilot_best", s)]["val_acc"]), 3)
                            if ("scripted_pilot_best", s) in allr else None))
            ons = [e for e in ev if (e.get("cutout") or 0) > 0]
            per[-1]["first_cutout_on"] = ons[0] if ons else None
        used = [p for p in per if p["set_regularization"]]
        on = [p for p in per if p["first_cutout_on"]]
        early = [p for p in on if p["first_cutout_on"]["frac"] <= 0.15 + 1e-6]
        grp = lambda sel, k: (lambda g: dict(n=len(g), mean=round(float(np.mean(g)), 3) if g else None))(
            [p[k] for p in per if sel(p) and p[k] is not None])
        cut_vals, ls_vals = {}, {}
        for p in on:
            c = str(p["first_cutout_on"]["cutout"]); cut_vals[c] = cut_vals.get(c, 0) + 1
        for p in per:
            l = str(p["final_label_smoothing"]); ls_vals[l] = ls_vals.get(l, 0) + 1
        # v7: usage + timing summary (pre-registered hypothesis: cutout on at the 5% or 15% decision in >= 8/10 seeds)
        # v8: compound actions (LR and/or wd carried inside set_regularization) and the 5% timing
        by5 = [p for p in on if p["first_cutout_on"]["frac"] <= 0.05 + 1e-6]
        comp = [p for p in per if any(("base_lr" in e or "lr" in e or "wd" in e) for e in p["set_regularization"])]
        wd_vals = {}
        for p in per:
            for e in p["set_regularization"]:
                if "wd" in e:
                    wd_vals[str(e["wd"])] = wd_vals.get(str(e["wd"]), 0) + 1
        first_cfg = {}
        for p in on:
            f = p["first_cutout_on"]; k = f"c{f.get('cutout')}_ls{f.get('label_smoothing', 'keep')}_wd{f.get('wd', 'keep')}@{f['frac']:g}"
            first_cfg[k] = first_cfg.get(k, 0) + 1
        return dict(per_seed=per, n_seeds_used=len(used), n_seeds_cutout_on_by_5pct=len(by5),
                    n_seeds_compound=len(comp), wd_values_in_set_regularization=wd_vals, first_cutout_on_configs=first_cfg,
                    gain_vs_scripted_pilot_best=grp(lambda p: True, "gain_vs_scripted_pilot_best_pp"), n_actions=sum(len(p["set_regularization"]) for p in per),
                    first_use_fracs=[p["set_regularization"][0]["frac"] for p in used],
                    n_seeds_cutout_on=len(on), n_seeds_cutout_on_by_15pct=len(early),
                    first_cutout_on_fracs=[p["first_cutout_on"]["frac"] for p in on],
                    first_cutout_values=cut_vals, final_label_smoothing_values=ls_vals,
                    gain_vs_frozen_cutout_diag_by_group=dict(
                        cutout_by_15pct=grp(lambda p: p in early, "gain_vs_frozen_cutout_diag_pp"),
                        cutout_later=grp(lambda p: p in on and p not in early, "gain_vs_frozen_cutout_diag_pp"),
                        no_cutout=grp(lambda p: p not in on, "gain_vs_frozen_cutout_diag_pp")))
    an["regularization"] = {a: reg_block(a, runs) for a in ["claude_agent", "claude_agent_no_ckpt", "random_controller"]}
    tsr_ = load("results/diagnostics/runs")
    if tsr_:
        an["regularization"]["claude_tuned_start"] = reg_block("claude_tuned_start", tsr_)

    def gap_stats(arm, rdict):
        ss = [s for s in seeds if (arm, s) in rdict and "train_eval_acc" in rdict[(arm, s)]["history"][-1]]
        if not ss:
            return None
        g = lambda s, i: 100 * (rdict[(arm, s)]["history"][i]["train_eval_acc"] - rdict[(arm, s)]["history"][i]["val_acc"])
        mid = lambda s: len(rdict[(arm, s)]["history"]) // 2
        return dict(n=len(ss), final_gap_acc_pp=round(float(np.mean([g(s, -1) for s in ss])), 3),
                    mid_gap_acc_pp=round(float(np.mean([g(s, mid(s)) for s in ss])), 3),
                    final_train_eval_acc=round(100 * float(np.mean([rdict[(arm, s)]["history"][-1]["train_eval_acc"] for s in ss])), 3))
    an["generalisation_gap"] = {a: gap_stats(a, allr) for a in ["frozen_agent", "static_adamw", "claude_agent",
                                                                  "scripted_table_lr", "frozen_cutout_diag", "scripted_pilot_best",
                                                                  "scripted_pilot_best_short"]
                                 if gap_stats(a, allr)}
    dec = {}
    for a, b in [("claude_agent", "frozen_agent"), ("claude_agent", "scripted_table_lr"), ("claude_agent", "frozen_cutout_diag"),
                 ("scripted_table_lr", "frozen_agent"), ("frozen_cutout_diag", "scripted_table_lr"),
                 ("frozen_cutout_diag", "frozen_agent"), ("claude_agent", "static_adamw"), ("frozen_cutout_diag", "static_adamw"),
                 ("claude_agent_no_ckpt", "frozen_agent"), ("claude_agent_no_ckpt", "scripted_table_lr"),
                 ("claude_agent_no_ckpt", "frozen_cutout_diag"),
                 # v8: information vs judgement (scripted_pilot_best = base_lr 8e-3 + pilot-v2 argmax at 5%, final current)
                 ("claude_agent", "scripted_pilot_best"), ("scripted_pilot_best", "frozen_cutout_diag"),
                 ("scripted_pilot_best", "frozen_agent"), ("scripted_pilot_best", "static_adamw"),
                 ("claude_agent_no_ckpt", "scripted_pilot_best"),
                 # v9: tool value beyond the table, and the pure cost of 90k discarded examples
                 ("scripted_pilot_best_short", "scripted_pilot_best"), ("claude_agent", "scripted_pilot_best_short"),
                 ("claude_agent_no_ckpt", "scripted_pilot_best_short")]:
        ss = [s for s in seeds if (a, s) in allr and (b, s) in allr]
        if len(ss) >= 2:
            dec[f"{a} - {b}"] = paired(a, b, allr, ss)
    an["decomposition"] = dec

    # v9: branch-race usage (per run records `races`; agent logs carry the race result in `probes` and `race`)
    def race_block(arm, rdict, log_glob=None):
        per = []
        for s in seeds:
            if (arm, s) not in rdict:
                continue
            r = rdict[(arm, s)]
            rs = r.get("races") or []
            per.append(dict(seed=s, n_races=len(rs), discarded=int(r.get("race_discarded", 0)),
                            races=[dict(frac=round(x["at_compute"] / H.BUDGET, 3), epochs=x["epochs"], candidates=x["candidates"],
                                        adopted=x["adopted"], discarded=x["discarded"], branch_val_acc=x["branch_val_acc"],
                                        main_line_val_acc_before=x["main_line_val_acc_before"], note=x.get("note"))
                                   for x in rs],
                            gain_vs_scripted_pilot_best_pp=round(100 * (r["val_acc"] - allr[("scripted_pilot_best", s)]["val_acc"]), 3)
                            if ("scripted_pilot_best", s) in allr else None))
        if not per:
            return None
        rows = [json.loads(l) for f in sorted(glob.glob(log_glob)) for l in open(f)] if log_glob else []
        req = [pr for r_ in rows for pr in r_.get("probes", []) if pr.get("type") == "race"]
        allr_ = [x for p in per for x in p["races"]]
        adopted_action = [x for x in allr_ if x["adopted"] is not None and x["candidates"][x["adopted"]] != "continue"]
        grp = lambda sel: (lambda g: dict(n=len(g), mean=round(float(np.mean(g)), 3) if g else None))(
            [p["gain_vs_scripted_pilot_best_pp"] for p in per if sel(p) and p["gain_vs_scripted_pilot_best_pp"] is not None])
        return dict(n_seeds=len(per), n_seeds_with_race=sum(p["n_races"] > 0 for p in per), n_races=len(allr_),
                    race_requests_in_logs=len(req), refused_requests=sum("error" in pr for pr in req),
                    refusal_reasons=sorted({pr["error"] for pr in req if "error" in pr}),
                    n_adopted=sum(x["adopted"] is not None for x in allr_), n_adopted_action_branch=len(adopted_action),
                    n_discard_all=sum(x["adopted"] is None for x in allr_),
                    epochs_hist={str(h): sum(x["epochs"] == h for x in allr_) for h in H.RACE_EPOCHS},
                    fracs=sorted(x["frac"] for x in allr_),
                    mean_discarded_per_run=round(float(np.mean([p["discarded"] for p in per])), 1),
                    max_discarded=max(p["discarded"] for p in per),
                    adopted_branch_won=sum(x["adopted"] is not None and x["branch_val_acc"][x["adopted"]] == max(x["branch_val_acc"]) for x in allr_),
                    gain_vs_scripted_pilot_best_by_group=dict(raced=grp(lambda p: p["n_races"] > 0), no_race=grp(lambda p: p["n_races"] == 0)),
                    per_seed=per)
    an["races"] = {a: race_block(a, runs, g) for a, g in [
        ("claude_agent", "results/agent_logs/claude_agent_seed*.jsonl"),
        ("claude_agent_no_ckpt", "results/agent_logs/claude_agent_no_ckpt_seed*.jsonl"),
        ("random_controller", None)]}
    if tsr_:
        an["races"]["claude_tuned_start"] = race_block("claude_tuned_start", tsr_, "results/diagnostics/agent_logs/claude_tuned_start_seed*.jsonl")
    an["races"] = {k: v for k, v in an["races"].items() if v}
    # v9: arms that must be bit-identical to v8 (no race possible)
    v8r = load("results/v8_previous/runs") if os.path.isdir("results/v8_previous/runs") else {}
    v8d = load("results/v8_previous/diagnostics") if os.path.isdir("results/v8_previous/diagnostics") else {}
    if v8r:
        bi = {}
        for arm in ["frozen_agent", "static_adamw", "static_sgd_momentum", "static_lion", "static_muon", "rule_based",
                    "best_val_checkpoint"]:
            ss = [s for s in seeds if (arm, s) in runs and (arm, s) in v8r]
            bi[arm] = dict(n=len(ss), identical=sum(runs[(arm, s)]["val_acc"] == v8r[(arm, s)]["val_acc"] for s in ss))
        for arm in ["scripted_table_lr", "frozen_cutout_diag", "scripted_pilot_best"]:
            ss = [s for s in seeds if (arm, s) in (dg or {}) and (arm, s) in v8d]
            bi[arm] = dict(n=len(ss), identical=sum(dg[(arm, s)]["val_acc"] == v8d[(arm, s)]["val_acc"] for s in ss))
        an["bit_identity_vs_v8"] = bi
        tmp = {**{(a + "_v8", s): v for (a, s), v in v8r.items()}, **runs}
        ss = [s for s in seeds if ("claude_agent", s) in runs and ("claude_agent_v8", s) in tmp]
        if len(ss) >= 2:
            an["claude_v9_minus_v8"] = paired("claude_agent", "claude_agent_v8", tmp, ss)
    # v7: offline regularisation pilot shown to Claude (tuning seed 1000, validation only)
    if os.path.exists("results/tuning/reg_pilot_v2.json"):     # v8: 3-seed pilot with combinations (shown to Claude in v8)
        rp2 = json.load(open("results/tuning/reg_pilot_v2.json"))
        an["reg_pilot_v2"] = dict(seeds=rp2["seeds"], configs=[{k: c[k] for k in ("cutout", "label_smoothing", "wd", "from_frac", "n",
                                                                                  "val_acc_mean", "val_acc_sd", "val_loss_mean",
                                                                                  "final_acc_gap_mean", "per_seed")}
                                                                for c in rp2["configs"]])
        b = max(rp2["configs"], key=lambda c: c["val_acc_mean"])
        an["reg_pilot_v2"]["argmax"] = {k: b[k] for k in ("cutout", "label_smoothing", "wd", "from_frac", "val_acc_mean")}
        pb = [dg[k] for k in (dg or {}) if k[0] == "scripted_pilot_best"]
        if pb:
            an["reg_pilot_v2"]["scripted_pilot_best_cfg"] = pb[0].get("pilot_cfg")
    if os.path.exists("results/tuning/reg_pilot.json"):
        rp = json.load(open("results/tuning/reg_pilot.json"))
        an["reg_pilot"] = dict(seed=rp["seed"], runs=[{k: r[k] for k in ("cutout", "label_smoothing", "from_frac", "val_acc",
                                                                         "val_loss", "final_acc_gap")} for r in rp["runs"]])

    # v5: comparison with archived v3 (15 ep, flip-only TTA, tuned start) and v4 (30 ep, 6-view TTA, tuned start) runs
    prev = {v: json.load(open(f"results/{v}_previous/analysis.json")) for v in ("v3", "v4", "v5", "v6", "v7", "v8")
            if os.path.exists(f"results/{v}_previous/analysis.json")}
    if prev:
        cur = dict(arms=an["arms"], paired_vs_claude=an["paired_vs_claude"], actions=an["actions"])
        allv = {**prev, "v9": cur}
        an["versions"] = dict(
            note="validation means (pp). v3: 675k budget, flip-only TTA, start = tuned 15-ep optimum; v4: 1.35M budget, "
                 "6-view TTA, start = tuned 30-ep optimum (AdamW 8e-3); v5: 1.35M budget, 4-view TTA, 8 decisions, "
                 "start = 15-ep recipe transferred to 30 ep (AdamW 4e-3), statics tuned at 30 ep; v6: v5 + set_regularization "
                 "(cutout / label smoothing) action + free train-subset generalisation-gap readout; v7: v6 + offline regularisation "
                 "pilot table (seed 1000, validation) in the Claude prompt; v8: v7 with the pilot replaced by a 3-seed pilot "
                 "with combinations (cutout x ls, wd) applied as one compound action at 5%, compound actions documented in the "
                 "prompt, end_frac sentence; v9: v8 + charged paired multi-epoch branch race with keep-best adoption.",
            arms={a: {v: allv[v]["arms"].get(a, {}).get("mean") for v in allv} for a in ARM_ORDER},
            claude_vs_frozen_pp={v: (allv[v]["paired_vs_claude"].get("frozen_agent") or {}).get("mean_pp") for v in allv},
            nondefault_fraction={v: allv[v]["actions"]["claude_agent"].get("nondefault_fraction") for v in allv})
    an["compute_budget_per_run"] = H.BUDGET
    an = {k: v for k, v in an.items() if v is not None}
    json.dump(an, open("results/analysis.json", "w"), indent=1)
    print(json.dumps({k: an[k] for k in an if k != "misspec"}, indent=1))
    for key in ("misspec", "misspec_adamw_default"):
        if key in an:
            print(key, json.dumps({k: v for k, v in an[key].items() if k != "decisions"}, indent=1))
            for d in an[key]["decisions"]:
                print(d)

    # figures: val-acc curves (seed 0) and paired-gain plot
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs("figures", exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    s0 = seeds[0]
    for arm in ["claude_agent", "frozen_agent", "static_muon", "static_sgd_momentum", "static_lion", "random_controller", "rule_based"]:
        if (arm, s0) in runs:
            h = runs[(arm, s0)]["history"]
            ax[0].plot([x["epoch"] for x in h], [x["val_acc"] for x in h], label=arm, lw=1.5)
    ax[0].set_xlabel("compute (epochs of 45k examples)"); ax[0].set_ylabel("validation accuracy")
    ax[0].set_ylim(0.6, 0.96); ax[0].set_title(f"Main-line validation curves (seed {s0})"); ax[0].legend(fontsize=7)
    names = [a for a in ARM_ORDER[1:] if an["paired_vs_claude"].get(a)]
    ms_ = [an["paired_vs_claude"][a]["mean_pp"] for a in names]
    lo = [an["paired_vs_claude"][a]["mean_pp"] - an["paired_vs_claude"][a]["ci95"][0] for a in names]
    ax[1].barh(names, ms_, xerr=lo, color="#4C78A8"); ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set_xlabel("claude_agent minus arm, val acc (pp), mean ± 95% CI"); ax[1].set_title("Paired gain of Claude agent (validation)")
    plt.tight_layout(); plt.savefig("figures/cifar10_val_curves_and_gains.png", dpi=130)
    for msx, sx, title, fn in [(ms, mseeds, "Mis-specified start (SGD lr=0.02)", "misspec_val_curves.png"),
                               (ms2, mseeds2, "Default start (AdamW lr=1e-3)", "misspec_adamw_default_val_curves.png")]:
        if not msx:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for a, c in [("claude_misspec", "C0"), ("frozen_misspec", "C1"), ("rule_misspec", "C2")]:
            for s in sx:
                if (a, s) in msx:
                    h = msx[(a, s)]["history"]
                    ax.plot([x["epoch"] for x in h], [x["val_acc"] for x in h], color=c, alpha=0.6, label=a if s == sx[0] else None)
        ax.set_xlabel("compute (epochs)"); ax.set_ylabel("validation accuracy"); ax.set_ylim(0.6, 0.94)
        ax.set_title(title); ax.legend(); plt.tight_layout()
        plt.savefig(f"figures/{fn}", dpi=130)

if __name__ == "__main__":
    main()


def averaging_figure():
    """v3: paired gain vs frozen (validation) for Claude arms and fixed-rule averaging diagnostics."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    an = json.load(open("results/analysis.json"))
    rows = [("claude_agent", an["paired_vs_claude"]["frozen_agent"])]
    rows += [(a, v["paired_vs_frozen"]) for a, v in sorted(an.get("diagnostics", {}).items())]
    names = [r[0] for r in rows]; m = [r[1]["mean_pp"] for r in rows]
    err = [[r[1]["mean_pp"] - r[1]["ci95"][0] for r in rows], [r[1]["ci95"][1] - r[1]["mean_pp"] for r in rows]]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.barh(names, m, xerr=err, color=["#4C78A8"] + ["#9D9D9D"] * (len(rows) - 1)); ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("minus frozen_agent, val acc (pp), mean ± 95% CI, 10 paired seeds")
    ax.set_title("In-run averaging: Claude's decisions vs fixed averaging rules")
    plt.tight_layout(); plt.savefig("figures/averaging_tool_vs_decision.png", dpi=130)


if __name__ == "__main__":
    averaging_figure()
