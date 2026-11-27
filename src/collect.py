"""Build results/cifar10_runs.json (scorer manifest) and a validation-split analysis (results/analysis.json, figures/).

Only the 5k validation split carved from the training set is used here; the CIFAR-10 test split is never read.
"""
import glob, json, os, sys
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import harness as H
from run_arms import CLAUDE_MODEL

ARM_ORDER = ["claude_agent", "frozen_agent", "static_adamw", "static_sgd_momentum", "static_lion", "static_muon",
             "rule_based", "random_controller", "best_val_checkpoint", "claude_agent_no_ckpt"]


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
                total_probe_compute=int(sum(r["probe_compute"] for r in rows)))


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
                paired_vs_static_muon=paired(arm, "static_muon", tmp, [s for s in ss if ("static_muon", s) in runs]),
                bn_averaged_minus_final_pp=dict(mean=round(float(np.mean(bias)), 3), max_abs=round(float(np.max(np.abs(bias))), 3)) if bias else None,
                compute_used_max=max(dg[(arm, s)]["compute_used"] for s in ss))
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
    ax[0].set_ylim(0.6, 0.94); ax[0].set_title(f"Main-line validation curves (seed {s0})"); ax[0].legend(fontsize=7)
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
