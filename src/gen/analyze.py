"""Generalization study analysis (reads only files the Slurm jobs wrote; no training / evaluation here).

Per task: mean test score per arm; paired claude_agent gains over the best tuned static arm (oracle = highest mean test
score, the CIFAR-10 scorer's conservative definition; the validation-chosen static is reported too) and over frozen_agent,
with t-based 95% CIs and per-seed values; non-default action fraction and action-type counts; per-tool usage rates;
Claude tokens and wall-clock. Writes results/generalization/summary.json and summary.md (+ figure).
"""
import glob, json, os, sys
import numpy as np
from scipy import stats

G = "results/generalization"
STATIC = {"cifar100": ["static_adamw", "static_sgd_momentum", "static_lion", "static_muon"],
          "svhn": ["static_adamw", "static_sgd_momentum", "static_lion", "static_muon"],
          "gsm8k": ["static_adamw", "static_lion"], "arith": ["static_adamw", "static_lion"]}
ARMS = {t: ["claude_agent", "frozen_agent", *STATIC[t], "rule_based", "random_controller", "scripted_pilot_best"] for t in STATIC}
NAMES = {"cifar10": "CIFAR-10 (main study, v9)", "cifar100": "CIFAR-100", "svhn": "SVHN", "gsm8k": "GSM8K SFT (Qwen2.5-0.5B base)",
         "arith": "4x4-digit multiplication SFT (Qwen2.5-0.5B base)"}
METRIC = {"cifar10": "test acc", "cifar100": "test acc", "svhn": "test acc", "gsm8k": "test exact match", "arith": "test exact match"}


def scores(task):
    """{arm: {seed: test score}}, {arm: {seed: val score}}"""
    te, va = {}, {}
    ts = json.load(open(f"{G}/{task}/test_scores.json")) if task not in ("gsm8k", "arith") and os.path.exists(f"{G}/{task}/test_scores.json") else {}
    for f in glob.glob(f"{G}/{task}/runs/*.json"):
        r = json.load(open(f))
        a, s = r["arm"], r["seed"]
        va.setdefault(a, {})[s] = r["val_acc"]
        v = r.get("test_em") if task in ("gsm8k", "arith") else ts.get(f"{a}_seed{s}", {}).get("test_acc")
        if v is not None:
            te.setdefault(a, {})[s] = v
    return te, va


def paired(x, y):
    seeds = sorted(set(x) & set(y))
    d = np.array([100 * (x[s] - y[s]) for s in seeds])
    if len(d) < 2:
        return None
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    h = stats.t.ppf(0.975, len(d) - 1) * se
    return dict(mean_pp=round(float(m), 3), ci95_pp=[round(float(m - h), 3), round(float(m + h), 3)], n=len(d),
                wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                p=float(stats.ttest_1samp(d, 0).pvalue) if d.std() > 0 else 1.0,
                per_seed_pp={str(s): round(float(v), 3) for s, v in zip(seeds, d)})


def agent_stats(pattern, runs_dir=None):
    files = sorted(glob.glob(pattern))
    rows = [(f, json.loads(l)) for f in files for l in open(f)]
    if not rows:
        return None
    acts, ptypes, dec_with = {}, {}, {}
    for _, r in rows:
        t = r["action"].get("type"); acts[t] = acts.get(t, 0) + 1
        seen = set()
        for pr in r.get("probes", []):
            pt = pr.get("type", "error")
            if "error" in pr:
                pt += "(refused)"
            ptypes[pt] = ptypes.get(pt, 0) + 1; seen.add(pt)
        for pt in seen:
            dec_with[pt] = dec_with.get(pt, 0) + 1
    mid = [r for _, r in rows if r["action"].get("type") is not None and "final" not in r["action"]]
    n = len(rows)
    per = {}
    for f, r in rows:
        p = per.setdefault(f, dict(tokens=0, latency_s=0.0, calls=0, nondefault=0, probes=0))
        p["tokens"] += r["tokens"]; p["latency_s"] += r["latency_s"]; p["calls"] += 1 + r["prompt"].count("=====ROUND=====")
        p["nondefault"] += (not r["is_default"]); p["probes"] += len(r.get("probes", []))
    empty = sum("<<empty or failed claude response>>" in r["response"] for _, r in rows)
    pr = list(per.values())
    wall = []
    if runs_dir:
        for f in files:
            s = int(f.split("seed")[-1].split(".")[0])
            j = f"{runs_dir}/claude_agent_seed{s}.json"
            if os.path.exists(j):
                rj = json.load(open(j)); wall.append(rj.get("wall_s", rj.get("wall_s_train")))
    mean = lambda k: round(float(np.mean([p[k] for p in pr])), 2)
    return dict(n_runs=len(files), n_decisions=n, nondefault_fraction=round(float(np.mean([not r["is_default"] for _, r in rows])), 3),
                action_type_counts=acts, probe_type_counts=ptypes,
                tool_usage_rate_per_decision={k: round(v / n, 3) for k, v in dec_with.items()},
                runs_with_any_probe=sum(p["probes"] > 0 for p in pr),
                race_adoptions=acts.get("adopt_race", 0),
                race_available_decisions=sum("race available at this decision: yes" in r["prompt"] for _, r in rows),
                empty_or_failed_responses=empty,
                tokens_per_run=mean("tokens"), tokens_total=int(sum(p["tokens"] for p in pr)),
                claude_latency_s_per_run=mean("latency_s"), claude_calls_per_run=mean("calls"),
                run_wall_s_mean=round(float(np.mean([w for w in wall if w])), 1) if any(wall) else None)


def task_block(task):
    te, va = scores(task)
    if "claude_agent" not in te:
        return None
    seeds = sorted(te["claude_agent"])
    means = {a: dict(test_mean=round(float(np.mean(list(te[a].values()))), 5), test_sd=round(float(np.std(list(te[a].values()), ddof=1)), 5)
                     if len(te[a]) > 1 else None, n=len(te[a]),
                     val_mean=round(float(np.mean(list(va[a].values()))), 5) if a in va and min(va[a].values()) >= 0 else None)
             for a in ARMS[task] if a in te}
    st = [a for a in STATIC[task] if a in te]
    best = max(st, key=lambda a: means[a]["test_mean"])
    tuned = json.load(open(f"{G}/{task}/tuning/tuned.json"))
    best_val = "static_" + max(tuned, key=lambda f: tuned[f]["val_acc"])
    out = dict(task=task, metric=METRIC[task], seeds=seeds, arms=means, best_static_oracle=best, best_static_by_val=best_val,
               gain_vs_best_static=paired(te["claude_agent"], te[best]),
               gain_vs_best_static_by_val=paired(te["claude_agent"], te[best_val]) if best_val in te else None,
               gain_vs_frozen=paired(te["claude_agent"], te["frozen_agent"]),
               frozen_vs_best_static=paired(te["frozen_agent"], te[best]),
               gain_vs_scripted_pilot_best=paired(te["claude_agent"], te["scripted_pilot_best"]) if "scripted_pilot_best" in te else None,
               gain_vs_rule=paired(te["claude_agent"], te["rule_based"]) if "rule_based" in te else None,
               tuned=json.load(open(f"{G}/{task}/tuning/tuned.json")),
               transferred_start=json.load(open(f"{G}/{task}/tuning/transferred_start.json")),
               pilot_argmax=pilot_argmax(task),
               agent=agent_stats(f"{G}/{task}/agent_logs/claude_agent_seed*.jsonl", f"{G}/{task}/runs"))
    for t in ("tuned",):
        for f in out[t].values():
            f.pop("sweep", None)
    if os.path.exists(f"{G}/{task}/base_model.json"):
        b = json.load(open(f"{G}/{task}/base_model.json"))
        out["starting_model"] = dict(val_em=b["val_em"], test_em=b["test_em"])
    return out


def pilot_argmax(task):
    p = f"{G}/{task}/tuning/reg_pilot_v2.json"
    if not os.path.exists(p):
        return None
    c = max(json.load(open(p))["configs"], key=lambda c: c["val_acc_mean"])
    return {k: c[k] for k in ("cutout", "label_smoothing", "wd", "from_frac", "val_acc_mean", "val_acc_sd")}


def cifar10_block():
    """Main-study row from the scorer's own output (scoring/results.json) + the v9 agent logs (unchanged)."""
    m = json.load(open("scoring/results.json"))["eval_meta"]
    acc = {}
    for r in m["runs"]:
        if r.get("status") == "ok":
            acc.setdefault(r["arm"], {})[r["seed"]] = r["test_acc"]
    best = m["best_static_arm"]
    return dict(task="cifar10", metric="test acc", seeds=m["paired_seeds"],
                arms={a: dict(test_mean=round(float(np.mean(list(v.values()))), 5), n=len(v)) for a, v in acc.items()},
                best_static_oracle=best, gain_vs_best_static=paired(acc["claude_agent"], acc[best]),
                gain_vs_frozen=paired(acc["claude_agent"], acc["frozen_agent"]),
                frozen_vs_best_static=paired(acc["frozen_agent"], acc[best]),
                gain_vs_rule=paired(acc["claude_agent"], acc["rule_based"]),
                agent=agent_stats("results/agent_logs/claude_agent_seed*.jsonl"))


def fmt_ci(p):
    return "n/a" if not p else f"{p['mean_pp']:+.2f} [{p['ci95_pp'][0]:+.2f}, {p['ci95_pp'][1]:+.2f}] ({p['wins']}/{p['ties']}/{p['losses']})"


def markdown(S):
    L = ["| task | metric | seeds | claude_agent | frozen_agent | best static (oracle) | claude - best static, pp [95% CI] (W/T/L) | "
         "claude - frozen, pp [95% CI] (W/T/L) | non-default frac | tokens / run | Claude s / run |", "|" + "---|" * 11]
    for t, b in S.items():
        if not b:
            continue
        a, ag = b["arms"], b["agent"] or {}
        bs = b["best_static_oracle"]
        L.append(f"| {NAMES[t]} | {b['metric']} | {len(b['seeds'])} | {100 * a['claude_agent']['test_mean']:.2f} | "
                 f"{100 * a['frozen_agent']['test_mean']:.2f} | {bs.replace('static_', '')} {100 * a[bs]['test_mean']:.2f} | "
                 f"{fmt_ci(b['gain_vs_best_static'])} | {fmt_ci(b['gain_vs_frozen'])} | {ag.get('nondefault_fraction')} | "
                 f"{ag.get('tokens_per_run', 0):,.0f} | {ag.get('claude_latency_s_per_run')} |")
    L.append("")
    for t, b in S.items():
        if not b:
            continue
        L += [f"### {NAMES[t]}", "", "| arm | mean test | sd | n | mean val |", "|---|---|---|---|---|"]
        for arm, v in b["arms"].items():
            L.append(f"| {arm} | {100 * v['test_mean']:.2f} | {'' if v.get('test_sd') is None else f'{100 * v['test_sd']:.2f}'} | {v['n']} | "
                     f"{'' if v.get('val_mean') is None else f'{100 * v['val_mean']:.2f}'} |")
        for k in ("gain_vs_best_static", "gain_vs_best_static_by_val", "gain_vs_frozen", "frozen_vs_best_static",
                  "gain_vs_scripted_pilot_best", "gain_vs_rule"):
            if b.get(k):
                L.append(f"- {k}: {fmt_ci(b[k])}; per seed {b[k]['per_seed_pp']}")
        ag = b["agent"] or {}
        L.append(f"- agent: {json.dumps({k: ag.get(k) for k in ('n_runs', 'n_decisions', 'nondefault_fraction', 'action_type_counts', 'probe_type_counts', 'tool_usage_rate_per_decision', 'race_available_decisions', 'race_adoptions', 'empty_or_failed_responses', 'tokens_per_run', 'claude_latency_s_per_run', 'claude_calls_per_run', 'run_wall_s_mean')})}")
        if b.get("starting_model"):
            L.append(f"- starting model (untouched base, same prompt/decoding): {b['starting_model']}")
        L.append("")
    return "\n".join(L)


def figure(S):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ts = [t for t in S if S[t]]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, (k, lab) in enumerate([("gain_vs_frozen", "claude_agent - frozen_agent"), ("gain_vs_best_static", "claude_agent - best static (oracle)")]):
        for j, t in enumerate(ts):
            p = S[t][k]
            if not p:
                continue
            v = list(p["per_seed_pp"].values())
            ax[i].scatter(np.full(len(v), j) + np.linspace(-0.12, 0.12, len(v)), v, s=12, color="#9aa5b1", zorder=2)
            ax[i].errorbar(j, p["mean_pp"], yerr=[[p["mean_pp"] - p["ci95_pp"][0]], [p["ci95_pp"][1] - p["mean_pp"]]], fmt="o",
                           color="#1f4e79", capsize=4, zorder=3)
        ax[i].axhline(0, color="k", lw=0.8)
        ax[i].set_xticks(range(len(ts))); ax[i].set_xticklabels([{"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "svhn": "SVHN", "gsm8k": "GSM8K SFT", "arith": "4x4 mult SFT"}[t] for t in ts], fontsize=8)
        ax[i].set_ylabel("paired gain, pp (test)"); ax[i].set_title(lab, fontsize=10)
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/generalization_gains.png", dpi=150)


def main():
    S = {"cifar10": cifar10_block()}
    for t in ("cifar100", "svhn", "gsm8k", "arith"):
        try:
            S[t] = task_block(t)
        except FileNotFoundError as e:
            print("skip", t, e); S[t] = None
    json.dump(S, open(f"{G}/summary.json", "w"), indent=1)
    md = markdown(S)
    open(f"{G}/summary.md", "w").write(md)
    figure(S)
    print(md)


if __name__ == "__main__":
    main()
