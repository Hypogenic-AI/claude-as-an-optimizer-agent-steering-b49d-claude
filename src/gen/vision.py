"""Generalization study, vision tasks (CIFAR-100, SVHN) with the FROZEN v9 agent and the CIFAR-10 protocol.

Usage (all inside Slurm jobs):
  python src/gen/vision.py tune  TASK FAMILY full|short   # LR sweep (tuning seed 1000, validation) at the full / half budget
  python src/gen/vision.py tune_merge TASK                # -> tuned.json (full budget, 4 families) + transferred start (short AdamW)
  python src/gen/vision.py pilot TASK IDX[,IDX]           # pilot-v2 grid (11 configs) x tuning seeds 1000-1002, validation
  python src/gen/vision.py pilot_merge TASK
  python src/gen/vision.py seed  TASK SEED ARM[,ARM]      # paired evaluation seed
  python src/gen/vision.py score TASK                     # FINAL scoring on the test split (only use of test data)

Protocol = CIFAR-10 v9 protocol (see REPORT.md, 'Generalization study'):
  * statics tuned at the FULL budget (same LR grids, tuning seed 1000, default wd, warmup + linear decay);
  * the controller arms start from the 'recipe transferred from a shorter budget': AdamW at the LR that was best in the
    same sweep at HALF the budget (CIFAR-10: 15 vs 30 epochs);
  * the offline pilot table shown to Claude is pilot v2 re-run on the task: same 11 configs, tuning seeds 1000-1002,
    trajectory transferred start -> ONE compound action at 5% = base_lr <full-budget tuned AdamW LR> + setting;
  * decisions at 5/15/30/45/60/75/90% + final, race tool, memory, probes, compute accounting all unchanged.
"""
import json, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taskcommon import SRC, patch_prompt, dump  # noqa: E402
import vision_model as VM  # noqa: E402

TASKS = {
    "cifar100": dict(name="CIFAR-100", data="datasets/cifar100", num_classes=100, flip=True, n_train=45000, epochs=30,
                     mean=(0.5071, 0.4865, 0.4409), std=(0.2673, 0.2564, 0.2762)),
    # SVHN cropped digits: 73,257 train images -> 5,000 val + 68,000 train (257 unused so 1 epoch is a multiple of the
    # batch); 20 epochs = 1,360,000 examples (~ the CIFAR budget of 1,350,000); no horizontal flips for digits.
    "svhn": dict(name="SVHN (cropped house-number digits)", data="datasets/svhn", num_classes=10, flip=False, n_train=68000,
                 epochs=20, mean=(0.4377, 0.4438, 0.4728), std=(0.1980, 0.2010, 0.1970)),
}
GRID_EXT_MAX = 2      # optimum on a grid edge -> extend that edge (x2 / x0.5) up to 2 times (CIFAR-10 v4: 1 time)


def setup(task):
    """Patch the frozen harness (task adapter only) and import the frozen run_arms. Returns (H, R, T, odir)."""
    T = dict(TASKS[task]); T["task"] = task
    VM.configure(T["num_classes"], T["mean"], T["std"], T["flip"])
    import harness as H
    H.build_model, H.preprocess, H.predict_logits = VM.build_model, VM.preprocess, VM.predict_logits
    H.N_VAL, H.EPOCH = 5000, T["n_train"]
    H.BUDGET = T["epochs"] * H.EPOCH
    H.WARMUP = (H.EPOCH // 2) // H.BS * H.BS                 # 'half epoch warmup' (CIFAR: 45 steps of 500 = 22,500)
    H.RACE_DISCARD_CAP = H.BUDGET // 10
    H.Trainer.__init__.__defaults__ = (H.BUDGET,)
    T["short_budget"] = H.BUDGET // 2
    T["budget"] = H.BUDGET

    def load_data():
        d = torch.load(f"{T['data']}/train.pt")
        g = torch.Generator().manual_seed(12345)             # fixed train/val split, as CIFAR-10
        perm = torch.randperm(len(d["labels"]), generator=g)
        tr, va = perm[H.N_VAL:H.N_VAL + H.EPOCH], perm[:H.N_VAL]
        imgs, labs = d["images"], d["labels"]
        return dict(train_x=VM.preprocess(imgs[tr].to(H.DEV)), train_y=labs[tr].to(H.DEV),
                    val_u8=imgs[va].to(H.DEV), val_y=labs[va].to(H.DEV),
                    trsub_u8=imgs[tr[:H.N_TRSUB]].to(H.DEV), trsub_y=labs[tr[:H.N_TRSUB]].to(H.DEV))
    H.load_data = load_data

    if not T["flip"]:
        def augment(x, gen):
            """translate up to 2px (reflect pad) only; the flip draw is still consumed (same RNG stream layout)."""
            n = len(x)
            torch.rand(n, device=x.device, generator=gen)
            xp = F.pad(x, (2, 2, 2, 2), mode="reflect")
            sx = torch.randint(0, 5, (n,), device=x.device, generator=gen)
            sy = torch.randint(0, 5, (n,), device=x.device, generator=gen)
            out = torch.empty_like(x)
            for i in range(5):
                for j in range(5):
                    m = (sy == i) & (sx == j)
                    if m.any():
                        out[m] = xp[m, :, i:i + 32, j:j + 32]
            return out
        H.augment = augment

    import run_arms as R          # computes SYSTEM_T / EPOCHS from the patched harness constants
    odir = f"results/generalization/{task}"
    R.OUT = odir
    R.REG_PILOT = R.REG_PILOT_V2 = f"{odir}/tuning/reg_pilot_v2.json"
    R._PILOT_CACHE.clear()
    short_ep = T["epochs"] // 2
    R.PROV_TRANSFERRED = (f"the current recipe is the best LR from a {short_ep}-epoch sweep, reused at this {R.EPOCHS}-epoch "
                          f"budget; the static table below was tuned at this {R.EPOCHS}-epoch budget")
    st = f"{odir}/tuning/transferred_start.json"
    if os.path.exists(st):
        s = json.load(open(st))
        R.START_TRANSFERRED = dict(family=s["family"], lr=s["lr"], wd=s["wd"])
        R.PILOT_LR = s["pilot_base_lr"]
    steps = H.EPOCH // H.BS
    subs = [("inside a live CIFAR-10 training run", f"inside a live {T['name']} training run"),
            ("(90, 180 or 270 steps per branch)", f"({steps}, {2 * steps} or {3 * steps} steps per branch)")]
    rsubs = []
    if not T["flip"]:
        subs += [("applied after the flip/translate augmentation", "applied after the translate augmentation"),
                 ("identity, horizontal flip, and a 1-pixel-shifted copy of each)",
                  "identity and three 1-pixel-shifted copies; no flips for digits)")]
        rsubs += [("(~2M params, BatchNorm, flip+translate aug)",
                   f"(~2M params, BatchNorm, translate-only aug, no flips for digits; {T['num_classes']}-way output layer)")]
    else:
        rsubs += [("(~2M params, BatchNorm, flip+translate aug)",
                   f"(~2M params, BatchNorm, flip+translate aug; {T['num_classes']}-way output layer)")]
    T["prompt_diff"] = patch_prompt(R, subs, rsubs, R.PROV_TRANSFERRED)
    return H, R, T, odir


def sweep(H, R, data, fam, budget):
    grid = list(R.GRID[fam])
    res = []

    def one(lr, ext=False):
        t0 = time.time()
        tr = H.Trainer(data, 1000, fam, lr, H.DEFAULT_WD[fam], budget=budget)
        tr.train_until(budget)
        ev = H.evaluate(tr.model, data)
        res.append(dict(lr=lr, val_acc=ev["val_acc"], val_loss=ev["val_loss"], secs=round(time.time() - t0, 1), extended=ext))
        print(fam, budget, lr, ev, f"{time.time() - t0:.1f}s", "(edge ext)" if ext else "", flush=True)
    for lr in grid:
        one(lr)
    for _ in range(GRID_EXT_MAX):
        lrs = sorted(r["lr"] for r in res)
        b = max(res, key=lambda r: r["val_acc"])["lr"]
        if b == lrs[-1]:
            one(lrs[-1] * 2, True)
        elif b == lrs[0]:
            one(lrs[0] / 2, True)
        else:
            break
    return res


def main():
    mode, task = sys.argv[1], sys.argv[2]
    H, R, T, odir = setup(task)
    tdir = f"{odir}/tuning"
    if mode == "tune":
        fam, kind = sys.argv[3], sys.argv[4]
        data = H.load_data()
        b = T["budget"] if kind == "full" else T["short_budget"]
        dump(dict(family=fam, budget=b, kind=kind, sweep=sweep(H, R, data, fam, b)), f"{tdir}/sweep_{fam}_{kind}.json")
        return
    if mode == "tune_merge":
        tuned = {}
        for f in H.FAMILIES:
            sw = json.load(open(f"{tdir}/sweep_{f}_full.json"))["sweep"]
            b = max(sw, key=lambda r: r["val_acc"])
            tuned[f] = dict(lr=b["lr"], val_acc=b["val_acc"], sweep=sw)
        dump(tuned, f"{tdir}/tuned.json")
        sh = json.load(open(f"{tdir}/sweep_adamw_short.json"))["sweep"]
        bs = max(sh, key=lambda r: r["val_acc"])
        dump(dict(family="adamw", lr=bs["lr"], wd=H.DEFAULT_WD["adamw"], short_budget=T["short_budget"], budget=T["budget"],
                  short_sweep_val_acc=bs["val_acc"], pilot_base_lr=tuned["adamw"]["lr"],
                  note="transferred start = AdamW at the best LR of the half-budget sweep (CIFAR-10: 15-epoch LR reused at 30); "
                       "pilot LR repair = full-budget tuned AdamW LR (CIFAR-10: 8e-3)"), f"{tdir}/transferred_start.json")
        dump(dict(task=task, budget=T["budget"], short_budget=T["short_budget"], epoch=H.EPOCH, tuning_seed=1000,
                  grids=R.GRID, grid_ext_max=GRID_EXT_MAX, prompt_diff=T["prompt_diff"]), f"{tdir}/meta.json")
        print(json.dumps({f: (v["lr"], v["val_acc"]) for f, v in tuned.items()}), "short adamw", bs["lr"], bs["val_acc"])
        return
    if mode in ("pilot", "pilot_merge"):
        pdir = f"{tdir}/reg_pilot_v2_parts"
        os.makedirs(pdir, exist_ok=True)
        if mode == "pilot":
            data = H.load_data()
            for i in [int(x) for x in sys.argv[3].split(",")]:
                cfg = R.PILOT_GRID_V2[i]
                for sd in R.PILOT_SEEDS:
                    t0 = time.time()
                    tr, _ = R.run_controlled(data, sd, dict(R.START_TRANSFERRED), R.make_scripted_policy(R.pilot_actions(cfg)))
                    ev = H.evaluate(tr.model, data); te = H.evaluate_train_subset(tr.model, data)
                    assert tr.compute <= H.BUDGET
                    rec = dict(idx=i, seed=sd, **cfg, actions={str(k): v for k, v in R.pilot_actions(cfg).items()},
                               val_acc=round(ev["val_acc"], 4), val_loss=round(ev["val_loss"], 4),
                               train_subset_acc=round(te["train_eval_acc"], 4), train_subset_loss=round(te["train_eval_loss"], 4),
                               final_acc_gap=round(te["train_eval_acc"] - ev["val_acc"], 4),
                               final_loss_gap=round(ev["val_loss"] - te["train_eval_loss"], 4),
                               compute_used=int(tr.compute), events=tr.events, secs=round(time.time() - t0, 1))
                    dump(rec, f"{pdir}/cfg{i}_seed{sd}.json")
                    print(json.dumps({k: rec[k] for k in ("idx", "seed", "cutout", "label_smoothing", "wd", "val_acc", "secs")}), flush=True)
        ok = R.merge_pilot_v2(pdir)
        if mode == "pilot_merge" and not ok:
            raise SystemExit("pilot parts incomplete")
        return
    if mode == "seed":
        seed, arms = int(sys.argv[3]), sys.argv[4].split(",")
        data = H.load_data()
        tuned = json.load(open(f"{tdir}/tuned.json"))
        start = dict(R.START_TRANSFERRED)
        for f in H.FAMILIES:
            if f"static_{f}" in arms:
                R.save(R.run_static(data, seed, f, tuned[f]["lr"]), f"static_{f}", seed, out=odir)
        if "frozen_agent" in arms:
            tr, _ = R.run_controlled(data, seed, start, R.frozen_policy); R.save(tr, "frozen_agent", seed, out=odir)
        if "rule_based" in arms:
            tr, _ = R.run_controlled(data, seed, start, R.make_rule_policy()); R.save(tr, "rule_based", seed, out=odir)
        if "random_controller" in arms:
            tr, _ = R.run_controlled(data, seed, start, R.make_random_policy(seed, tuned)); R.save(tr, "random_controller", seed, out=odir)
        if "scripted_pilot_best" in arms:      # unscored diagnostic: transferred start + the pilot argmax applied at 5%
            pb = R.pilot_best_cfg(R.REG_PILOT_V2)
            tr, _ = R.run_controlled(data, seed, start, R.make_scripted_policy(R.pilot_actions(pb)))
            R.save(tr, "scripted_pilot_best", seed, dict(pilot_cfg=pb), out=odir)
        if "claude_agent" in arms:
            os.makedirs(f"{odir}/agent_logs", exist_ok=True)
            lp = f"{odir}/agent_logs/claude_agent_seed{seed}.jsonl"
            t0 = time.time()
            tr, logs = R.run_controlled(data, seed, start, R.make_claude_policy(tuned, f"{task} claude_agent s{seed}",
                                                                                prov=R.PROV_TRANSFERRED), True, lp)
            R.save(tr, "claude_agent", seed, dict(decision_log=lp, wall_s=round(time.time() - t0, 1)), out=odir)
        return
    if mode == "score":
        # FINAL scoring: the only place the test split is read. Every arm through the same predict_logits.
        d = torch.load(f"{T['data']}/test.pt")
        x, y = d["images"].to(H.DEV), d["labels"].to(H.DEV)
        out = {}
        for fn in sorted(os.listdir(f"{odir}/ckpt")):
            m = VM.build_model().to(H.DEV)
            m.load_state_dict(torch.load(f"{odir}/ckpt/{fn}", map_location=H.DEV))
            m.eval()
            with torch.no_grad():
                lg = torch.cat([VM.predict_logits(m, xb) for xb in x.split(1000)])
            out[fn[:-3]] = dict(test_acc=(lg.argmax(1) == y).float().mean().item(), n_test=len(y))
            print(fn, out[fn[:-3]], flush=True)
        dump(out, f"{odir}/test_scores.json")
        return
    raise SystemExit(mode)


if __name__ == "__main__":
    main()
