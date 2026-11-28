"""Segmented, compute-accounted CIFAR-10 training harness with controllable optimizer state.

Compute unit = training examples processed with forward+backward (probes, discarded branches and
BN recomputation forward passes are all charged). Validation evaluation is not charged (same for all arms).
"""
import copy, json, math, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from cifar_model import build_model, preprocess, predict_logits

DEV = "cuda"
BS = 500
N_VAL = 5000
EPOCH = 50000 - N_VAL                # 45k training examples
BUDGET = 30 * EPOCH                  # v4: 1,350,000 examples per run (v1-v3: 15 epochs = 675,000)
DECISION_FRACS = [0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]   # v5: 7 mid-run decision points + final (v2-v4: 6, v1: 4)
WARMUP = 45 * BS                     # half epoch warmup (examples)
BN_RECOMPUTE = 5000                  # examples charged for BN-stat recomputation
AVG_DECAY_RANGE = (0.9, 0.999)       # v3: allowed EMA decay range for the in-run running average
CUTOUT_SIZES = (0, 4, 8, 12, 16)    # v6: allowed square-cutout sizes (px) for set_regularization
LS_RANGE = (0.0, 0.3)                # v6: allowed label-smoothing range
DEFAULT_LS = 0.2                     # v1-v5 hard-coded label smoothing (unchanged default)
N_TRSUB = 5000                       # v6: fixed non-augmented train subset for the free generalisation-gap readout
FAMILIES = ["adamw", "sgd_momentum", "lion", "muon"]
# v9: charged, paired, multi-epoch branch race with keep-best adoption (Trainer.race / apply 'adopt_race')
RACE_EPOCHS = (1, 2, 3)              # allowed race horizons H (epochs of 45k examples = 90 steps each)
RACE_MAX_CANDIDATES = 2
RACE_MAX_PER_RUN = 2
RACE_DISCARD_CAP = BUDGET // 10      # 135,000: discarded race compute per run (T2 "exploration budget")
RACE_DECISIONS = (1, 2, 3, 4, 5)     # allowed decision indices (DECISION_FRACS 15% .. 75%)
RACE_ACTION_TYPES = ("set_regularization", "set_wd", "set_lr")
DEFAULT_WD = {"adamw": 0.05, "sgd_momentum": 5e-4, "lion": 0.5, "muon": 0.0}


# ----------------------------------------------------------------- data
def load_data():
    d = torch.load("datasets/cifar10_airbench/train.pt")
    g = torch.Generator().manual_seed(12345)  # fixed train/val split (same for all seeds/arms)
    perm = torch.randperm(50000, generator=g)
    tr, va = perm[N_VAL:], perm[:N_VAL]
    imgs, labs = d["images"], d["labels"]
    data = dict(train_x=preprocess(imgs[tr].to(DEV)), train_y=labs[tr].to(DEV),
                val_u8=imgs[va].to(DEV), val_y=labs[va].to(DEV),
                # v6: first 5k of the 45k training images (fixed by the split seed), raw uint8, for the gap readout only
                trsub_u8=imgs[tr[:N_TRSUB]].to(DEV), trsub_y=labs[tr[:N_TRSUB]].to(DEV))
    return data


def augment(x, gen):
    """random horizontal flip + random translate up to 2px (reflect pad)."""
    n = len(x)
    flip = (torch.rand(n, device=x.device, generator=gen) < 0.5).view(-1, 1, 1, 1)
    x = torch.where(flip, x.flip(-1), x)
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


def cutout(x, size, gen):
    """v6: square cutout (DeVries & Taylor 2017), one square per image, centre uniform over the image, clipped at the
    border. Applied to the NORMALISED batch after flip/translate and zero-filled, i.e. filled with the per-channel dataset
    mean pixel. Draws only from `gen` (a generator separate from the data-order/flip/translate stream); size 0 = no-op
    without touching any generator."""
    if not size:
        return x
    n, _, h, w = x.shape
    cy = torch.randint(0, h, (n, 1, 1), device=x.device, generator=gen)
    cx = torch.randint(0, w, (n, 1, 1), device=x.device, generator=gen)
    ys = torch.arange(h, device=x.device).view(1, h, 1)
    xs = torch.arange(w, device=x.device).view(1, 1, w)
    lo = size // 2
    m = (ys >= cy - lo) & (ys < cy - lo + size) & (xs >= cx - lo) & (xs < cx - lo + size)
    return x.masked_fill(m.unsqueeze(1), 0.0)


def cutout_gen(seed):
    """v6: cutout RNG for a run, derived from (seed, 777) and independent of every other stream."""
    return torch.Generator(device=DEV).manual_seed(int(seed) * 100003 + 777)


class Stream:
    """Deterministic batch stream (data order + augmentation) driven by its own generator."""

    def __init__(self, data, seed):
        self.data, self.gen = data, torch.Generator(device=DEV).manual_seed(seed)
        self.perm, self.pos = None, EPOCH

    def next(self):
        if self.pos + BS > EPOCH:
            self.perm = torch.randperm(EPOCH, device=DEV, generator=self.gen)
            self.pos = 0
        idx = self.perm[self.pos:self.pos + BS]
        self.pos += BS
        return augment(self.data["train_x"][idx], self.gen), self.data["train_y"][idx]


# ----------------------------------------------------------------- optimizers
def zeropower_ns5(G, steps=5, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (X.norm() + eps)
    tr = G.size(0) > G.size(1)
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    if tr:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon (Jordan et al.) for conv filters: Nesterov momentum + Newton-Schulz orthogonalisation."""

    def __init__(self, params, lr=0.1, momentum=0.9, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g_ in self.param_groups:
            for p in g_["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p.grad)
                buf = st["buf"].mul_(g_["momentum"]).add_(p.grad)
                g = p.grad.add(buf, alpha=g_["momentum"])
                upd = zeropower_ns5(g.reshape(len(g), -1)).view(g.shape)
                scale = max(1.0, p.size(0) / p[0].numel()) ** 0.5
                if g_["weight_decay"]:
                    p.mul_(1 - g_["lr"] * g_["weight_decay"])
                p.add_(upd, alpha=-g_["lr"] * scale)


class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g_ in self.param_groups:
            b1, b2 = g_["betas"]
            for p in g_["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                p.mul_(1 - g_["lr"] * g_["weight_decay"])
                p.add_((m * b1 + p.grad * (1 - b1)).sign_(), alpha=-g_["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


def make_opts(family, model, lr, wd):
    """Return list of (optimizer, lr_multiplier). lr is the family's 'main' learning rate."""
    params = [p for p in model.parameters() if p.requires_grad]
    if family == "adamw":
        return [(torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.99)), 1.0)]
    if family == "sgd_momentum":
        return [(torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=wd), 1.0)]
    if family == "lion":
        return [(Lion(params, lr=lr, weight_decay=wd), 1.0)]
    if family == "muon":
        filt = [p for p in params if p.ndim == 4]
        rest = [p for p in params if p.ndim != 4]
        return [(Muon(filt, lr=lr, momentum=0.9, weight_decay=wd), 1.0),
                (torch.optim.AdamW(rest, lr=lr * 0.02, weight_decay=0.05, betas=(0.9, 0.99)), 0.02)]
    raise ValueError(family)


# ----------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, data):
    """Validation eval through the SAME predictor the scorer uses (v4: 6-view TTA in cifar_model.predict_logits)."""
    model.eval()
    logits = torch.cat([predict_logits(model, x) for x in data["val_u8"].split(1000)])
    y = data["val_y"]
    model.train()
    return dict(val_acc=(logits.argmax(1) == y).float().mean().item(),
                val_loss=F.cross_entropy(logits, y).item())


@torch.no_grad()
def evaluate_train_subset(model, data):
    """v6 (free, not charged): accuracy / plain cross-entropy on a FIXED 5k subset of the 45k training images, without
    augmentation, through the same 4-view predictor as validation -> generalisation-gap readout."""
    model.eval()
    logits = torch.cat([predict_logits(model, x) for x in data["trsub_u8"].split(1000)])
    y = data["trsub_y"]
    model.train()
    return dict(train_eval_acc=(logits.argmax(1) == y).float().mean().item(),
                train_eval_loss=F.cross_entropy(logits, y).item())


LAYERS = ["whiten", "block1.conv1", "block1.conv2", "block2.conv1", "block2.conv2",
          "block3.conv1", "block3.conv2", "norm(biases)", "head"]


def layer_of(name):
    if "norm" in name:
        return "norm(biases)"
    for l in LAYERS:
        if name.startswith(l):
            return l
    return "other"


def snap_cutout(v):
    """v6: nearest allowed cutout size."""
    v = float(v)
    return min(CUTOUT_SIZES, key=lambda c: abs(c - v))


def clip_ls(v):
    return round(min(LS_RANGE[1], max(LS_RANGE[0], float(v))), 4)


# ----------------------------------------------------------------- trainer
class Trainer:
    """Holds model + optimizer + schedule; trains in segments; supports checkpoints/rollback/average/probes."""

    def __init__(self, data, seed, family, lr, wd, budget=BUDGET):
        self.data, self.seed, self.budget = data, seed, budget
        torch.manual_seed(seed)
        self.model = build_model().to(DEV)
        self.model.init_whiten(data["train_x"][:5000])
        self.stream = Stream(data, seed)
        self.compute = 0
        self.family, self.wd = family, wd
        self.opts = make_opts(family, self.model, lr, wd)
        # schedule: lr(t) = lr0 * shape((t - t0)/(t_end - t0)); warmup handled separately
        self.sched = dict(lr0=lr, t0=WARMUP, t_end=1.0, shape="linear")
        # v5: peak ("base") LR that the current planned schedule corresponds to (= start lr until an LR action)
        self.base_lr = lr
        self.ramp_until, self.ramp_from = WARMUP, 0  # linear ramp (warmup or after optimizer switch)
        self.history = []          # per-epoch records
        self.ckpts = []            # in-memory checkpoints
        self.events = []           # applied actions
        self._seg_reset()
        self.stopped = False
        self.n_probe = 0
        # v3: shadow running average of main-line weights (EMA or tail-uniform/SWA); None = off
        self.avg = None
        self._avg_cache = None     # (version, BN-recomputed model) from the last averaging_eval probe
        # v6: regularisation state (agent-controllable via set_regularization). Defaults reproduce v1-v5 exactly.
        self.cutout = 0
        self.label_smoothing = DEFAULT_LS
        self.cut_gen = cutout_gen(seed)   # separate generator: data order / flip / translate stream is unaffected
        # v9: branch race state
        self.race_discarded = 0    # discarded race compute so far (charged; counted in self.compute)
        self.races = []            # summaries of every race run (results, adoption, discarded compute)
        self._race_pending = None  # branches of the race at the current decision, until resolved by apply()
        self.last_race = None      # summary of the race resolved by the most recent apply() (None if none)

    # --- v3: in-run weight averaging (shadow copy; never touches main-line weights, RNG or data stream)
    @torch.no_grad()
    def _avg_snapshot(self):
        return {k: v.detach().float().clone() for k, v in self.model.state_dict().items() if v.is_floating_point()}

    def start_averaging(self, mode, decay=0.99, every=None):
        if mode not in ("ema", "swa"):
            self.avg = None; self._avg_cache = None
            return dict(mode="off")
        every = int(every) if every is not None else (1 if mode == "ema" else 5)
        every = max(1, min(every, 100))
        decay = min(AVG_DECAY_RANGE[1], max(AVG_DECAY_RANGE[0], float(decay))) if mode == "ema" else None
        self.avg = dict(mode=mode, decay=decay, every=every, start_compute=self.compute, n=1, version=0,
                        sd=self._avg_snapshot(), hist=[])
        self._avg_cache = None
        out = dict(mode=mode, every=every)
        if mode == "ema":
            out["decay"] = decay
        return out

    @torch.no_grad()
    def _avg_update(self):
        a = self.avg
        if (self.compute - a["start_compute"]) // BS % a["every"] != 0:
            return
        live = self.model.state_dict()
        for k, v in a["sd"].items():
            w = live[k].detach().float()
            if a["mode"] == "ema":
                v.mul_(a["decay"]).add_(w, alpha=1 - a["decay"])
            else:   # uniform running mean over all snapshots since start
                v.add_(w - v, alpha=1.0 / (a["n"] + 1))
        a["n"] += 1
        a["version"] += 1

    def _avg_model(self):
        """Model with the running-average weights (BN running stats = averaged running stats, NOT recomputed)."""
        m = copy.deepcopy(self.model)
        sd = m.state_dict()
        for k, v in self.avg["sd"].items():
            sd[k] = v.to(sd[k].dtype)
        m.load_state_dict(sd)
        return m

    def avg_eval_approx(self):
        """Free: val acc/loss of the running average with averaged BN running stats (no recompute). This is exactly the
        model returned by finalize({'final':'averaging','bn':'averaged'})."""
        if self.avg is None:
            return None
        m = self._avg_model()
        ev = evaluate(m, self.data)
        del m
        return dict(val_acc=round(ev["val_acc"], 4), val_loss=round(ev["val_loss"], 4))

    def avg_info(self):
        if self.avg is None:
            return None
        a = self.avg
        d = dict(mode=a["mode"], every=a["every"], started_at_compute=a["start_compute"], n_snapshots=a["n"])
        if a["mode"] == "ema":
            d.update(decay=a["decay"], horizon_steps=round(a["every"] / (1 - a["decay"])))
        return d

    def averaging_bn_model(self):
        """Running-average model with BN stats recomputed (charged BN_RECOMPUTE); cached per average version."""
        if self._avg_cache is not None and self._avg_cache[0] == self.avg["version"]:
            return self._avg_cache[1], False
        m = self._avg_model()
        self.recompute_bn(m)
        self._avg_cache = (self.avg["version"], m)
        return m, True

    def probe_averaging(self):
        if self.avg is None:
            return dict(type="averaging_eval", error="averaging is off (use set_averaging first)")
        cached = self._avg_cache is not None and self._avg_cache[0] == self.avg["version"]
        if not cached and self.remaining() < BN_RECOMPUTE:
            return dict(type="averaging_eval", error="no budget for BN recompute (needs 5000 remaining)")
        c0 = self.compute
        m, _ = self.averaging_bn_model()
        ev, cur, ap = evaluate(m, self.data), evaluate(self.model, self.data), self.avg_eval_approx()
        return dict(type="averaging_eval", **self.avg_info(), compute_charged=self.compute - c0,
                    averaging_bn_recomputed_val_acc=round(ev["val_acc"], 4), averaging_bn_recomputed_val_loss=round(ev["val_loss"], 4),
                    averaging_bn_averaged_val_acc=ap["val_acc"], averaging_bn_averaged_val_loss=ap["val_loss"],
                    current_val_acc=round(cur["val_acc"], 4), current_val_loss=round(cur["val_loss"], 4))

    # --- schedule
    def lr_at(self, c):
        s = self.sched
        t_end = s["t_end"] * self.budget
        if c >= t_end:
            base = 0.0
        else:
            u = max(0.0, (c - s["t0"]) / max(1.0, t_end - s["t0"]))
            if "u0" in s:   # v9: remaining planned schedule compressed after discarded race compute (see _charge_discard)
                u = s["u0"] + (1.0 - s["u0"]) * u
            f = {"linear": 1 - u, "cosine": 0.5 * (1 + math.cos(math.pi * u)), "constant": 1.0}[s["shape"]]
            base = s["lr0"] * f
        if c < self.ramp_until:
            base *= (c - self.ramp_from + BS) / max(BS, self.ramp_until - self.ramp_from)
        return base

    def current_lr(self):
        return self.lr_at(self.compute)

    def _sched_u(self, c):
        """v9: schedule progress u in [0, 1] at compute c (same formula as lr_at)."""
        s = self.sched
        t_end = s["t_end"] * self.budget
        if c >= t_end:
            return 1.0
        u = max(0.0, (c - s["t0"]) / max(1.0, t_end - s["t0"]))
        return s["u0"] + (1.0 - s["u0"]) * u if "u0" in s else u

    def _reanchor(self, lr0):
        """lr0 = lr0, t0 = now, schedule restarts from u = 0 (v1-v8 semantics of lr / shape / end_frac / switch)."""
        self.sched.update(lr0=lr0, t0=self.compute)
        self.sched.pop("u0", None)

    def _charge_discard(self, D):
        """v9: charge D examples of discarded race compute. The main line loses D examples of training; the REMAINING
        planned schedule is uniformly compressed so that it still ends exactly at the planned end (t_end * budget, i.e.
        LR reaches 0 when the budget runs out). Equivalently, in main-line-progress coordinates the schedule end moves to
        t_end * budget - discarded_so_far (the end_frac mechanism; exact for linear decay, shape-preserving otherwise)."""
        D = int(D)
        if D <= 0:
            return
        u_now = self._sched_u(self.compute)
        self.compute += D
        self.race_discarded += D
        assert self.compute < self.sched["t_end"] * self.budget and self.compute <= self.budget, (self.compute, D)
        self.sched["t0"] = self.compute
        self.sched["u0"] = u_now

    def _equiv_peak(self, lr_now):
        """Peak lr of the ORIGINAL full-budget warmup+linear-decay schedule that passes through lr_now at this point."""
        u = (self.compute - WARMUP) / max(1.0, self.budget - WARMUP)
        return lr_now / max(1e-3, 1.0 - max(0.0, min(u, 1.0)))

    # --- stats
    def _seg_reset(self):
        self.seg = dict(loss=0.0, acc=0.0, n=0, gnorm=[], lgn={l: [] for l in LAYERS})
        self.seg_start = {n: p.detach().clone() for n, p in self.model.named_parameters()}

    def layer_stats(self):
        out = {}
        for n, p in self.model.named_parameters():
            l = layer_of(n)
            d = out.setdefault(l, dict(w2=0.0, dw2=0.0))
            d["w2"] += p.detach().float().norm().item() ** 2
            d["dw2"] += (p.detach() - self.seg_start[n]).float().norm().item() ** 2
        res = {}
        for l, d in out.items():
            g = self.seg["lgn"].get(l) or [0.0]
            res[l] = dict(weight_norm=round(d["w2"] ** 0.5, 3),
                          rel_update_over_segment=round((d["dw2"] ** 0.5) / max(1e-12, d["w2"] ** 0.5), 4),
                          mean_grad_norm=round(sum(g) / len(g), 5))
        return res

    # --- one training step on the main line
    def step(self, model=None, opts=None, stream=None, lr=None, record=True, cut=None, ls=None, cut_gen=None):
        main = model is None
        model = model or self.model
        opts = opts or self.opts
        stream = stream or self.stream
        lr = self.current_lr() if lr is None else lr
        cut = self.cutout if cut is None else cut
        ls = self.label_smoothing if ls is None else ls
        x, y = stream.next()
        if cut:
            x = cutout(x, cut, cut_gen if cut_gen is not None else self.cut_gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        loss = F.cross_entropy(out.float(), y, label_smoothing=ls)
        loss.backward()
        for opt, mult in opts:
            for g in opt.param_groups:
                g["lr"] = lr * mult
        if record and (self.compute // BS) % 10 == 0:
            tot = 0.0
            for n, p in model.named_parameters():
                if p.grad is not None:
                    gn = p.grad.float().norm().item()
                    tot += gn ** 2
                    self.seg["lgn"].setdefault(layer_of(n), []).append(gn)
            self.seg["gnorm"].append(tot ** 0.5)
        for opt, _ in opts:
            opt.step()
        model.zero_grad(set_to_none=True)
        self.compute += BS
        if main and self.avg is not None:
            self._avg_update()
        if record:
            self.seg["loss"] += loss.item() if (self.compute // BS) % 5 == 0 else 0.0
            if (self.compute // BS) % 5 == 0:
                self.seg["acc"] += (out.argmax(1) == y).float().mean().item()
                self.seg["n"] += 1
        return loss

    def epoch_log(self):
        ev = evaluate(self.model, self.data)
        n = max(1, self.seg["n"])
        rec = dict(compute=self.compute, epoch=round(self.compute / EPOCH, 2), lr=round(self.current_lr(), 6),
                   optimizer=self.family, train_loss=round(self.seg["loss"] / n, 4),
                   train_acc=round(self.seg["acc"] / n, 4), val_loss=round(ev["val_loss"], 4),
                   val_acc=round(ev["val_acc"], 4),
                   grad_norm=round(sum(self.seg["gnorm"]) / max(1, len(self.seg["gnorm"])), 4))
        te = evaluate_train_subset(self.model, self.data)       # v6: free generalisation-gap readout
        rec.update(train_eval_acc=round(te["train_eval_acc"], 4), train_eval_loss=round(te["train_eval_loss"], 4),
                   cutout=self.cutout, label_smoothing=self.label_smoothing)
        self.history.append(rec)
        if self.avg is not None:
            ap = self.avg_eval_approx()
            self.avg["hist"].append(dict(compute=self.compute, epoch=rec["epoch"], approx_avg_val_acc=ap["val_acc"],
                                         approx_avg_val_loss=ap["val_loss"], current_val_acc=rec["val_acc"]))
        self.seg["loss"], self.seg["acc"], self.seg["n"], self.seg["gnorm"] = 0.0, 0.0, 0, []
        return rec

    def train_until(self, target):
        """Train main line until compute reaches target (or budget)."""
        target = min(target, self.budget, self.sched["t_end"] * self.budget)
        while self.compute + BS <= target:
            self.step()
            if self.compute % EPOCH == 0 or self.compute + BS > target:
                if not self.history or self.history[-1]["compute"] != self.compute:
                    self.epoch_log()

    # --- checkpoints
    def save_ckpt(self):
        ev = evaluate(self.model, self.data)
        ck = dict(id=f"ck{len(self.ckpts)}", compute=self.compute, epoch=round(self.compute / EPOCH, 2),
                  val_acc=round(ev["val_acc"], 4), val_loss=round(ev["val_loss"], 4), optimizer=self.family,
                  lr=round(self.current_lr(), 6),
                  model=copy.deepcopy(self.model.state_dict()),
                  opt=[copy.deepcopy(o.state_dict()) for o, _ in self.opts], wd=self.wd)
        self.ckpts.append(ck)
        return ck

    def ckpt_table(self):
        return [{k: c[k] for k in ("id", "epoch", "compute", "val_acc", "val_loss", "optimizer", "lr")}
                for c in self.ckpts]

    def get_ckpt(self, cid):
        for c in self.ckpts:
            if c["id"] == cid:
                return c
        raise KeyError(cid)

    def rollback(self, cid):
        c = self.get_ckpt(cid)
        self.model.load_state_dict(c["model"])
        self.family, self.wd = c["optimizer"], c["wd"]
        self.opts = make_opts(self.family, self.model, self.sched["lr0"], self.wd)
        for (o, _), sd in zip(self.opts, c["opt"]):
            o.load_state_dict(sd)
        self.seg_start = {n: p.detach().clone() for n, p in self.model.named_parameters()}
        self._reinit_avg()

    def _reinit_avg(self):
        """After any action that replaces the main-line weights (rollback/branch/average), restart the running
        average from the new weights with the same settings."""
        if self.avg is not None:
            a = self.avg
            self.start_averaging(a["mode"], a["decay"] if a["decay"] is not None else 0.99, a["every"])

    @torch.no_grad()
    def recompute_bn(self, model):
        """Reset BN running stats and recompute on BN_RECOMPUTE training examples (charged)."""
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.reset_running_stats(); m.momentum = None
        model.train()
        g = torch.Generator(device=DEV).manual_seed(self.seed + 777)
        idx = torch.randperm(EPOCH, device=DEV, generator=g)[:BN_RECOMPUTE]
        for i in range(0, BN_RECOMPUTE, BS):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(self.data["train_x"][idx[i:i + BS]])
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.momentum = 0.1
        self.compute += BN_RECOMPUTE

    def averaged_model(self, ids, include_current):
        sds = [self.get_ckpt(i)["model"] for i in ids]
        if include_current:
            sds.append(self.model.state_dict())
        m = copy.deepcopy(self.model)
        avg = {}
        for k in sds[0]:
            if sds[0][k].is_floating_point():
                avg[k] = sum(sd[k].float() for sd in sds) / len(sds)
            else:
                avg[k] = sds[-1][k]
        m.load_state_dict(avg)
        self.recompute_bn(m)
        return m

    def remaining(self):
        return self.budget - self.compute

    # --- probes (discarded branches; charged)
    def probe_lookahead(self, steps, family=None, lr=None, wd=None, from_ckpt=None, cutout=None, label_smoothing=None):
        steps = int(max(1, min(steps, 40)))
        steps = min(steps, self.remaining() // BS)
        if steps <= 0:
            return dict(error="no budget")
        m = copy.deepcopy(self.model)
        src_fam, src_wd, src_opt = self.family, self.wd, [o.state_dict() for o, _ in self.opts]
        if from_ckpt:
            c = self.get_ckpt(from_ckpt)
            m.load_state_dict(c["model"]); src_fam, src_wd, src_opt = c["optimizer"], c["wd"], c["opt"]
        fam = family or src_fam
        lr = float(lr) if lr is not None else self.current_lr()
        wd = float(wd) if wd is not None else (src_wd if fam == src_fam else DEFAULT_WD[fam])
        opts = make_opts(fam, m, lr, wd)
        if fam == src_fam:
            for (o, _), sd in zip(opts, src_opt):
                o.load_state_dict(copy.deepcopy(sd))
        self.n_probe += 1
        st = Stream(self.data, self.seed * 1000 + 17 + self.n_probe)
        cut = snap_cutout(cutout) if cutout is not None else self.cutout        # v6: probe regularisation (inherits)
        ls = clip_ls(label_smoothing) if label_smoothing is not None else self.label_smoothing
        pg = cutout_gen(self.seed * 1000 + 17 + self.n_probe)
        before = evaluate(m, self.data)
        losses = []
        for i in range(steps):
            ramp = min(1.0, (i + 1) / 5) if fam != src_fam else 1.0
            losses.append(self.step(model=m, opts=opts, stream=st, lr=lr * ramp, record=False, cut=cut, ls=ls,
                                    cut_gen=pg).item())
        after = evaluate(m, self.data)
        del m, opts
        return dict(type="lookahead", optimizer=fam, lr=lr, wd=wd, cutout=cut, label_smoothing=ls, steps=steps, from_ckpt=from_ckpt or "current",
                    compute_charged=steps * BS, val_acc_before=round(before["val_acc"], 4),
                    val_acc_after=round(after["val_acc"], 4), val_loss_after=round(after["val_loss"], 4),
                    train_loss_first5=round(sum(losses[:5]) / len(losses[:5]), 4),
                    train_loss_last5=round(sum(losses[-5:]) / len(losses[-5:]), 4))

    def probe_average(self, ids, include_current=True):
        if self.remaining() < BN_RECOMPUTE:
            return dict(error="no budget")
        m = self.averaged_model(ids, include_current)
        ev = evaluate(m, self.data)
        del m
        return dict(type="average_eval", ckpts=ids, include_current=include_current,
                    compute_charged=BN_RECOMPUTE, val_acc=round(ev["val_acc"], 4), val_loss=round(ev["val_loss"], 4))

    # --- v9: paired multi-epoch branch race with keep-best adoption
    def race_status(self, decision_index):
        """What a race at this decision may still use (rendered in every Claude report)."""
        left = RACE_DISCARD_CAP - self.race_discarded
        why = None
        if decision_index not in RACE_DECISIONS:
            why = "races are only available at the 15%-75% decisions"
        elif len(self.races) >= RACE_MAX_PER_RUN:
            why = f"the per-run maximum of {RACE_MAX_PER_RUN} races is used up"
        elif left < EPOCH:
            why = "remaining race budget is below one epoch"
        return dict(available=why is None, reason=why, races_used=len(self.races), races_max=RACE_MAX_PER_RUN,
                    discarded_so_far=self.race_discarded, cap=RACE_DISCARD_CAP, remaining=left)

    def fork(self):
        """Independent copy of the FULL trainer state (model, optimizer state, schedule, regularisation, averaging shadow,
        data-stream position and generator, cutout generator, history). Data and the checkpoint list are shared."""
        memo = {id(self.data): self.data, id(self.ckpts): self.ckpts}
        for g in (self.stream.gen, self.cut_gen):
            g2 = torch.Generator(device=g.device); g2.set_state(g.get_state()); memo[id(g)] = g2
        pend, self._race_pending = self._race_pending, None
        try:
            b = copy.deepcopy(self, memo)
        finally:
            self._race_pending = pend
        return b

    @staticmethod
    def _norm_candidate(c):
        if c == "continue" or (isinstance(c, dict) and c.get("type", "continue") == "continue" and len(c) <= 1):
            return "continue"
        if not isinstance(c, dict) or c.get("type") not in RACE_ACTION_TYPES:
            raise ValueError(f"race candidate must be \"continue\" or an action of type {'/'.join(RACE_ACTION_TYPES)}: {c}")
        keep = ("type", "cutout", "label_smoothing", "base_lr", "lr_scale", "lr", "wd")
        return {k: c[k] for k in keep if k in c}

    def race(self, epochs, candidates, decision_index):
        """Fork one branch per candidate from the CURRENT state; every branch applies its candidate and trains `epochs`
        epochs on the planned schedule, seeing byte-identical batches (paired). Nothing is charged until the race is
        resolved by the next apply(): {'type':'adopt_race','index':i} makes branch i the main line (its compute counts as
        main-line progress; the other branches are discarded and charged), any other action discards every branch."""
        st = self.race_status(decision_index)
        if not st["available"]:
            return dict(type="race", error=st["reason"])
        if self._race_pending is not None:
            return dict(type="race", error="only one race per decision")
        try:
            H = int(epochs)
            if H not in RACE_EPOCHS:
                raise ValueError(f"epochs must be one of {list(RACE_EPOCHS)}")
            cands = [self._norm_candidate(c) for c in list(candidates)]
            if not 1 <= len(cands) <= RACE_MAX_CANDIDATES or all(c == "continue" for c in cands):
                raise ValueError(f"1-{RACE_MAX_CANDIDATES} candidates, at least one of them an action")
        except Exception as e:
            return dict(type="race", error=str(e))
        n, cost = len(cands), H * EPOCH
        has_cont = "continue" in cands
        worst = (n - 1) * cost if has_cont else n * cost
        if worst > st["remaining"]:
            return dict(type="race", error=f"worst-case discarded compute {worst:,} exceeds the remaining race budget "
                                           f"{st['remaining']:,}")
        end_c = min(self.budget, self.sched["t_end"] * self.budget)
        if self.compute + n * cost > end_c - EPOCH:
            return dict(type="race", error="not enough budget left in this run for this race")
        c0 = self.compute
        before = evaluate(self.model, self.data)
        branches, out = [], []
        for cand in cands:
            b = self.fork()
            if cand != "continue":
                b.apply(dict(cand))      # logged in the branch's own event list (kept if adopted)
            trace = []
            for j in range(1, 2 * H + 1):
                b.train_until(c0 + j * (EPOCH // 2))
                h = b.history[-1]
                trace.append(dict(epoch=h["epoch"], val_acc=h["val_acc"], val_loss=h["val_loss"]))
            h = b.history[-1]
            assert b.compute == c0 + cost, (b.compute, c0, cost)
            out.append(dict(index=len(branches), candidate=cand, val_acc=h["val_acc"], val_loss=h["val_loss"],
                            train_subset_acc=h["train_eval_acc"], train_subset_loss=h["train_eval_loss"],
                            acc_gap=round(h["train_eval_acc"] - h["val_acc"], 4), lr_at_end=h["lr"],
                            val_trace_per_half_epoch=trace))
            branches.append(b)
        res = dict(type="race", epochs=H, steps_per_branch=cost // BS, examples_per_branch=cost,
                   from_compute=c0, from_epoch=round(c0 / EPOCH, 2),
                   main_line_val_acc_before=round(before["val_acc"], 4), main_line_val_loss_before=round(before["val_loss"], 4),
                   branches=out, compute_if_adopt=(n - 1) * cost, compute_if_discard_all=n * cost,
                   discard_all_allowed=n * cost <= st["remaining"])
        self._race_pending = dict(c0=c0, H=H, cands=cands, branches=branches, result=res)
        return res

    def _resolve_race(self, index):
        """Adopt branch `index` (or None = discard every branch); charge the discarded compute (_charge_discard)."""
        p, self._race_pending = self._race_pending, None
        costs = [b.compute - p["c0"] for b in p["branches"]]
        note = None
        if index is None and sum(costs) > RACE_DISCARD_CAP - self.race_discarded:
            index = p["cands"].index("continue")      # race-budget cap: keep the 'continue' branch (= the unchanged line)
            note = "discarding every branch would exceed the race budget; the 'continue' branch was kept"
        if index is not None:
            kept, races = p["branches"][index], self.races
            self.__dict__.update(kept.__dict__)        # main line := branch state (its H epochs count as main-line progress)
            self.races = races
            D = sum(costs) - costs[index]
        else:
            D = sum(costs)
        self._charge_discard(D)
        r = p["result"]
        summ = dict(at_compute=p["c0"], epochs=p["H"], candidates=p["cands"], adopted=index, discarded=D, note=note,
                    branch_val_acc=[b["val_acc"] for b in r["branches"]], branch_val_loss=[b["val_loss"] for b in r["branches"]],
                    main_line_val_acc_before=r["main_line_val_acc_before"], compute_after=self.compute)
        self.races.append(summ)
        self.last_race = summ
        return summ

    # --- apply an action (returns normalized action dict actually applied)
    def apply(self, a, allow_ckpt=True):
        t = a.get("type", "continue")
        self.last_race = None
        if self._race_pending is not None:
            # v9: resolve the race of this decision first (adopt_race -> keep that branch; anything else -> discard all)
            idx = a.get("index") if t == "adopt_race" else None
            try:
                idx = int(idx) if idx is not None else None
                if idx is not None and not 0 <= idx < len(self._race_pending["branches"]):
                    idx = None
            except Exception:
                idx = None
            summ = self._resolve_race(idx)
            if t == "adopt_race" and summ["adopted"] is None:
                t = "continue"; a = {"type": "continue"}            # invalid index -> every branch discarded
        elif t == "adopt_race":
            return dict(type="continue")                             # no race pending: nothing to adopt
        applied = dict(type=t)
        if t == "adopt_race":
            applied.update(index=self.last_race["adopted"], candidate=self.races[-1]["candidates"][self.last_race["adopted"]],
                           race_discarded=self.last_race["discarded"])
        if t in ("rollback", "branch", "average") and not allow_ckpt:
            return dict(type="continue", note=f"{t} not allowed")
        if t in ("rollback", "branch"):
            cid = a.get("checkpoint") or a.get("checkpoint_id")
            self.rollback(cid); applied["checkpoint"] = cid
        if t == "average":
            ids = list(a.get("checkpoints", []))
            inc = bool(a.get("include_current", True))
            if self.remaining() < BN_RECOMPUTE:
                return dict(type="continue", note="no budget for average")
            m = self.averaged_model(ids, inc)
            self.model.load_state_dict(m.state_dict()); del m
            self._reinit_avg()
            applied.update(checkpoints=ids, include_current=inc)
        if t in ("set_regularization", "adopt_race"):
            # v6: takes effect from the next main-line step; costs 0 compute; persists across rollback/branch
            if "cutout" in a:
                self.cutout = snap_cutout(a["cutout"]); applied["cutout"] = self.cutout
            if "label_smoothing" in a:
                self.label_smoothing = clip_ls(a["label_smoothing"]); applied["label_smoothing"] = self.label_smoothing
        if t == "set_averaging":
            applied.update(self.start_averaging(str(a.get("mode", "ema")).lower(), a.get("decay", 0.99), a.get("every")))
        fam = a.get("optimizer")
        if t in ("switch_optimizer", "branch") and fam in FAMILIES and (fam != self.family or t == "switch_optimizer"):
            wd = float(a.get("wd", DEFAULT_WD[fam]))
            lr = float(a.get("lr", self.current_lr()))
            self.family, self.wd = fam, wd
            self.opts = make_opts(fam, self.model, lr, wd)
            self._reanchor(lr)
            self.ramp_from, self.ramp_until = self.compute, self.compute + 10 * BS
            applied.update(optimizer=fam, lr=lr, wd=wd)
        if "optimizer" in applied:
            self.base_lr = self._equiv_peak(applied["lr"])
        if ("base_lr" in a or "lr_scale" in a) and "lr" not in a and "lr" not in applied:
            # v5: RESCALE the remaining planned schedule (warmup ramp, shape, t0, t_end unchanged), i.e. from now on the
            # LR is exactly what the planned schedule would give with peak lr base_lr (or base*lr_scale). Never constant.
            f = float(a["base_lr"]) / self.base_lr if "base_lr" in a else float(a["lr_scale"])
            self.sched["lr0"] *= f; self.base_lr *= f
            applied.update(base_lr=self.base_lr, lr_now=self.current_lr())
        elif "lr" in a and "lr" not in applied:
            # current LR := lr now, then the schedule shape continues from here to t_end (linear: decays to 0 at t_end)
            lr = float(a["lr"])
            self._reanchor(lr); applied["lr"] = lr
            self.base_lr = self._equiv_peak(lr)
        if "wd" in a and "optimizer" not in applied:
            if True:
                self.wd = float(a["wd"])
                for o, mult in self.opts:
                    for g in o.param_groups:
                        if not (self.family == "muon" and mult != 1.0):
                            g["weight_decay"] = self.wd
                applied["wd"] = self.wd
        if t == "set_schedule" or "schedule" in a or (t == "set_averaging" and "end_frac" in a):
            s = a.get("schedule", a)
            if "shape" in s and s["shape"] in ("linear", "cosine", "constant"):
                if "lr0" not in applied and "lr" not in applied:
                    self._reanchor(self.current_lr())
                self.sched["shape"] = s["shape"]; applied["shape"] = s["shape"]
            if "end_frac" in s:
                ef = float(s["end_frac"]); ef = min(1.0, max(ef, (self.compute + BS) / self.budget))
                if "lr" not in applied and "shape" not in applied:
                    self._reanchor(self.current_lr())
                self.sched["t_end"] = ef; applied["end_frac"] = ef
        if t == "stop":
            self.stopped = True
        self.events.append(dict(compute=self.compute, **applied))
        self.seg_start = {n: p.detach().clone() for n, p in self.model.named_parameters()}
        return applied

    def finalize(self, choice):
        """choice: {'final': 'current'} | {'final': 'ck2'} | {'final': 'average', 'checkpoints': [...], 'include_current': bool}"""
        f = choice.get("final", "current")
        if f in ("averaging", "running_average"):
            if self.avg is None:
                return dict(final="current", note="averaging requested but averaging is off")
            if str(choice.get("bn", "recompute")).lower() in ("averaged", "average", "ema", "running"):
                # v3: averaged weights + averaged BN running statistics (no recompute, no compute charged)
                info = self.avg_info()
                self.model.load_state_dict(self._avg_model().state_dict())
                return dict(final="averaging", bn="averaged", **info)
            cached = self._avg_cache is not None and self._avg_cache[0] == self.avg["version"]
            if not cached and self.remaining() < BN_RECOMPUTE:
                return dict(final="current", note="averaging not possible: <5000 budget left for BN recompute")
            info = self.avg_info()
            m, charged = self.averaging_bn_model()
            self.model.load_state_dict(m.state_dict())
            return dict(final="averaging", bn="recompute", **info, bn_recompute_charged=bool(charged))
        if f == "average":
            ids = list(choice.get("checkpoints", []))
            if self.remaining() >= BN_RECOMPUTE and (ids or not choice.get("include_current", True) is False):
                m = self.averaged_model(ids, bool(choice.get("include_current", True)))
                self.model.load_state_dict(m.state_dict())
                return dict(final="average", checkpoints=ids)
            return dict(final="current", note="average not possible")
        if f != "current":
            self.model.load_state_dict(self.get_ckpt(f)["model"])
            return dict(final=f)
        return dict(final="current")
