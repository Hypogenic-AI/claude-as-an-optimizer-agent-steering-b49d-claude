"""Generalization study, post-training task: SFT of the Qwen2.5-0.5B BASE model on GSM8K, with the FROZEN v9 agent.

Usage (inside Slurm jobs):
  python src/gen/sft.py base                           # starting-model score (val + test EM of the untouched base model)
  python src/gen/sft.py tune FAMILY full|short         # LR sweep, tuning seed 1000, validation EM
  python src/gen/sft.py tune_merge
  python src/gen/sft.py pilot IDX[,IDX]                # pilot grid (7 configs) x tuning seeds 1000-1002, validation
  python src/gen/sft.py pilot_merge
  python src/gen/sft.py seed SEED ARM[,ARM]            # paired evaluation seed; test EM computed after each run is final

Task adapter (everything else is the frozen harness / run_arms code):
  * data: GSM8K train (7,473) -> fixed 500-problem validation split (seed 12345) + 6,973 training problems; prompt
    'Question: <q>\nAnswer:', target ' <solution without <<calc>> annotations>\n#### <answer><eos>', loss on target only;
  * compute unit = training sequences (forward+backward), batch 32 (4 micro-batches of 8); budget 21,120 = 660 steps
    (~3.0 passes). The harness 'epoch' (curve row / race horizon / warmup unit) = 704 examples = 1/30 of the budget, so the
    run has the same 30 rows and the same race horizons relative to the budget as CIFAR-10;
  * val_acc = greedy exact match (final number) on the 500 val problems, val_loss = teacher-forced target CE;
    gap readout on a fixed 300-problem train subset; test EM (1,319 problems) only after a run is finished;
  * no BatchNorm -> BN recomputation costs 0; cutout is accepted but has no effect; families: AdamW, Lion.
"""
import copy, json, math, os, re, sys, time
from collections import OrderedDict
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taskcommon import SRC, patch_prompt, dump  # noqa: E402

MODEL_DIR = "models/Qwen2.5-0.5B"
SFT_TASK = os.environ.get("SFT_TASK", "gsm8k")      # gsm8k | arith (4-digit x 4-digit multiplication with a scratchpad)
ODIR = f"results/generalization/{SFT_TASK}"
ARITH_N_TRAIN, ARITH_N_TEST = 20000, 1000
BS, MB = 32, 8
UNIT_STEPS, UNITS = 22, 30
N_VAL, N_TRSUB = 500, 300
MAX_LEN, MAX_NEW = 512, 256
GEN_BS = int(os.environ.get("GEN_BS", "512"))
GRID = {"adamw": [5e-6, 1e-5, 2e-5, 4e-5], "lion": [1e-6, 2e-6, 4e-6, 8e-6]}
GRID_EXT_MAX = 2
# pilot grid: the CIFAR pilot-v2 STRUCTURE (regularisation x wd at 5% as one compound action with the LR repair, plus one
# 'applied from 15%' row); cutout does not exist for text, so the grid is over label smoothing and weight decay.
PILOT_GRID = ([dict(cutout=0, label_smoothing=ls, wd=0.0, from_frac=0.05) for ls in (0.0, 0.1, 0.2, 0.3)] +
              [dict(cutout=0, label_smoothing=0.0, wd=0.1, from_frac=0.05), dict(cutout=0, label_smoothing=0.1, wd=0.1, from_frac=0.05),
               dict(cutout=0, label_smoothing=0.1, wd=0.0, from_frac=0.15)])
TASKDESC = {"gsm8k": dict(what="GSM8K grade-school math word problems", test="GSM8K test set"),
            "arith": dict(what="4-digit x 4-digit multiplication problems (synthetic; the reference solutions are a place-value "
                               "scratchpad with pairwise additions)", test="held-out test set of 1,000 new problems")}
NTR = {"gsm8k": 6973, "arith": ARITH_N_TRAIN}
LIGHT = dict(on=False)       # light logging: skip generation in per-'epoch' evals (agent-free arms; training unaffected)
TOK = {}


# ----------------------------------------------------------------- data
def _clean(ans):
    sol, fin = ans.split("####")
    return re.sub(r"<<.*?>>", "", sol).strip(), fin.strip().replace(",", "")


def _encode(tok, q, a):
    sol, fin = _clean(a)
    p = tok("Question: " + q.strip() + "\nAnswer:").input_ids
    t = tok(" " + sol + "\n#### " + fin).input_ids + [tok.eos_token_id]
    t = t[:MAX_LEN - len(p)]
    return dict(p=p, t=t, gold=fin)


def tokenizer():
    if "t" not in TOK:
        from transformers import AutoTokenizer
        TOK["t"] = AutoTokenizer.from_pretrained(MODEL_DIR)
    return TOK["t"]


def arith_problems(n, seed):
    """Synthetic 4-digit x 4-digit multiplication; target = place-value scratchpad with pairwise additions."""
    import random
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = rng.randint(1000, 9999), rng.randint(1000, 9999)
        ds = str(b)
        parts = [(int(d) * 10 ** (3 - i)) for i, d in enumerate(ds) if d != "0"]
        prods = [a * q for q in parts]
        lines = [f"{a} * {b} = " + " + ".join(f"{a} * {q}" for q in parts), "= " + " + ".join(str(x) for x in prods)]
        acc = prods[0]
        for x in prods[1:]:
            lines.append(f"{acc} + {x} = {acc + x}"); acc += x
        assert acc == a * b
        out.append(dict(question=f"What is {a} * {b}?", answer="\n".join(lines) + f"\n#### {a * b}"))
    return out


def load_data():
    tok = tokenizer()
    if SFT_TASK == "arith":
        # train / val / test drawn with different generator seeds; overlapping (a, b) pairs removed from val/test
        tr_p = arith_problems(ARITH_N_TRAIN, 1)
        seen = {x["question"] for x in tr_p}
        va_p = [x for x in arith_problems(N_VAL + 50, 2) if x["question"] not in seen][:N_VAL]
        tr, va = [_encode(tok, x["question"], x["answer"]) for x in tr_p], [_encode(tok, x["question"], x["answer"]) for x in va_p]
        return dict(train=tr, val=va, trsub=tr[:N_TRSUB], train_x=torch.zeros(1), n_train=len(tr))
    from datasets import load_from_disk
    ds = load_from_disk("datasets/gsm8k")["train"]
    perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(12345)).tolist()
    enc = lambda i: _encode(tok, ds[i]["question"], ds[i]["answer"])
    va, tr = [enc(i) for i in perm[:N_VAL]], [enc(i) for i in perm[N_VAL:]]
    return dict(train=tr, val=va, trsub=tr[:N_TRSUB], train_x=torch.zeros(1), n_train=len(tr))


def load_test():
    """Test split: ONLY called after a run's final model is fixed (final scoring)."""
    tok = tokenizer()
    if SFT_TASK == "arith":
        seen = {x["question"] for x in arith_problems(ARITH_N_TRAIN, 1)} | {x["question"] for x in arith_problems(N_VAL + 50, 2)}
        te = [x for x in arith_problems(ARITH_N_TEST + 100, 3) if x["question"] not in seen][:ARITH_N_TEST]
        return [_encode(tok, x["question"], x["answer"]) for x in te]
    from datasets import load_from_disk
    ds = load_from_disk("datasets/gsm8k")["test"]
    return [_encode(tok, x["question"], x["answer"]) for x in ds]


class SFTStream:
    """Deterministic batch stream (example order) with its own generator, like harness.Stream."""

    def __init__(self, data, seed):
        self.data, self.gen = data, torch.Generator().manual_seed(int(seed))
        self.perm, self.pos = None, data["n_train"]

    def next(self):
        n = self.data["n_train"]
        if self.pos + BS > n:
            self.perm = torch.randperm(n, generator=self.gen)
            self.pos = 0
        idx = self.perm[self.pos:self.pos + BS]
        self.pos += BS
        return idx


def collate(exs, dev="cuda"):
    eos = tokenizer().eos_token_id
    L = max(len(e["p"]) + len(e["t"]) for e in exs)
    ids = torch.full((len(exs), L), eos, dtype=torch.long)
    att = torch.zeros((len(exs), L), dtype=torch.long)
    lab = torch.full((len(exs), L), -100, dtype=torch.long)
    for i, e in enumerate(exs):
        s = e["p"] + e["t"]
        ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
        lab[i, len(e["p"]):len(s)] = torch.tensor(e["t"])
    return ids.to(dev), att.to(dev), lab.to(dev)


# ----------------------------------------------------------------- model
def build_model():
    from transformers import Qwen2ForCausalLM

    class QwenSFT(Qwen2ForCausalLM):
        def init_whiten(self, x):      # harness hook (CIFAR whitening init); nothing to do for the LM
            pass
    m = QwenSFT.from_pretrained(MODEL_DIR, dtype=torch.float32, attn_implementation="sdpa")
    m.generation_config.do_sample = False
    for k in ("temperature", "top_p", "top_k", "repetition_penalty"):
        if hasattr(m.generation_config, k):
            setattr(m.generation_config, k, None)
    return m


# ----------------------------------------------------------------- evaluation
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


STOP_MARKS = ("\n\n", "Question:", "[Question]", "\nQ:")


def extract(text):
    """final number: after '####', else after 'The answer is', else the last number of the answer (cut at a new question)."""
    t = text
    for mk in STOP_MARKS:
        t = t.split(mk)[0]
    m = re.search(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", t) or re.search(r"[Tt]he (?:final )?answer is:?\s*\$?\s*(-?[\d,]*\.?\d+)", t)
    s = m.group(1) if m else (NUM.findall(t) or [None])[-1]
    if s is None:
        return None
    s = s.replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def is_correct(text, gold):
    p = extract(text)
    return p is not None and abs(p - float(gold)) < 1e-6


@torch.no_grad()
def generate(model, items):
    tok = tokenizer()
    eos = tok.eos_token_id
    was = model.training
    model.eval()
    order = sorted(range(len(items)), key=lambda i: len(items[i]["p"]))
    texts = [None] * len(items)
    for s in range(0, len(order), GEN_BS):
        ch = order[s:s + GEN_BS]
        L = max(len(items[i]["p"]) for i in ch)
        ids = torch.full((len(ch), L), eos, dtype=torch.long)
        att = torch.zeros((len(ch), L), dtype=torch.long)
        for r, i in enumerate(ch):
            p = items[i]["p"]; ids[r, L - len(p):] = torch.tensor(p); att[r, L - len(p):] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = model.generate(input_ids=ids.cuda(), attention_mask=att.cuda(), max_new_tokens=MAX_NEW, do_sample=False,
                               pad_token_id=eos, eos_token_id=eos, use_cache=True, stop_strings=list(STOP_MARKS),
                               tokenizer=tok)
        for r, t in zip(ch, tok.batch_decode(g[:, L:], skip_special_tokens=True)):
            texts[r] = t
    model.train(was)
    return texts


@torch.no_grad()
def tf_loss(model, items):
    """teacher-forced mean CE (no label smoothing) over target tokens."""
    was = model.training
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, len(items), MB):          # micro-batch 8 (a 32-batch fp32 logit tensor is ~7 GB)
        ids, att, lab = collate(items[s:s + MB])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=ids, attention_mask=att, use_cache=False).logits
        tot += F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100,
                               reduction="sum").item()
        n += (lab[:, 1:] != -100).sum().item()
    model.train(was)
    return tot / max(1, n)


_CACHE = OrderedDict()


@torch.no_grad()
def _fp(model):
    ps = list(model.parameters())
    return tuple(round(float(p.reshape(-1)[::max(1, p.numel() // 97)].double().sum()), 10) for p in ps[::5])


def _eval(model, items, key, light):
    k = (_fp(model), key, light)
    if k in _CACHE:
        return _CACHE[k]
    loss = tf_loss(model, items)
    acc = -1.0 if light else sum(is_correct(t, it["gold"]) for t, it in zip(generate(model, items), items)) / len(items)
    _CACHE[k] = (acc, loss)
    while len(_CACHE) > 256:
        _CACHE.popitem(last=False)
    return acc, loss


def evaluate(model, data):
    a, l = _eval(model, data["val"], "val", LIGHT["on"])
    return dict(val_acc=a, val_loss=l)


def evaluate_train_subset(model, data):
    a, l = _eval(model, data["trsub"], "trsub", LIGHT["on"])
    return dict(train_eval_acc=a, train_eval_loss=l)


def test_em(model, test):
    texts = generate(model, test)
    c = [is_correct(t, it["gold"]) for t, it in zip(texts, test)]
    return sum(c) / len(c), texts


# ----------------------------------------------------------------- harness patches
LAYERS = ["embed(tied head)", "layers.0-5", "layers.6-11", "layers.12-17", "layers.18-23", "final_norm"]


def layer_of(name):
    m = re.search(r"layers\.(\d+)\.", name)
    if m:
        i = int(m.group(1)) // 6 * 6
        return f"layers.{i}-{i + 5}"
    if "embed" in name or "lm_head" in name:
        return "embed(tied head)"
    return "final_norm" if "norm" in name else "other"


def _cpu(o):
    if torch.is_tensor(o):
        return o.detach().to("cpu", copy=True)
    if isinstance(o, dict):
        return {k: _cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(_cpu(v) for v in o)
    return copy.deepcopy(o)


def setup():
    import harness as H
    H.BS, H.N_VAL, H.N_TRSUB = BS, N_VAL, N_TRSUB
    H.EPOCH = UNIT_STEPS * BS
    H.BUDGET = UNITS * H.EPOCH
    H.WARMUP = (H.EPOCH // 2) // BS * BS
    H.BN_RECOMPUTE = 0
    H.DEFAULT_LS = 0.0
    H.FAMILIES = ["adamw", "lion"]
    H.DEFAULT_WD = {"adamw": 0.0, "lion": 0.0}
    H.RACE_DISCARD_CAP = H.BUDGET // 10
    H.Trainer.__init__.__defaults__ = (H.BUDGET,)
    H.LAYERS, H.layer_of = LAYERS, layer_of
    H.build_model, H.Stream, H.load_data = build_model, SFTStream, load_data
    H.evaluate, H.evaluate_train_subset = evaluate, evaluate_train_subset

    def step(self, model=None, opts=None, stream=None, lr=None, record=True, cut=None, ls=None, cut_gen=None):
        main = model is None
        model = model or self.model
        opts = opts or self.opts
        stream = stream or self.stream
        lr = self.current_lr() if lr is None else lr
        ls = self.label_smoothing if ls is None else ls
        exs = [self.data["train"][i] for i in stream.next().tolist()]
        ntok = sum(len(e["t"]) for e in exs)
        tl, tc = 0.0, 0
        for j in range(0, len(exs), MB):
            ids, att, lab = collate(exs[j:j + MB])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=ids, attention_mask=att, use_cache=False).logits
            lg, tg = lg[:, :-1].float(), lab[:, 1:]
            l = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1), ignore_index=-100, label_smoothing=ls, reduction="sum")
            (l / ntok).backward()
            with torch.no_grad():
                m = tg != -100
                tc += (lg.argmax(-1)[m] == tg[m]).sum().item()
            tl += l.item()
            del lg
        loss = torch.tensor(tl / ntok)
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
        if record and (self.compute // BS) % 5 == 0:
            self.seg["loss"] += loss.item()
            self.seg["acc"] += tc / ntok          # token accuracy on target tokens
            self.seg["n"] += 1
        return loss
    H.Trainer.step = step

    def save_ckpt(self):
        """as harness.Trainer.save_ckpt, but weights + optimizer state are kept in CPU memory (0.5B model)."""
        ev = H.evaluate(self.model, self.data)
        ck = dict(id=f"ck{len(self.ckpts)}", compute=self.compute, epoch=round(self.compute / H.EPOCH, 2),
                  val_acc=round(ev["val_acc"], 4), val_loss=round(ev["val_loss"], 4), optimizer=self.family,
                  lr=round(self.current_lr(), 9), model=_cpu(self.model.state_dict()),
                  opt=[_cpu(o.state_dict()) for o, _ in self.opts], wd=self.wd)
        self.ckpts.append(ck)
        return ck
    H.Trainer.save_ckpt = save_ckpt

    def averaged_model(self, ids, include_current):
        sds = [self.get_ckpt(i)["model"] for i in ids] + ([self.model.state_dict()] if include_current else [])
        m = copy.deepcopy(self.model)
        avg = {k: (sum(sd[k].to(H.DEV).float() for sd in sds) / len(sds)) if sds[0][k].is_floating_point() else sds[-1][k]
               for k in sds[0]}
        m.load_state_dict(avg)
        self.recompute_bn(m)          # no BatchNorm: no-op, 0 charged
        return m
    H.Trainer.averaged_model = averaged_model

    import run_arms as R
    R.GRID = GRID
    R.OUT = ODIR
    R.REG_PILOT = R.REG_PILOT_V2 = f"{ODIR}/tuning/reg_pilot_v2.json"
    R._PILOT_CACHE.clear()
    R.PILOT_GRID_V2, R.PILOT_WD0 = PILOT_GRID, H.DEFAULT_WD["adamw"]
    R.PROV_TRANSFERRED = (f"the current recipe is the best LR from a {UNITS // 2}-epoch sweep, reused at this {R.EPOCHS}-epoch "
                          f"budget; the static table below was tuned at this {R.EPOCHS}-epoch budget")
    st = f"{ODIR}/tuning/transferred_start.json"
    if os.path.exists(st):
        s = json.load(open(st))
        R.START_TRANSFERRED = dict(family=s["family"], lr=s["lr"], wd=s["wd"])
        R.PILOT_LR = s["pilot_base_lr"]
    steps = H.EPOCH // BS
    subs = [
        ("inside a live CIFAR-10 training run.", "inside a live supervised fine-tuning (SFT) run of a small BASE language model "
         "(Qwen2.5-0.5B) on " + TASKDESC[SFT_TASK]["what"] + "."),
        ("held-out test accuracy (you only see a 5k validation split carved from the training set)",
         "held-out test accuracy = exact match of the final numeric answer on the " + TASKDESC[SFT_TASK]["test"] + " (you only see a 500-problem "
         "validation split carved from the training set)"),
        ("and BN-statistics recomputation = 5000 examples)", "and BN-statistics recomputation, which is 0 examples here because "
         "this model has no BatchNorm)"),
        ("(weight average + BN recompute, costs 5000)", "(weight average; costs 0 here: no BatchNorm)"),
        ("steps of batch 500", "steps of batch 32 sequences"),
        ("(90, 180 or 270 steps per branch)", f"({steps}, {2 * steps} or {3 * steps} steps per branch)"),
        ("adamw|sgd_momentum|lion|muon", "adamw|lion"),
        ("The BatchNorm running statistics are averaged together with the weights.",
         "This model has no BatchNorm (RMSNorm only), so the two 'bn' variants below give the same model and both cost 0."),
        ("cost 5000", "cost 0"), ("charged 5000", "charged 0"), ("recomputed on 5000 training examples", "recomputed on 0 training examples"),
        ("Needs >= 5000 budget", "Needs >= 0 budget"), ("needs 5000", "needs 0"),
        ('  - "cutout": side length in pixels of one square patch per training image (centre uniform over the 32x32 image, clipped at\n'
         '    the border) that is set to the dataset-mean pixel, applied after the flip/translate augmentation. 0 = off (the current\n'
         '    recipe uses 0).',
         '  - "cutout": image-only; not applicable to this text task. The field is accepted but has no effect (keep 0).'),
        ("(the current recipe uses 0.2)", "(the current recipe uses 0)"),
        ("current model on a fixed 5000-image subset of the training split (no augmentation, same 4-view predictor as validation)",
         f"current model on a fixed {N_TRSUB}-problem subset of the training split (same greedy decoding / exact match and "
         "teacher-forced loss as validation)"),
        ("All validation numbers you see are computed with the same predictor used for final scoring (4-view test-time augmentation:\n"
         "identity, horizontal flip, and a 1-pixel-shifted copy of each).",
         "All validation numbers you see are computed with the same procedure used for final scoring: val_acc = exact match of "
         f"the final number after greedy decoding (up to {MAX_NEW} new tokens) of the prompt 'Question: ...\\nAnswer:'; val_loss = "
         "teacher-forced cross-entropy (no label smoothing) on the reference-solution tokens."),
        ("batches of 500 (cost steps*500)", "batches of 32 sequences (cost steps*32)"),
        # the syntax example's numbers are CIFAR-scale (base_lr 0.008 would be ~400x an SFT LR); same syntax, task-scale values
        ('{"type":"set_regularization","cutout":16,"label_smoothing":0.0,"base_lr":0.008,"wd":0.1}',
         '{"type":"set_regularization","label_smoothing":0.1,"base_lr":' + f'{getattr(R, "PILOT_LR", 2e-5):g}' + ',"wd":0.1}'),
    ]
    rsubs = [
        (f"Batch size 500; 1 epoch = {H.EPOCH:,} examples. Model: airbench-style ResNet-less CNN (~2M params, BatchNorm, flip+translate aug).",
         f"Batch size 32 sequences; 1 'epoch' in this run = {H.EPOCH:,} training examples = 1/{UNITS} of the budget (the training "
         f"split has {NTR[SFT_TASK]:,} problems, so one pass = {NTR[SFT_TASK] / H.EPOCH:.1f} such 'epochs' and the whole budget is "
         f"{H.BUDGET / NTR[SFT_TASK]:.2f} passes). Model: Qwen2.5-0.5B BASE causal LM, full fine-tuning, loss on the solution tokens only; "
         "no BatchNorm."),
        ("## Generalisation gap (free; fixed 5000-image TRAIN subset, no augmentation, evaluated exactly like validation, plain cross-entropy)",
         f"## Generalisation gap (free; fixed {N_TRSUB}-problem TRAIN subset, evaluated exactly like validation: greedy exact match "
         "+ teacher-forced plain cross-entropy)"),
    ]
    diff = patch_prompt(R, subs, rsubs, R.PROV_TRANSFERRED)
    return H, R, diff


# ----------------------------------------------------------------- driver
def run_static(H, data, seed, fam, lr, budget):
    tr = H.Trainer(data, seed, fam, lr, H.DEFAULT_WD[fam], budget=budget)
    tr.train_until(budget)
    return tr


def final_record(H, tr, arm, seed, data, test, extra=None, save_ckpt=False):
    LIGHT["on"] = False
    ev, te = H.evaluate(tr.model, data), H.evaluate_train_subset(tr.model, data)
    rec = dict(arm=arm, seed=seed, compute_used=int(tr.compute), val_acc=ev["val_acc"], val_loss=ev["val_loss"],
               train_subset_acc=te["train_eval_acc"], train_subset_loss=te["train_eval_loss"],
               history=tr.history, events=tr.events, races=tr.races, race_discarded=int(tr.race_discarded))
    if test is not None:           # final scoring (the run is over; nothing below feeds back into any decision)
        acc, texts = test_em(tr.model, test)
        rec.update(test_em=acc, n_test=len(test), test_samples=[t[:300] for t in texts[:5]])
    if extra:
        rec.update(extra)
    if save_ckpt:
        p = f"{ODIR}/ckpt/{arm}_seed{seed}.pt"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save({k: v.detach().to("cpu", torch.bfloat16) for k, v in tr.model.state_dict().items()}, p)
        rec["checkpoint"] = p
    assert tr.compute <= H.BUDGET
    dump(rec, f"{ODIR}/runs/{arm}_seed{seed}.json")
    print(f"{arm} seed{seed}: compute {tr.compute} val_acc {rec['val_acc']:.4f} test_em {rec.get('test_em')}", flush=True)
    return rec


def sweep(H, R, data, fam, budget):
    res = []

    def one(lr, ext=False):
        t0 = time.time()
        LIGHT["on"] = True
        tr = run_static(H, data, 1000, fam, lr, budget)
        LIGHT["on"] = False
        ev = H.evaluate(tr.model, data)
        res.append(dict(lr=lr, val_acc=ev["val_acc"], val_loss=ev["val_loss"], secs=round(time.time() - t0, 1), extended=ext,
                        curve_val_loss=[h["val_loss"] for h in tr.history]))
        print(fam, budget, lr, ev, f"{time.time() - t0:.1f}s", "(edge ext)" if ext else "", flush=True)
        del tr; torch.cuda.empty_cache()
    for lr in GRID[fam]:
        one(lr)
    for _ in range(GRID_EXT_MAX):
        lrs = sorted(r["lr"] for r in res)
        b = max(res, key=lambda r: (r["val_acc"], -r["val_loss"]))["lr"]
        if b == lrs[-1]:
            one(lrs[-1] * 2, True)
        elif b == lrs[0]:
            one(lrs[0] / 2, True)
        else:
            break
    return res


def main():
    mode = sys.argv[1]
    H, R, diff = setup()
    tdir = f"{ODIR}/tuning"
    best = lambda sw: max(sw, key=lambda r: (r["val_acc"], -r["val_loss"]))
    if mode == "base":
        data, test = H.load_data(), load_test()
        m = build_model().cuda()
        t0 = time.time()
        ev = evaluate(m, data)
        acc, texts = test_em(m, test)
        dump(dict(model=MODEL_DIR, prompt="Question: <q>\\nAnswer:", decoding=f"greedy, <= {MAX_NEW} new tokens",
                  val_em=ev["val_acc"], val_loss=ev["val_loss"], test_em=acc, n_test=len(test),
                  samples=[t[:400] for t in texts[:8]], secs=round(time.time() - t0, 1), prompt_diff=diff),
             f"{ODIR}/base_model.json")
        print("base", ev, acc, flush=True)
        return
    if mode == "tune":
        fam, kind = sys.argv[2], sys.argv[3]
        data = H.load_data()
        b = H.BUDGET if kind == "full" else H.BUDGET // 2
        dump(dict(family=fam, budget=b, kind=kind, sweep=sweep(H, R, data, fam, b)), f"{tdir}/sweep_{fam}_{kind}.json")
        return
    if mode == "tune_merge":
        tuned = {}
        for f in H.FAMILIES:
            sw = json.load(open(f"{tdir}/sweep_{f}_full.json"))["sweep"]
            b = best(sw)
            tuned[f] = dict(lr=b["lr"], val_acc=b["val_acc"], sweep=sw)
        dump(tuned, f"{tdir}/tuned.json")
        bs = best(json.load(open(f"{tdir}/sweep_adamw_short.json"))["sweep"])
        dump(dict(family="adamw", lr=bs["lr"], wd=H.DEFAULT_WD["adamw"], short_budget=H.BUDGET // 2, budget=H.BUDGET,
                  short_sweep_val_acc=bs["val_acc"], pilot_base_lr=tuned["adamw"]["lr"]), f"{tdir}/transferred_start.json")
        dump(dict(budget=H.BUDGET, epoch_unit=H.EPOCH, bs=BS, grids=GRID, grid_ext_max=GRID_EXT_MAX, tuning_seed=1000,
                  prompt_diff=diff), f"{tdir}/meta.json")
        print(json.dumps({f: (v["lr"], v["val_acc"]) for f, v in tuned.items()}), "short adamw", bs["lr"], bs["val_acc"])
        return
    if mode in ("pilot", "pilot_merge"):
        pdir = f"{tdir}/reg_pilot_v2_parts"
        os.makedirs(pdir, exist_ok=True)
        if mode == "pilot":
            data = H.load_data()
            for i in [int(x) for x in sys.argv[2].split(",")]:
                cfg = PILOT_GRID[i]
                for sd in R.PILOT_SEEDS:
                    t0 = time.time()
                    LIGHT["on"] = True
                    tr, _ = R.run_controlled(data, sd, dict(R.START_TRANSFERRED), R.make_scripted_policy(R.pilot_actions(cfg)))
                    LIGHT["on"] = False
                    ev = H.evaluate(tr.model, data); te = H.evaluate_train_subset(tr.model, data)
                    rec = dict(idx=i, seed=sd, **cfg, actions={str(k): v for k, v in R.pilot_actions(cfg).items()},
                               val_acc=round(ev["val_acc"], 4), val_loss=round(ev["val_loss"], 4),
                               train_subset_acc=round(te["train_eval_acc"], 4), train_subset_loss=round(te["train_eval_loss"], 4),
                               final_acc_gap=round(te["train_eval_acc"] - ev["val_acc"], 4),
                               final_loss_gap=round(ev["val_loss"] - te["train_eval_loss"], 4),
                               compute_used=int(tr.compute), events=tr.events, secs=round(time.time() - t0, 1))
                    dump(rec, f"{pdir}/cfg{i}_seed{sd}.json")
                    print(json.dumps({k: rec[k] for k in ("idx", "seed", "label_smoothing", "wd", "val_acc", "secs")}), flush=True)
                    del tr; torch.cuda.empty_cache()
        ok = R.merge_pilot_v2(pdir)
        if mode == "pilot_merge" and not ok:
            raise SystemExit("pilot parts incomplete")
        return
    if mode == "seed":
        seed, arms = int(sys.argv[2]), sys.argv[3].split(",")
        data, test = H.load_data(), load_test()
        tuned = json.load(open(f"{tdir}/tuned.json"))
        start = dict(R.START_TRANSFERRED)
        for arm in arms:
            t0 = time.time()
            LIGHT["on"] = arm not in ("claude_agent", "rule_based")    # agent-free arms: no generation in curve evals
            extra, ck = {}, arm in ("claude_agent", "frozen_agent")
            if arm.startswith("static_"):
                f = arm[len("static_"):]
                tr = run_static(H, data, seed, f, tuned[f]["lr"], H.BUDGET)
            elif arm == "frozen_agent":
                tr, _ = R.run_controlled(data, seed, start, R.frozen_policy)
            elif arm == "rule_based":
                tr, _ = R.run_controlled(data, seed, start, R.make_rule_policy())
            elif arm == "random_controller":
                tr, _ = R.run_controlled(data, seed, start, R.make_random_policy(seed, tuned))
            elif arm == "scripted_pilot_best":
                pb = R.pilot_best_cfg(R.REG_PILOT_V2)
                tr, _ = R.run_controlled(data, seed, start, R.make_scripted_policy(R.pilot_actions(pb)))
                extra["pilot_cfg"] = pb
            elif arm == "claude_agent":
                os.makedirs(f"{ODIR}/agent_logs", exist_ok=True)
                lp = f"{ODIR}/agent_logs/claude_agent_seed{seed}.jsonl"
                tr, _ = R.run_controlled(data, seed, start, R.make_claude_policy(tuned, f"{SFT_TASK} claude_agent s{seed}",
                                                                                  prov=R.PROV_TRANSFERRED), True, lp)
                extra["decision_log"] = lp
            else:
                raise SystemExit(arm)
            extra["wall_s_train"] = round(time.time() - t0, 1)
            final_record(H, tr, arm, seed, data, test, extra, save_ckpt=ck)
            del tr; torch.cuda.empty_cache()
        return
    raise SystemExit(mode)


if __name__ == "__main__":
    main()
