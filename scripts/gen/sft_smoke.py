"""SFT smoke (Slurm only): timing of full-eval training, ckpt/rollback/average/race/fork mechanics on the 0.5B model."""
import sys, time, json, torch
sys.path.insert(0, "src/gen"); import sft
H, R, _ = sft.setup()
data = H.load_data()
t0 = time.time(); tr = H.Trainer(data, 0, "adamw", 1e-5, 0.0); print("init", time.time() - t0, flush=True)
t0 = time.time(); tr.train_until(H.EPOCH); print("1 unit train+full log", time.time() - t0, tr.history[-1], flush=True)
t0 = time.time(); ev = H.evaluate(tr.model, data); print("cached eval", time.time() - t0, flush=True)
ck = tr.save_ckpt(); print("ckpt", ck["val_acc"], torch.cuda.max_memory_allocated() / 1e9, flush=True)
sft.LIGHT["on"] = True; t0 = time.time(); tr.train_until(2 * H.EPOCH); print("1 unit light", time.time() - t0, flush=True); sft.LIGHT["on"] = False
tr.save_ckpt()
p = tr.probe_lookahead(5, lr=2e-5); print("lookahead", p, flush=True)
p = tr.probe_average(["ck0"], True); print("average_eval", p, flush=True)
tr.apply({"type": "set_averaging", "mode": "ema", "decay": 0.9})
t0 = time.time(); r = tr.race(1, ["continue", {"type": "set_regularization", "label_smoothing": 0.1}], 1); print("race", time.time() - t0, json.dumps(r)[:600], flush=True)
print("mem", torch.cuda.max_memory_allocated() / 1e9, flush=True)
a = tr.apply({"type": "adopt_race", "index": 1}); print("adopt", a, tr.compute, tr.race_discarded, flush=True)
tr.apply({"type": "rollback", "checkpoint": "ck1"}); print("rollback ok", flush=True)
rep = R.report(tr, {"adamw": {"lr": 1e-5, "val_acc": 0.3}, "lion": {"lr": 2e-6, "val_acc": 0.3}}, True, False, R.PROV_TRANSFERRED, 1)
print(rep[:3000], flush=True)
fin = tr.finalize({"final": "averaging", "bn": "recompute"}); print("final", fin, tr.compute, flush=True)
t0 = time.time(); test = sft.load_test(); acc, txt = sft.test_em(tr.model, test); print("test_em", acc, time.time() - t0, txt[:2], flush=True)
