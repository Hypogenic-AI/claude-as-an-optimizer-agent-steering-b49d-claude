"""Shared helpers for the generalization study (frozen v9 agent, new tasks).

The agent is used EXACTLY as at commit b275b7e (src/run_arms.py + src/harness.py, the v9 design): same system prompt,
probe help, decision memory, pilot-table rendering, gap readout, race tool, decision cadence, compute accounting and
parsing. A new task only replaces (a) the task adapter inside the harness (data, model, augmentation, evaluation) and
(b) the handful of FACTUAL strings in the prompt that name the task or its numbers (dataset name, steps per race branch,
batch size, augmentation description, ...). patch_prompt() asserts that every replaced string exists verbatim, so the
diff between the CIFAR-10 prompt and a task prompt is exactly the documented substitution list (saved per task).
"""
import json, os, sys

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC)


def patch_prompt(R, subs, report_subs=(), prov=None):
    """Apply factual substitutions to the frozen prompt pieces of run_arms (module R).
    subs: [(old, new)] applied to SYSTEM_T and PROBE_HELP; report_subs: [(old, new)] applied to every rendered report."""
    for old, new in subs:
        hit = False
        for name in ("SYSTEM_T", "PROBE_HELP", "FINAL_HELP", "FINAL_HELP_NO_CKPT", "FINAL_PROBE_HELP"):
            s = getattr(R, name)
            if old in s:
                setattr(R, name, s.replace(old, new)); hit = True
        assert hit, f"prompt substitution target not found: {old!r}"
    R.SYSTEM = R.system_prompt(prov or R.PROV_TRANSFERRED)
    if report_subs:
        orig = R.report

        def report(*a, **k):
            txt = orig(*a, **k)
            for old, new in report_subs:
                assert old in txt, f"report substitution target not found: {old!r}"
                txt = txt.replace(old, new)
            return txt
        report._orig = orig
        R.report = report
    return dict(prompt_subs=[list(x) for x in subs], report_subs=[list(x) for x in report_subs])


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1)
