"""Study 2 (PREREGISTRATION_AMENDMENT.md): T = 64, N = 8, 12,000 steps, lr 3e-3.

Each run is saved to results/study2/<name>_s<seed>.npz; an interrupted run resumes.
  python scripts/run_study2.py              # train (about 3 CPU-hours with 2 processes)
  python scripts/run_study2.py --analyse    # rebuild results/study2.json
Env: LOOKBACK_PROCS (default 2).
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lookback import task  # noqa: E402
from lookback.model import Config  # noqa: E402

T, N, STEPS, LR = 64, 8, 12_000, 3e-3
MODELS = [dict(mixer="softmax"), dict(mixer="window", w=16), dict(mixer="window", w=32),
          dict(mixer="linear", f=4), dict(mixer="linear", f=8),
          dict(mixer="hybrid", f=4, w=8), dict(mixer="hybrid", f=8, w=16)]
EXTRA_SEED = ("hybrid-4-8", "window-32", "linear-8")
OUT = ROOT / "results" / "study2"


def cfg_of(kw):
    return Config(vocab=task.VOCAB, T=T, **kw)


def job(args):
    kw, seed = args
    from lookback import train
    cfg = cfg_of(kw)
    out = OUT / f"{cfg.name}_s{seed}.npz"
    if out.exists():
        return str(out)
    test = task.fixed_set(train.TEST_SEED + 1000 + N, 2000, T, N)
    p, loss, secs = train.train(cfg, N, LR, seed, steps=STEPS, log=lambda m: print(m, flush=True))
    if not np.isfinite(loss):
        print(f"DIVERGED {cfg.name} seed={seed}", flush=True)
    np.savez(out, test=train.evaluate(cfg, p, *test), final_loss=loss, seconds=secs, state=cfg.state_size())
    print(f"done {out.name} acc {train.evaluate(cfg, p, *test).mean():.3f} ({secs:.0f}s)", flush=True)
    return str(out)


def acc(name):
    runs = sorted(OUT.glob(f"{name}_s*.npz"))
    return np.mean([np.load(r)["test"] for r in runs], 0), len(runs)


def boot(a, b, B=2000, seed=7):
    rng = np.random.default_rng(seed)
    d = a - b
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return {"diff": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def analyse():
    names = [cfg_of(kw).name for kw in MODELS]
    A = {n: acc(n) for n in names}
    res = {"accuracy": {n: {"acc": float(a.mean()), "seeds": k, "state": cfg_of(kw).state_size()}
                        for (n, (a, k)), kw in zip(A.items(), MODELS)}}
    res["B1"] = {"softmax_acc": res["accuracy"]["softmax"]["acc"],
                 "supported": res["accuracy"]["softmax"]["acc"] >= 0.80}
    for hyp, h in (("B2", "hybrid-4-8"), ("B3", "hybrid-8-16")):
        r = {f"{h}_minus_{o}": boot(A[h][0], A[o][0]) for o in ("window-32", "linear-8")}
        r["supported"] = all(v["diff"] > 0 and v["ci"][0] > 0 for v in r.values())
        res[hyp] = r
    from scipy.stats import spearmanr
    fixed = [n for n in names if n != "softmax"]
    res["exploratory_spearman_state_acc"] = float(spearmanr([res["accuracy"][n]["state"] for n in fixed],
                                                            [res["accuracy"][n]["acc"] for n in fixed])[0])
    (ROOT / "results" / "study2.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main():
    if "--analyse" in sys.argv:
        return analyse()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(kw, 0) for kw in MODELS] + [(kw, 1) for kw in MODELS if cfg_of(kw).name in EXTRA_SEED]
    with get_context("spawn").Pool(int(os.environ.get("LOOKBACK_PROCS", 2))) as pool:
        for r in pool.imap_unordered(job, jobs):
            pass
    print("study 2 finished", flush=True)
    analyse()


if __name__ == "__main__":
    main()
