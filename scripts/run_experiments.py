"""Train and evaluate every pre-registered model; then write results/results.json.

Each run is saved to results/runs/<name>_N<n>_lr<lr>_s<seed>.npz (per-sequence accuracies on
the validation and test sets), so an interrupted run resumes where it stopped.

  python scripts/run_experiments.py              # everything (several CPU-hours)
  python scripts/run_experiments.py --analyse    # only rebuild results.json from saved runs
Env: LOOKBACK_PROCS (parallel processes, default 2).
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lookback import task  # noqa: E402
from lookback.model import Config  # noqa: E402

T, NS, LRS = 128, (8, 16, 32), (1e-3, 3e-3)
MODELS = ([dict(mixer="softmax")] + [dict(mixer="window", w=w) for w in (16, 32, 64)]
          + [dict(mixer="linear", f=f) for f in (4, 8, 16)]
          + [dict(mixer="hybrid", f=f, w=w) for f, w in ((4, 8), (8, 16), (16, 32))])
H3 = ("hybrid-8-16", "window-64", "linear-16")
RUNS = ROOT / "results" / "runs"
B, RNG = 2000, np.random.default_rng(7)


def cfg_of(kw):
    return Config(vocab=task.VOCAB, T=T, **kw)


def path(name, n, lr, seed):
    return RUNS / f"{name}_N{n}_lr{lr:g}_s{seed}.npz"


def job(args):
    kw, n, lr, seed = args
    from lookback import train
    cfg = cfg_of(kw)
    out = path(cfg.name, n, lr, seed)
    if out.exists():
        return str(out)
    val = task.fixed_set(train.VAL_SEED + n, 1000, T, n)
    test = task.fixed_set(train.TEST_SEED + n, 2000, T, n)
    p, loss, secs = train.train(cfg, n, lr, seed, log=lambda m: print(m, flush=True))
    if not np.isfinite(loss):
        print(f"DIVERGED {cfg.name} N={n} lr={lr} seed={seed}", flush=True)
    np.savez(out, val=train.evaluate(cfg, p, *val), test=train.evaluate(cfg, p, *test),
             final_loss=loss, seconds=secs, state=cfg.state_size())
    print(f"done {out.name} ({secs:.0f}s)", flush=True)
    return str(out)


def best_lr(name, n):
    accs = {lr: np.load(path(name, n, lr, 0))["val"].mean() for lr in LRS if path(name, n, lr, 0).exists()}
    finite = {lr: a for lr, a in accs.items() if np.isfinite(a)}
    return max(finite, key=finite.get) if finite else None


def run(jobs, procs):
    if not jobs:
        return
    with get_context("spawn").Pool(procs) as pool:
        for _ in pool.imap_unordered(job, jobs):
            pass


def boot_ci(x):
    idx = RNG.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def analyse():
    res = {"T": T, "Ns": NS, "lrs": LRS, "models": {}}
    acc = {}
    for kw in MODELS:
        cfg = cfg_of(kw)
        res["models"][cfg.name] = {"state": cfg.state_size(), "by_N": {}}
        for n in NS:
            lr = best_lr(cfg.name, n)
            seeds = [s for s in (0, 1, 2) if lr is not None and path(cfg.name, n, lr, s).exists()]
            runs = [np.load(path(cfg.name, n, lr, s)) for s in seeds]
            per_seq = np.mean([r["test"] for r in runs], 0) if runs else None
            acc[(cfg.name, n)] = per_seq
            res["models"][cfg.name]["by_N"][str(n)] = {
                "lr": lr, "seeds": seeds,
                "test_acc": float(per_seq.mean()) if runs else None,
                "test_acc_ci": boot_ci(per_seq) if runs else None,
                "test_acc_per_seed": [float(r["test"].mean()) for r in runs],
                "val_acc_by_lr": {f"{l:g}": float(np.load(path(cfg.name, n, l, 0))["val"].mean())
                                  for l in LRS if path(cfg.name, n, l, 0).exists()},
                "train_seconds": [float(r["seconds"]) for r in runs]}
    M = res["models"]
    fixed = [m for m in M if m != "softmax"]
    pure = [m for m in fixed if not m.startswith("hybrid")]
    n_max = str(max(NS))
    ok = lambda m, n: M[m]["by_N"][n]["test_acc"] is not None  # noqa: E731
    if all(ok("softmax", str(n)) for n in NS) and all(ok(m, n_max) for m in pure):
        res["H1"] = {"softmax_min_acc": min(M["softmax"]["by_N"][str(n)]["test_acc"] for n in NS),
                     "pure_fixed_max_acc_at_Nmax": max(M[m]["by_N"][n_max]["test_acc"] for m in pure)}
        res["H1"]["supported"] = bool(res["H1"]["softmax_min_acc"] >= 0.9 and res["H1"]["pure_fixed_max_acc_at_Nmax"] < 0.6)
    if all(ok(m, n_max) for m in fixed):
        rho = spearman(np.array([M[m]["state"] for m in fixed]), np.array([M[m]["by_N"][n_max]["test_acc"] for m in fixed]))
        res["H2"] = {"spearman_state_vs_acc_at_Nmax": rho, "supported": bool(rho >= 0.7)}
    h3 = {}
    for n in NS[1:]:
        a = acc.get((H3[0], n))
        for other in H3[1:]:
            b = acc.get((other, n))
            if a is not None and b is not None:
                d = a - b
                h3[f"N{n}_{H3[0]}_minus_{other}"] = {"diff": float(d.mean()), "ci": boot_ci(d)}
    if len(h3) == 4:
        h3["supported"] = bool(all(v["ci"][0] > 0 for v in h3.values()))
    res["H3"] = h3
    (ROOT / "results" / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("H1", "H2", "H3") if k in res}, indent=1))


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    procs = int(os.environ.get("LOOKBACK_PROCS", 2))
    if "--analyse" not in sys.argv:
        t0 = time.time()
        # stage 1: learning-rate sweep, seed 0, every model and N (H3 models first)
        order = sorted(MODELS, key=lambda kw: cfg_of(kw).name not in H3)
        run([(kw, n, lr, 0) for kw in order for n in NS for lr in LRS], procs)
        # stage 2: two more seeds for the H3 models at N = 16, 32, at the chosen rate
        run([(kw, n, best_lr(cfg_of(kw).name, n), s) for kw in MODELS if cfg_of(kw).name in H3
             for n in NS[1:] for s in (1, 2)], procs)
        print(f"all runs finished in {time.time() - t0:.0f}s", flush=True)
    analyse()


if __name__ == "__main__":
    main()
