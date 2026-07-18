"""Train one model on MQAR and evaluate it (per-sequence accuracy on a fixed set)."""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import task
from .model import Config, forward, init

BATCH, STEPS, WARMUP, WD = 32, 2000, 200, 0.1
VAL_SEED, TEST_SEED = 10_001, 20_002          # never used as training seeds


def loss_and_acc(cfg, p, tokens, targets):
    logits = forward(cfg, p, tokens)
    m = targets != task.IGNORE
    t = jnp.where(m, targets, 0)
    lp = jax.nn.log_softmax(logits, -1)
    nll = -jnp.take_along_axis(lp, t[..., None], -1)[..., 0]
    loss = (nll * m).sum() / m.sum()
    hit = (logits.argmax(-1) == t) & m
    return loss, hit.sum(1) / m.sum(1)        # per-sequence accuracy


def train(cfg: Config, n_pairs: int, lr: float, seed: int, steps: int = STEPS, log=None):
    rng = np.random.default_rng(seed)
    p = init(cfg, jax.random.PRNGKey(seed))
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, min(WARMUP, steps // 2), steps)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=WD))
    state = opt.init(p)

    @jax.jit
    def step(p, state, tokens, targets):
        (loss, _), g = jax.value_and_grad(lambda q: loss_and_acc(cfg, q, tokens, targets), has_aux=True)(p)
        upd, state = opt.update(g, state, p)
        return optax.apply_updates(p, upd), state, loss

    t0 = time.time()
    for i in range(steps):
        tokens, targets = task.batch(rng, BATCH, cfg.T, n_pairs)
        p, state, loss = step(p, state, tokens, targets)
        if log and (i + 1) % 500 == 0:
            log(f"  {cfg.name} N={n_pairs} lr={lr} seed={seed} step {i + 1} loss {float(loss):.3f} ({time.time() - t0:.0f}s)")
    return p, float(loss), time.time() - t0


def evaluate(cfg: Config, p, tokens, targets, chunk: int = 250) -> np.ndarray:
    f = jax.jit(lambda q, a, b: loss_and_acc(cfg, q, a, b)[1])
    return np.concatenate([np.asarray(f(p, tokens[i:i + chunk], targets[i:i + chunk]))
                           for i in range(0, len(tokens), chunk)])
