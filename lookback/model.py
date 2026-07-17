"""A two-layer language model with a choice of sequence mixer, in JAX.

Mixers (all causal):
  softmax(T)        full attention, O(T^2); decode state grows with T
  window(w)         softmax attention over the last w positions
  linear(f)         linear attention with the 2nd-order Taylor feature map of Based
  hybrid(f, w)      linear(f) + window(w), outputs summed

Training uses the parallel (masked, O(T^2)) form of every mixer. `linear_recurrent`
gives the constant-state recurrent form; a test checks that the two agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class Config:
    mixer: str                 # "softmax" | "window" | "linear" | "hybrid"
    vocab: int
    T: int
    d: int = 64
    layers: int = 2
    f: int = 0                 # linear-attention feature dim
    w: int = 0                 # window size

    def state_size(self) -> int:
        """Decode-time state per layer, in stored values."""
        lin = (1 + self.f + self.f ** 2) * (self.d + 1) if self.mixer in ("linear", "hybrid") else 0
        win = 2 * self.w * self.d if self.mixer in ("window", "hybrid") else 0
        full = 2 * self.T * self.d if self.mixer == "softmax" else 0
        return lin + win + full

    @property
    def name(self) -> str:
        return {"softmax": "softmax", "window": f"window-{self.w}", "linear": f"linear-{self.f}",
                "hybrid": f"hybrid-{self.f}-{self.w}"}[self.mixer]


def _dense(key, n_in, n_out):
    return {"w": jax.random.normal(key, (n_in, n_out)) * (1.0 / np.sqrt(n_in)), "b": jnp.zeros(n_out)}


def init(cfg: Config, key) -> dict:
    ks = iter(jax.random.split(key, 8 + 12 * cfg.layers))
    p = {"tok": jax.random.normal(next(ks), (cfg.vocab, cfg.d)) * 0.02,
         "pos": jax.random.normal(next(ks), (cfg.T, cfg.d)) * 0.02,
         "ln_f": {"g": jnp.ones(cfg.d), "b": jnp.zeros(cfg.d)},
         "layers": []}
    for _ in range(cfg.layers):
        L = {"ln1": {"g": jnp.ones(cfg.d), "b": jnp.zeros(cfg.d)},
             "ln2": {"g": jnp.ones(cfg.d), "b": jnp.zeros(cfg.d)},
             "mlp1": _dense(next(ks), cfg.d, 2 * cfg.d), "mlp2": _dense(next(ks), 2 * cfg.d, cfg.d)}
        if cfg.mixer in ("softmax", "window", "hybrid"):
            L["att"] = {"qkv": _dense(next(ks), cfg.d, 3 * cfg.d), "o": _dense(next(ks), cfg.d, cfg.d)}
        if cfg.mixer in ("linear", "hybrid"):
            L["lin"] = {"qk": _dense(next(ks), cfg.d, 2 * cfg.f), "v": _dense(next(ks), cfg.d, cfg.d),
                        "o": _dense(next(ks), cfg.d, cfg.d)}
        p["layers"].append(L)
    return p


def _ln(p, x):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5) * p["g"] + p["b"]


def _lin(p, x):
    return x @ p["w"] + p["b"]


def taylor(x):
    """2nd-order Taylor feature map of exp(q.k / sqrt(f)) (Based): [1, x/f^.25, (x x^T)/(sqrt(2) f^.5)]."""
    f = x.shape[-1]
    x2 = (x[..., :, None] * x[..., None, :]).reshape(*x.shape[:-1], f * f)
    return jnp.concatenate([jnp.ones(x.shape[:-1] + (1,)), x / f ** 0.25, x2 / (np.sqrt(2) * f ** 0.5)], -1)


def masks(T: int, w: int):
    i, j = np.arange(T)[:, None], np.arange(T)[None, :]
    causal = j <= i
    return jnp.asarray(causal), jnp.asarray(causal & (i - j < w))


def softmax_mix(p, x, mask):
    d = x.shape[-1]
    q, k, v = jnp.split(_lin(p["qkv"], x), 3, -1)
    s = (q @ jnp.swapaxes(k, -1, -2)) / np.sqrt(d)
    s = jnp.where(mask, s, -1e9)
    return _lin(p["o"], jax.nn.softmax(s, -1) @ v)


def linear_mix(p, x, causal):
    q, k = jnp.split(_lin(p["qk"], x), 2, -1)
    v = _lin(p["v"], x)
    fq, fk = taylor(q), taylor(k)
    a = jnp.where(causal, fq @ jnp.swapaxes(fk, -1, -2), 0.0)
    out = (a @ v) / (a.sum(-1, keepdims=True) + 1e-6)
    return _lin(p["o"], out)


def linear_recurrent(p, x):
    """Same output as linear_mix, computed step by step with a state that does not grow with T."""
    q, k = jnp.split(_lin(p["qk"], x), 2, -1)
    v = _lin(p["v"], x)
    fq, fk = taylor(q), taylor(k)

    def step(carry, inp):
        S, z = carry
        fqt, fkt, vt = inp
        S = S + fkt[:, None] * vt[None, :]
        z = z + fkt
        return (S, z), (fqt @ S) / (fqt @ z + 1e-6)

    D = fq.shape[-1]
    _, out = jax.lax.scan(step, (jnp.zeros((D, v.shape[-1])), jnp.zeros(D)), (fq, fk, v))
    return _lin(p["o"], out)


def forward(cfg: Config, p: dict, tokens):
    causal, local = masks(cfg.T, cfg.w if cfg.w else cfg.T)
    x = p["tok"][tokens] + p["pos"][None, : tokens.shape[1]]
    for L in p["layers"]:
        h = _ln(L["ln1"], x)
        mix = 0.0
        if cfg.mixer == "softmax":
            mix = softmax_mix(L["att"], h, causal)
        if cfg.mixer in ("window", "hybrid"):
            mix = mix + softmax_mix(L["att"], h, local)
        if cfg.mixer in ("linear", "hybrid"):
            mix = mix + linear_mix(L["lin"], h, causal)
        x = x + mix
        h = _ln(L["ln2"], x)
        x = x + _lin(L["mlp2"], jax.nn.gelu(_lin(L["mlp1"], h)))
    return _ln(p["ln_f"], x) @ p["tok"].T
