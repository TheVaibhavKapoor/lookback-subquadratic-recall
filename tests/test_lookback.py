import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lookback import task  # noqa: E402
from lookback.model import Config, forward, init, linear_mix, linear_recurrent, masks, softmax_mix, taylor  # noqa: E402


def test_mqar_targets_are_the_paired_values():
    tok, tgt = task.batch(np.random.default_rng(0), 8, 64, 8)
    for s in range(8):
        pairs = {tok[s, 2 * i]: tok[s, 2 * i + 1] for i in range(8)}
        q = np.flatnonzero(tgt[s] != task.IGNORE)
        assert len(q) == 8 and q.min() >= 16
        for i in q:
            assert pairs[tok[s, i]] == tgt[s, i]


def test_taylor_map_approximates_exp_of_dot_product():
    x, y = np.random.default_rng(1).normal(size=(2, 8)) * 0.3
    approx = float(taylor(jnp.asarray(x)) @ taylor(jnp.asarray(y)))
    z = x @ y / np.sqrt(8)
    assert abs(approx - (1 + z + z * z / 2)) < 1e-5


def test_linear_attention_parallel_equals_recurrent():
    cfg = Config("linear", vocab=10, T=32, f=4)
    p = init(cfg, jax.random.PRNGKey(0))["layers"][0]["lin"]
    x = jax.random.normal(jax.random.PRNGKey(1), (32, cfg.d))
    causal, _ = masks(32, 32)
    np.testing.assert_allclose(linear_mix(p, x, causal), linear_recurrent(p, x), rtol=2e-4, atol=2e-5)


def test_window_sees_only_the_last_w_positions():
    _, local = masks(10, 3)
    assert local[5].tolist() == [False] * 3 + [True] * 3 + [False] * 4


def test_no_mixer_sees_the_future():
    for mixer, kw in [("softmax", {}), ("window", {"w": 4}), ("linear", {"f": 4}), ("hybrid", {"f": 4, "w": 4})]:
        cfg = Config(mixer, vocab=task.VOCAB, T=16, **kw)
        p = init(cfg, jax.random.PRNGKey(0))
        a = np.random.default_rng(0).integers(0, task.VOCAB, (1, 16))
        b = a.copy()
        b[0, 10:] = (b[0, 10:] + 7) % task.VOCAB
        np.testing.assert_allclose(forward(cfg, p, a)[0, :10], forward(cfg, p, b)[0, :10], atol=1e-5)


def test_state_sizes_match_the_preregistration():
    T = 128
    assert Config("softmax", 1, T).state_size() == 16384
    assert Config("window", 1, T, w=64).state_size() == 8192
    assert Config("linear", 1, T, f=16).state_size() == 17745
    assert Config("hybrid", 1, T, f=8, w=16).state_size() == 6793
