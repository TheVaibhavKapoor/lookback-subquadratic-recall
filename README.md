<p align="center">
  <img src="assets/logo.svg" alt="Lookback" width="600">
</p>

<p align="center">
  <b>Sub-quadratic models keep a fixed-size memory and lose on recall. Should that memory be a sliding window, linear attention, or a mix?<br>Two pre-registered studies: the hybrid did not win, and at small training budgets "recall" mostly measures how fast a model learns.</b>
</p>

<p align="center">
  <a href="paper/paper.pdf"><img alt="Paper" src="https://img.shields.io/badge/paper-PDF-F59E0B"></a>
  <a href="https://colab.research.google.com/github/TheVaibhavKapoor/lookback-subquadratic-recall/blob/main/notebooks/lookback_colab_demo.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="paper/PREREGISTRATION.md"><img alt="Pre-registered" src="https://img.shields.io/badge/hypotheses-pre--registered%20(x2)-60A5FA"></a>
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-111827">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3D6FB6">
  <img alt="Tests" src="https://img.shields.io/badge/tests-6%20passing-2EA043">
  <img alt="JAX" src="https://img.shields.io/badge/JAX-CPU-F59E0B">
</p>

<p align="center">
  <a href="assets/lookback-explainer.mp4"><img src="assets/lookback-explainer.jpg" width="720" alt="Watch the narrated explainer"></a><br>
  <sub>▶ <a href="assets/lookback-explainer.mp4">Watch the narrated explainer</a> · <a href="assets/lookback-teaser.mp4">teaser</a></sub>
</p>

---

## The problem: quadratic attention and fixed-state recall

Softmax attention compares every token with every earlier token. Its compute grows with the square of the length, and its decode-time KV cache grows with every token. Linear attention, state-space models and sliding windows keep a **fixed-size state** instead, but they are worse at *recall*: retrieving something seen earlier in the context. Zoology traced most of the language-modelling gap between attention and efficient models to recall. Based proposed mixing a window with linear attention.

If the state can't grow, how should it be spent? On exact recent tokens (a window), a lossy summary of everything (linear attention), or both?

This is problem **#7** in my series on 100 open problems in AI.

## What we found

Two-layer models of width 64 on **multi-query associative recall (MQAR)**: the context lists key-value pairs, then asks for the values of earlier keys. Everything trains on a laptop CPU.

**Study 1 (pre-registered; T = 128, 2,000 steps): the positive control failed.**
Every model, full softmax attention included, ended at about 1/N accuracy: 11.3%, 5.8% and 3.5% at N = 8, 16 and 32. They learned that the answer is *some* value from the context, not which one. The pre-registered hybrid "win" (+1.1 to +1.8 points, all CIs above zero) is between models that learned nothing, so we don't interpret it.

**Why:** MQAR training sits on a long plateau, then drops suddenly. With 2 pairs, the loss stayed at ln 2 for 2,500 steps. Study 1's budget ended on the plateau.

**Study 2 (pre-registered before any of its runs; T = 64, N = 8, 12,000 steps):**

| Model | State per layer | Recall accuracy |
|---|---:|---:|
| **softmax attention** | 8,192 | **100.0%** |
| window-32 | 4,096 | 17.9% |
| linear-8 | 4,745 | 13.7% |
| hybrid-4-8 (linear + window) | 2,389 | 13.7% |
| hybrid-8-16 | 6,793 | 13.5% |
| linear-4 | 1,365 | 13.9% |
| window-16 | 2,048 | 7.5% |
| *chance among the 8 in-context values* | | *12.5%* |

* ✅ **B1:** the softmax reference learns the task (100%).
* ❌ **B2 (main):** the hybrid does **not** beat either pure form. hybrid-4-8 vs window-32: **−4.2 points** [−4.5, −3.8]. vs linear-8: −0.03 [−0.25, +0.22].
* ❌ **B3:** the same for hybrid-8-16 (−4.3 vs window-32; tie with linear-8).
* 🔍 **Exploratory:** accuracy does not rise with state size (Spearman −0.09).

**The takeaway is about method.** With two layers, a 32-token window can reach almost the whole 64-token sequence, so memory was not the limit. Softmax escaped the plateau within the budget, and the fixed-state models did not. At small budgets, a recall benchmark ranks models by how fast they learn before it ranks what they can store. Report learning curves, and check that the attention baseline has learned before you compare anything else.

<p align="center"><img src="paper/figures/fig4_study2.png" width="680" alt="Study 2: softmax solves MQAR; every fixed-state model stays near chance"></p>

Full details are in the [paper](paper/paper.pdf) ([markdown](paper/paper.md)).

## Use it

There is no drop-in tool for Claude Code or Codex here. This is a question about model architecture, and the answer is a negative result about method. If you study sub-quadratic models, the codebase is a small, tested starting point:

```python
from lookback import task, train
from lookback.model import Config

cfg = Config(mixer="hybrid", f=8, w=16, vocab=task.VOCAB, T=64)   # or softmax / window / linear
params, loss, secs = train.train(cfg, n_pairs=8, lr=3e-3, seed=0, steps=12_000, log=print)
acc = train.evaluate(cfg, params, *task.fixed_set(seed=1, size=500, T=64, n_pairs=8)).mean()
```

`lookback.model.linear_recurrent` is the constant-state recurrent form of linear attention. A test checks that it matches the parallel form.

## Reproduce every number (CPU)

```bash
git clone https://github.com/TheVaibhavKapoor/lookback-subquadratic-recall
cd lookback-subquadratic-recall
pip install -r requirements.txt
python -m pytest -q tests                  # 6 tests
python scripts/run_experiments.py          # study 1: 72 runs, about 2 hours with 2 processes
python scripts/run_study2.py               # study 2: 10 runs, about 3 hours with 2 processes
python scripts/make_figures.py             # paper/figures/*.png and paper/tables.md
```

Every run saves its per-sequence test accuracies to `results/runs/` (study 1) and `results/study2/`. Interrupted runs resume. The [Colab notebook](notebooks/lookback_colab_demo.ipynb) trains softmax and a window on a free CPU, so you can watch the plateau.

## Repository

```
lookback/        model.py (softmax / window / linear / hybrid mixers in JAX), task.py (MQAR), train.py
scripts/         run_experiments.py (study 1), run_study2.py (study 2), make_figures.py
paper/           paper.md / .pdf, PREREGISTRATION.md, PREREGISTRATION_AMENDMENT.md, figures/
literature/      review of 5 key papers on recall in efficient models
results/         results.json, study2.json, per-run accuracies
notebooks/       Colab demo
video/           script and source for the explainer video
```

## Citation

```bibtex
@misc{kapoor2026lookback,
  title  = {Lookback: Spending a Fixed State Budget on Recall. Window, Linear Attention, or Both?},
  author = {Kapoor, Vaibhav},
  year   = {2026},
  url    = {https://github.com/TheVaibhavKapoor/lookback-subquadratic-recall}
}
```

MIT licence. Part of a series working through 100 open problems in AI, one at a time.
