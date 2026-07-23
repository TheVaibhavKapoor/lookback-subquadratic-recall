# Pre-registration amendment: Lookback, study 2

Written after study 1 (`PREREGISTRATION.md`) finished and before any run of study 2.

## Why a second study
In study 1, every model, including the full-softmax reference, stayed at chance among the in-context
values (about 1/N accuracy). The positive control (H1: softmax ≥ 90%) failed, so the comparisons of
study 1 cannot be interpreted. They will be reported as they came out.

What the author has seen since then. All diagnostic runs used softmax attention only and the training seed 0:
* T = 128, N = 8: 13.4% after 10,000 steps (lr 3e-3), and 13.5% after 6,000 steps (lr 1e-2).
* T = 32, N = 2: 68% after 3,000 steps. The loss sat at ln 2 until about step 2,500, then fell.
* T = 64, N = 8: 52% after 6,000 steps (lr 3e-3). The loss fell sharply after about step 4,500.

So MQAR training goes through a long plateau and then a sudden drop. Study 1's budget (2,000 steps at T = 128)
ended inside the plateau. No window, linear or hybrid model has been trained under the study-2 settings.

## Design (changes from study 1 in bold)
* **T = 64, N = 8.** Same vocabulary, model width, depth, optimizer and clipping as study 1.
* **12,000 steps**, 200 warm-up steps then cosine decay, batch 32, **learning rate 3e-3 for every model (no sweep)**.
* Test set: 2,000 sequences from a seed never used in training (the same test seed rule as study 1).
* Models and decode state per layer at T = 64 (stored values):

| Model | State |
|---|---|
| softmax (reference) | 8,192 |
| window-16 / window-32 | 2,048 / 4,096 |
| linear-4 / linear-8 | 1,365 / 4,745 |
| hybrid-4-8 / hybrid-8-16 | 2,389 / 6,793 |

* Seed 0 for every model. **Seeds 1 for hybrid-4-8, window-32 and linear-8.** Their accuracy is the mean over two seeds.

## Hypotheses
* **B1 (positive control).** Softmax reaches ≥ 80% test accuracy. If it does not, B2 and B3 are reported but not interpreted.
* **B2 (main: mixing beats either pure form with less state).** hybrid-4-8 (2.4k values) is more accurate than
  window-32 (4.1k) **and** than linear-8 (4.7k). Paired bootstrap over the 2,000 test sequences (2,000 resamples) of the
  seed-averaged per-sequence accuracy; the 95% CI of each difference must exclude 0.
* **B3.** hybrid-8-16 (6.8k) is more accurate than window-32 and than linear-8 (seed 0 only, same test).

## Not planned in advance
Other T, N or budgets; learning-rate sweeps; per-position analyses. These are exploratory.
