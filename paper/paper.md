---
title: "Lookback: Spending a Fixed State Budget on Recall — Window, Linear Attention, or Both?"
author: "Vaibhav Kapoor"
abstract: |
  Sub-quadratic sequence mixers keep a fixed-size state and are known to lag softmax attention on recall. We ask how a fixed state budget is best spent: on a sliding window of exact keys and values, on a global linear-attention state, or on a Based-style mix of the two. Our test is multi-query associative recall (MQAR) with two-layer models small enough to train on a laptop CPU, and the hypotheses were pre-registered. **Study 1 failed its positive control.** At T = 128 with 2,000 training steps, every model, full softmax attention included, stayed at about 1/N accuracy (11.3%, 5.8% and 3.5% at N = 8, 16 and 32). They learned to output *some* value from the context, not the right one. The hybrid's pre-registered "win" (+1.1 to +1.8 points, all CIs above zero) is therefore a difference between models that had not learned the task, and we do not interpret it. Diagnostic runs showed why: MQAR training sits on a long plateau and then drops suddenly, and study 1's budget ended inside the plateau. **Study 2** was pre-registered before any of its runs, at T = 64, N = 8 and 12,000 steps. Softmax attention reached **100%**, but every fixed-state model stayed near chance (7.5–17.9%; chance among in-context values is 12.5%). **The hybrid did not beat either pure form.** It was 4.2 points worse than a sliding window with more state (95% CI [−4.5, −3.8]) and tied with linear attention (−0.03 [−0.25, +0.22]). Accuracy did not rise with state size (Spearman −0.09). With two layers, a 32-token window can reach nearly every position of a 64-token sequence, so the gap is not a capacity limit. At a fixed training budget, softmax attention escapes the recall plateau and the fixed-state mixers do not yet. Comparisons of recall *capacity* at small training budgets therefore measure *optimization speed* first, and studies of fixed-state recall must report training budgets and learning curves. We release the code, every run's per-sequence accuracies, both pre-registrations and a Colab notebook.
---

# 1. Problem statement

Softmax attention compares every token with every earlier token. Its compute grows with the square of the sequence length, and at decode time it keeps a key-value cache that grows with every token. Sub-quadratic alternatives (linear attention, state-space models, sliding windows) keep a **fixed-size state** instead. They are cheaper to run on long inputs, but they lose on tasks that need to *recall* something seen earlier in the context. Zoology [2] traced 82% of the perplexity gap between gated-convolution models and attention to such recall, and RULER [5] found non-transformer models "still lag behind Transformer by large margins" on long-context retrieval.

If the state cannot grow, the design question is how to spend it. A **sliding window** stores the last *w* keys and values exactly: perfect recall nearby, nothing beyond. **Linear attention** folds the whole history into one matrix: it reaches back arbitrarily far, but lossily. Based [3] combines the two and reports a recall–throughput trade-off governed by state size. It does not report a controlled comparison at a *matched* budget: the same number of stored values spent on a pure window, on pure linear attention, or on a mix.

We ask:

* **Q1.** Does the recall gap between full attention and fixed-state mixers appear in a small, fully controlled setting?
* **Q2.** Across fixed-state mixers, does recall track the size of the state?
* **Q3 (main).** At a comparable or smaller budget, does a window + linear-attention hybrid recall better than either pure form?

# 2. Hypotheses (pre-registered)

The hypotheses, task, models, training budget and tests of study 1 were written down before any model was trained ([`PREREGISTRATION.md`](PREREGISTRATION.md)). The only earlier runs were 20–40-step smoke tests to time the training loop, without printing loss or accuracy. Study 2 has its own pre-registration ([`PREREGISTRATION_AMENDMENT.md`](PREREGISTRATION_AMENDMENT.md)), written after study 1 and four softmax-only diagnostic runs, and before any study-2 run (§5.3).

* **H1 (the recall gap replicates).** Softmax attention reaches ≥ 90% test accuracy at every N. At N = 32, every pure fixed-state model (all sliding-window and linear-attention settings) scores below 60%.
* **H2 (state size predicts recall).** Across the nine fixed-state models, accuracy at N = 32 rises with state size: Spearman correlation ≥ 0.7.
* **H3 (main).** At N = 16 and at N = 32, the middle hybrid (f = 8, w = 16; 6.8k values) is more accurate than the sliding window w = 64 (8.2k values) **and** than linear attention f = 16 (17.7k values). The 95% paired-bootstrap CI of each difference must exclude 0.

# 3. Related work

**Linear attention.** Katharopoulos et al. [1] replace softmax(QKᵀ) with a kernel feature map φ(Q)φ(K)ᵀ. Causal attention then becomes a recurrent network with a fixed-size state Σ φ(k)vᵀ. This is the "global, lossy" side of our budget question.

**Recall as the bottleneck.** Zoology [2] introduced multi-query associative recall (MQAR) and showed that it predicts the language-modelling gap between attention and efficient mixers. Jelassi et al. [4] prove that a two-layer transformer can copy strings exponentially long in its size, while generalized state-space models are bounded by their state, and confirm the gap empirically.

**Hybrids.** Based [3] sums a 2nd-order Taylor linear attention with a small sliding window and shows a recall–throughput trade-off set by state size. Longformer's local + global attention [6] is an earlier form of the same idea. Mamba [7] is the best-known selective state-space model, with a constant-size decode state.

**Our contribution** is narrow by design: a pre-registered, budget-matched comparison of window, linear and hybrid mixers on MQAR, small enough to rerun on a laptop CPU, with every run's per-sequence accuracies released.

# 4. Method

## 4.1 Task

Multi-query associative recall after Zoology [2]. The vocabulary has 256 key tokens, 256 value tokens and 64 filler tokens. Each sequence has length T = 128. It opens with N key-value pairs (distinct keys, random values). The rest is filler, with each of the N keys queried once at a random later position. At each query position the model must output the paired value. N ∈ {8, 16, 32}. Loss and accuracy count only query positions. Training draws fresh random sequences at every step. The test set (2,000 sequences per N) and the validation set (1,000 per N, used only to choose the learning rate) come from fixed seeds that are never used in training.

## 4.2 Models

All models have two layers of width d = 64. Each layer applies pre-LayerNorm, a sequence mixer and a residual connection, then pre-LayerNorm, a GELU MLP (2× expansion) and a residual connection. They use token and learned absolute position embeddings, and the output layer shares the token embedding. Only the mixer differs:

| Mixer | Settings | Decode state per layer (stored values) |
|---|---|---|
| Softmax attention (reference) | 1 head, full causal | 2·T·d = 16,384 at T = 128, growing with T |
| Sliding window | w ∈ {16, 32, 64} | 2·w·d = 2,048 / 4,096 / 8,192 |
| Linear attention, Taylor-2 feature map [3] | f ∈ {4, 8, 16} | (1 + f + f²)(d + 1) = 1,365 / 4,745 / 17,745 |
| Hybrid (linear + window, outputs summed) | (f, w) ∈ {(4, 8), (8, 16), (16, 32)} | 2,389 / 6,793 / 21,841 |

Training uses the parallel (masked) form of every mixer. A test checks that the recurrent, constant-state form of linear attention gives the same outputs.

## 4.3 Training and selection

AdamW (weight decay 0.1), gradient clipping at 1.0, batch 32, 2,000 steps, 200 warm-up steps then cosine decay. For each (mixer, N), the learning rate is chosen from {1e-3, 3e-3} on validation accuracy with seed 0. The three H3 models are trained with seeds 1 and 2 at the chosen rate for N = 16 and 32, and their reported accuracy is the mean over three seeds. All other models have one seed.

## 4.4 Statistics

The unit of resampling is the test sequence. H3 uses a paired bootstrap (2,000 resamples) of the difference in seed-averaged per-sequence accuracy. H2 uses Spearman's ρ over the nine fixed-state models at N = 32, with a bootstrap interval over test sequences.

# 5. Results

## 5.1 Study 1: the positive control failed (H1 not supported)

All 72 runs finished; none diverged. Every model ended at roughly 1/N accuracy (Table 1, Figure 1), including softmax attention: 11.3% at N = 8, 5.8% at N = 16 and 3.5% at N = 32. A model that outputs a random value from the context scores 1/N, so the models had learned that the answer is one of the values in the prefix, but not which one. H1 required softmax to reach 90% at every N and fails. Its second half (every pure fixed-state model below 60% at N = 32) holds trivially, at 1.2–3.6%.

| model | state | N = 8 | N = 16 | N = 32 |
|---|---:|---:|---:|---:|
| softmax | 16,384 | 11.3 | 5.8 | 3.5 |
| window-16 / 32 / 64 | 2,048 / 4,096 / 8,192 | 2.5 / 5.8 / 11.7 | 1.5 / 3.5 / 6.0 | 1.2 / 2.7 / 3.3 |
| linear-4 / 8 / 16 | 1,365 / 4,745 / 17,745 | 12.5 / 12.5 / 12.7 | 6.5 / 6.3 / 6.5 | 3.5 / 3.6 / 3.6 |
| hybrid-4-8 / 8-16 / 16-32 | 2,389 / 6,793 / 21,841 | 13.5 / 13.4 / 12.7 | 7.5 / 7.8 / 7.6 | 4.6 / 4.7 / 4.8 |

*Table 1. Study 1 test accuracy (%), T = 128, 2,000 steps. Bootstrap CIs are in `paper/tables.md`; all are under ±0.4 points.*

![Study 1: every model, softmax included, stays near 1/N (dotted).](figures/fig1_accuracy_vs_pairs.png)

## 5.2 Study 1: H2 and H3 cannot be interpreted

H2 (Spearman ρ ≥ 0.7 between state size and accuracy at N = 32) gives ρ = 0.50 and is not supported. H3's tests pass formally: the hybrid beats window-64 by +1.8 and +1.4 points and linear-16 by +1.2 and +1.1 points at N = 16 and 32, with every CI above zero (Figure 3). But these are differences of one to two points between models at chance level. The hybrid's small edge is plausibly just a better guess among in-context values: windows that cannot see the prefix guess worse than 1/N. We report the numbers and draw no conclusion about recall from them.

![Study 1, H3 paired differences: significant, but between models that had not learned the task.](figures/fig3_h3_paired.png)

## 5.3 Why study 1 failed, and study 2 (pre-registered amendment)

After study 1 we trained softmax attention alone, with seed 0, to find out whether the failure was a bug or the budget:

* T = 128, N = 8: 13.4% after 10,000 steps (lr 3e-3); 13.5% after 6,000 steps (lr 1e-2).
* T = 32, N = 2: the loss sat at ln 2 for about 2,500 steps, then fell; 68% after 3,000 steps.
* T = 64, N = 8: the loss fell sharply after about 4,500 steps; 52% after 6,000 steps.

MQAR training therefore has a long plateau and then a sudden drop, as known for induction-style circuits. Study 1's 2,000 steps at T = 128 ended inside the plateau. Before training anything else we wrote study 2's design and hypotheses: T = 64, N = 8, 12,000 steps, lr 3e-3 for every model, with seeds 0 and 1 for the three models of the main test.

## 5.4 Study 2: softmax learns, the fixed-state models do not, and the hybrid does not win

| model | state | accuracy (%) | seeds |
|---|---:|---:|---:|
| linear-4 | 1,365 | 13.9 | 1 |
| window-16 | 2,048 | 7.5 | 1 |
| hybrid-4-8 | 2,389 | 13.7 | 2 |
| window-32 | 4,096 | 17.9 | 2 |
| linear-8 | 4,745 | 13.7 | 2 |
| hybrid-8-16 | 6,793 | 13.5 | 1 |
| softmax | 8,192 | **100.0** | 1 |

*Table 2. Study 2 test accuracy (2,000 sequences). Chance among in-context values is 12.5%.*

![Study 2: softmax solves the task; every fixed-state model stays near 1/N.](figures/fig4_study2.png)

* **B1 (positive control) is supported:** softmax reaches 99.99%.
* **B2 (main) is not supported.** hybrid-4-8 minus window-32: **−4.2 points** [−4.5, −3.8]. hybrid-4-8 minus linear-8: −0.03 [−0.25, +0.22].
* **B3 is not supported.** hybrid-8-16 minus window-32: −4.3 [−4.7, −3.9]. Minus linear-8: −0.16 [−0.47, +0.13].
* *Exploratory:* across the six fixed-state models, accuracy does not rise with state size (Spearman −0.09).

The seeds agree. window-32 scored 18.4% and 17.3%, linear-8 13.7% and 13.7%, hybrid-4-8 13.9% and 13.5%.

# 6. Discussion

**Capacity is not what limited the fixed-state models here.** With two layers, a 32-token window can pass information across almost the whole 64-token sequence, and its state holds half as many values as softmax's KV cache at this length. A trained window-32 model should solve most queries. It scored 18%. The fixed-state models were not out of memory; they were still on the plateau that softmax left behind between steps 4,500 and 12,000.

**So, at small budgets, recall benchmarks measure optimization first.** A comparison of mixers after a fixed number of steps ranks them by how fast they escape the plateau, then by what they can store. Our study-1 result shows how this can mislead: a pre-registered test "confirmed" the hybrid with tight confidence intervals, between models that had learned nothing.

**What this does not show.** It does not show that hybrids are worse than windows at recall once trained. Zoology and Based train for far longer and report the opposite ordering [2, 3]. Our finding is narrower: given an equal, small training budget, softmax attention learned MQAR and none of the fixed-state mixers did, the Based-style hybrid included.

**Practical advice for this kind of study:** report learning curves or steps to a threshold accuracy, not only end accuracy; check that the softmax reference has escaped the plateau before comparing anything else; and give every mixer the same *time to learn*, not just the same number of steps.

# 7. Limitations

* Small models (two layers, width 64), one task (MQAR), one or two seeds, and a fixed learning rate in study 2.
* Study 2 tests one sequence length and one N. Study 1's design was larger but undertrained.
* The diagnostic runs that motivated study 2 were seen before study 2 was written. They involved softmax only, but they did inform the choice of T and the number of steps.
* We compared equal step budgets, not equal compute or equal wall-clock time. Linear attention is cheaper per token at long T, which this small T does not show.
* We did not run long enough to see whether, or when, the fixed-state models leave the plateau.

# 8. Conclusion

At a matched, small training budget, full softmax attention learned multi-query associative recall and every fixed-state mixer stayed at chance, the Based-style hybrid included. The pre-registered claim that a hybrid beats either pure form with less state was not supported. A first study's apparent support for it came from models that had not learned the task at all. Studies of sub-quadratic recall should check that the attention baseline has learned before comparing alternatives, and should report how long each model took to learn, not only where it ended.

# References

1. A. Katharopoulos, A. Vyas, N. Pappas, F. Fleuret. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention.* ICML 2020. arXiv:2006.16236.
2. S. Arora, S. Eyuboglu, A. Timalsina, I. Johnson, M. Poli, J. Zou, A. Rudra, C. Ré. *Zoology: Measuring and Improving Recall in Efficient Language Models.* ICLR 2024. arXiv:2312.04927.
3. S. Arora, S. Eyuboglu, M. Zhang, A. Timalsina, S. Alberti, D. Zinsley, J. Zou, A. Rudra, C. Ré. *Simple linear attention language models balance the recall-throughput tradeoff.* ICML 2024. arXiv:2402.18668.
4. S. Jelassi, D. Brandfonbrener, S. M. Kakade, E. Malach. *Repeat After Me: Transformers are Better than State Space Models at Copying.* ICML 2024. arXiv:2402.01032.
5. C.-P. Hsieh, S. Sun, S. Kriman, S. Acharya, D. Rekesh, F. Jia, Y. Zhang, B. Ginsburg. *RULER: What's the Real Context Size of Your Long-Context Language Models?* COLM 2024. arXiv:2404.06654.
6. I. Beltagy, M. E. Peters, A. Cohan. *Longformer: The Long-Document Transformer.* arXiv:2004.05150, 2020.
7. A. Gu, T. Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* arXiv:2312.00752, 2023.
