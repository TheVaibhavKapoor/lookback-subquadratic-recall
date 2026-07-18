# Pre-registration: Lookback

Written before any model was trained on the task. What the author had seen: the papers in `literature/README.md`, and 20–40-step smoke tests of the training loop used only to measure seconds per step (loss and accuracy were not printed). The smoke tests showed that the first design (T = 256, batch 64, 3,000 steps) would need about 50 CPU-hours, so the design below was scaled down before any real training.

## Question
Attention costs O(n²) in sequence length and keeps a KV cache that grows with n. Sub-quadratic mixers keep a **fixed-size state** instead, and lag on recall. Given a fixed state budget per layer, is it better spent on a **global linear-attention state**, on a **local window of exact keys and values**, or on a **mix of the two**?

## Task: multi-query associative recall (MQAR, after Zoology)
* Vocabulary: 256 key tokens, 256 value tokens, and 64 filler tokens (576 in total).
* Each sequence has length T = 128. It starts with N key-value pairs (distinct keys, random values). The rest is filler, with each of the N keys queried once at a random later position. The model must output the paired value at each query position.
* N ∈ {8, 16, 32}. Loss and accuracy only on query positions. Fresh random sequences every training step.
* Test: 2,000 sequences per N, generated with a fixed seed that is never used for training. Validation (for the learning-rate choice only): a different 1,000 sequences.

## Models
Two layers, width d = 64. Each layer: pre-LayerNorm → sequence mixer → residual → pre-LayerNorm → MLP (×2 expansion, GELU) → residual. Token and learned absolute position embeddings. Mixers:

| Mixer | Settings | Decode state per layer (values) |
|---|---|---|
| **Softmax attention** (reference, O(T²)) | 1 head, full causal | 2·T·d = 16,384 at T = 128, growing with T |
| **Sliding window** | w ∈ {16, 32, 64} | 2·w·d = 2,048 / 4,096 / 8,192 |
| **Linear attention** (Taylor-2 feature map, as in Based) | feature dim f ∈ {4, 8, 16} | (1 + f + f²)·(d + 1) = 1,365 / 4,745 / 17,745 |
| **Hybrid** (linear + window, outputs summed) | (f, w) ∈ {(4, 8), (8, 16), (16, 32)} | 2,389 / 6,793 / 21,841 |

At T = 128 the largest fixed states are as large as the full KV cache; what matters is that they do not grow with T.

## Training
AdamW, weight decay 0.1, gradient clipping at 1.0, batch 32, 2,000 steps, linear warm-up over 200 steps then cosine decay. Learning rate chosen per (mixer, N) from {1e-3, 3e-3} on the validation set, using seed 0. For the three models in H3 (hybrid-8-16, window-64, linear-16) at N = 16 and 32, seeds 1 and 2 are also trained at the chosen rate, and their reported accuracy is the mean of three seeds; every other model has one seed. If a run diverges (NaN), it is restarted once with the lower rate; this will be reported.

## Hypotheses
* **H1 (the recall gap replicates).** Softmax attention reaches ≥ 90% test accuracy at every N. At N = 32, every pure fixed-state model (all sliding-window and linear-attention settings) scores below 60%.
* **H2 (state size predicts recall).** Across the nine fixed-state models (window, linear, hybrid), accuracy at N = 32 rises with state size: Spearman correlation ≥ 0.7.
* **H3 (main: mixing beats either pure form with less state).** At N = 16 and at N = 32, the middle hybrid (f = 8, w = 16; 6.8k values) is more accurate than the sliding window w = 64 (8.2k values) **and** than linear attention f = 16 (17.7k values). Test: paired bootstrap over the 2,000 test sequences (2,000 resamples) of the seed-averaged per-sequence accuracy; the 95% CI of each difference must exclude 0.

## Not planned in advance
Other T, N, widths or depths; per-position analyses; throughput benchmarks; other feature maps or mixers. These are exploratory and will be labelled as such.
