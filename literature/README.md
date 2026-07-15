# Literature: quadratic attention, fixed-state models and recall

Five papers that frame the problem, plus related work. Venues and numbers were checked against the official proceedings page or the arXiv abstract.

## 1. Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention
Katharopoulos, Vyas, Pappas, Fleuret. ICML 2020. arXiv:2006.16236.

Replaces softmax(QKᵀ) with a kernel feature map φ(Q)φ(K)ᵀ. Because the product can be re-associated, attention becomes linear in sequence length, and causal attention becomes a recurrent network whose state (Σ φ(k)vᵀ and Σ φ(k)) has a fixed size. Reports large speed-ups for autoregressive generation.
**Relevance:** the linear-attention mixer we test. Its state is the "global, lossy memory" side of our budget question.

## 2. Zoology: Measuring and Improving Recall in Efficient Language Models
Arora, Eyuboglu, Timalsina, Johnson, Poli, Zou, Rudra, Ré. ICLR 2024. arXiv:2312.04927.

Gated-convolution models trail attention by up to 2.1 perplexity points on the Pile, and 82% of the gap comes from recalling information seen earlier in the context. The paper introduces **multi-query associative recall (MQAR)**, a synthetic task that captures this, and shows that hybrids with input-dependent sparse attention close 97.4% of the gap while staying sub-quadratic.
**Relevance:** our task is MQAR, simplified (fixed sequence length, uniform query positions).

## 3. Simple linear attention language models balance the recall-throughput tradeoff (Based)
Arora, Eyuboglu, Zhang, Timalsina, Alberti, Zinsley, Zou, Rudra, Ré. ICML 2024. arXiv:2402.18668.

Shows a trade-off between a model's recurrent state size and its recall, and proposes **Based**: global linear attention with a 2nd-order Taylor feature map, plus local sliding-window attention. Based models up to 1.3B parameters match strong sub-quadratic baselines on perplexity, do better on recall-heavy tasks, and give 45–55% higher prefill throughput than FlashAttention-2 and Mamba in their benchmarks.
**Relevance:** our hybrid mixer is a Based-style combination (same feature map), and our H2–H3 ask the paper's question directly: at a fixed state budget, how should it be split between the global and the local part?

## 4. Repeat After Me: Transformers are Better than State Space Models at Copying
Jelassi, Brandfonbrener, Kakade, Malach. ICML 2024, PMLR 235:21502–21521. arXiv:2402.01032.

Proves that a two-layer transformer can copy strings of length exponential in its size, while generalized state-space models are limited by their fixed-size latent state. Empirically, transformers learn to copy far faster, generalize to longer inputs, and pretrained Pythia models beat Mamba models of similar size on memory-intensive tasks such as copying and in-context retrieval.
**Relevance:** the theoretical reason fixed-state models must lose on recall once the information to be recalled exceeds the state.

## 5. RULER: What's the Real Context Size of Your Long-Context Language Models?
Hsieh, Sun, Kriman, Acharya, Rekesh, Jia, Zhang, Ginsburg. COLM 2024. arXiv:2404.06654.

A synthetic long-context benchmark beyond needle-in-a-haystack (multi-key and multi-value retrieval, tracing, aggregation). Only about half of models claiming 32K+ context hold up at 32K, and the non-transformer models tested (Mamba, RWKV) "still lag behind Transformer by large margins".
**Relevance:** the practical evidence, at scale, of the recall gap that motivates this study.

## Related work (not reviewed in detail)
- **Mamba** (Gu & Dao, arXiv:2312.00752, 2023): selective state-space model with linear-time training and constant-size decode state.
- **Longformer** (Beltagy, Peters & Cohan, arXiv:2004.05150, 2020): sliding-window plus global attention, the classic local + global mix.
- **FlashAttention** (Dao et al., NeurIPS 2022): exact attention with far less memory traffic, but still O(n²) compute.

## What is missing, and what we test
Based shows that state size governs recall and that linear + window attention is a good mix. It does not report a controlled comparison in which the *same* state budget is spent on a pure window, on pure linear attention, or on the mix, with a pre-registered test. We run that comparison on MQAR, small enough to reproduce on a laptop CPU.
