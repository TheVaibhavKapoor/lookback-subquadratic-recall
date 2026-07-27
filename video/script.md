# Lookback: explainer video script

Narrated, about 114 seconds, 1920×1080. Order: problem → context → question → results → takeaway.
Every number on screen and in the voiceover comes from `results/results.json` (study 1) or `results/study2.json` (study 2); the loss curves are study 2's seed-0 training losses, logged every 500 steps. Scenes 1–2 are illustrations.
Voice: [Kokoro-82M](https://github.com/hexgrad/kokoro) (Apache-2.0), voice "am_michael", run offline with kokoro-onnx. Music: synthesized, A minor, 120 BPM, ducked under the voice.

## 1. Problem
**On screen:** a row of tokens; arcs from the newest token back to every earlier one; a triangle of comparisons (compute ∝ T²) and a growing key-value cache. Then a fixed-size state box that tokens stream into.

> To recall a fact from earlier in a prompt, attention compares every new token with every old one. Its compute grows with the square of the length, and its memory grows with every token.
> Cheaper models keep a fixed-size memory instead. The catch: they are worse at recall.

## 2. Context
**On screen:** an MQAR sequence (A 4, B 7, C 2, D 9, E 1; then queries C, A, B and their answers). Cards: Zoology (recall explains 82% of the perplexity gap) and Based (small window + linear attention).

> The standard test is associative recall. The model reads pairs of keys and values, then is asked for keys again, and must answer with the right value.
> Earlier work found that this one skill explains most of the gap between attention and its cheaper rivals. And a model called Based mixed a small window with linear attention to narrow it.

## 3. Question
**On screen:** three ways to spend one state budget: sliding window, linear attention, hybrid. Then the logo and the pre-registration badge.

> Our question: with the same memory budget, should you spend it on a sliding window of exact memories, on one global compressed state, or on both?
> We call it Lookback. Two-layer models, small enough for a laptop, and every hypothesis written down before training.

## 4. Results
**On screen:** study 1, softmax test accuracy against chance (11.3% vs 12.5%, 5.8% vs 6.25%, 3.5% vs 3.1%). Study 2 training loss: the softmax curve sits on a plateau until about step 3,500, then drops; the fixed-state curves stay high. Study 2 test accuracy for all seven models; hybrid − window-32 = −4.2 pts [−4.5, −3.8]; hybrid − linear-8 = 0.0 [−0.3, +0.2].

> Our first study failed its own control. Even full attention stayed at chance. So we did not trust the hybrid's small win.
> The reason: this task trains on a long plateau, then drops suddenly. Our budget ended on the plateau. So we pre-registered a second study, with six times the training.
> This time, attention escaped the plateau and reached one hundred percent. Every fixed-memory model stayed near chance.
> And the hybrid did not beat either pure form. It lost to the window by four points, and tied linear attention.

## 5. Takeaway
**On screen:** "Small budgets measure how fast a model learns, not how much it can remember. Report the learning curves." Then the logo and the repository URL.

> At small training budgets, recall benchmarks measure how fast a model learns, not how much it can remember. So report the learning curves.
> Lookback. Paper, code, and a Colab notebook. Open source.
