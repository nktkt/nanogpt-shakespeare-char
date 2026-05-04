# nanogpt-shakespeare-char

A reproducible char-level GPT experiment on the **Tiny Shakespeare** corpus,
trained from scratch on Apple Silicon (MPS) using
[karpathy/nanoGPT](https://github.com/karpathy/nanoGPT).

This repository contains **only the experiment record** (README, logs, generated
samples, and a one-shot reproduction script). The model code itself is **not
vendored** — `reproduce.sh` clones `nanoGPT` directly from upstream.

## Result at a glance

A baby GPT (~10.65M parameters) trained for 2,000 iterations learns the
*structure* of Shakespearean drama (speaker labels, line breaks,
early-modern English vocabulary like *thee / thou / beseech / honour*)
in about 22 minutes on an M-series Mac.

```
ROMEO:
Royal sir, I'll tell thee this wife.

FRIAR LAURENCE:
My lord, I have high'd Catesby thee.

ROMEO:
Romeo, cousin, nor good man, and dear better;
And the summer of measure prayers to the head.
```

See [`generated_samples.txt`](generated_samples.txt) for the full output.

## Setup

| Component  | Value                                            |
| ---------- | ------------------------------------------------ |
| Hardware   | Apple Silicon (MPS backend)                      |
| Python     | 3.14.4                                           |
| PyTorch    | 2.11.0                                           |
| Dataset    | Tiny Shakespeare, 1,115,394 chars, vocab 65      |
| Tokenizer  | character-level (no BPE)                         |
| Model      | 6 layers, 6 heads, `n_embd=384`, **10.65M params** |
| Optimizer  | AdamW, `lr=1e-3`, cosine decay, warmup 100 iters |
| Batch      | 64 sequences × 256 tokens                        |
| Precision  | float32 (MPS), `torch.compile=False`             |
| Iterations | 2,000                                            |
| Wall time  | ~22 minutes                                      |

## Loss curve

Validation loss drops from **4.28** (random) to **1.45** — a ~66% reduction.
The model is mildly overfitting by step 1800 (val loss bottoms at 1.4471, then
ticks up to 1.4537 at step 2000), as expected for a small corpus.

| step | train loss | val loss |
| ---: | ---------: | -------: |
|    0 |     4.2882 |   4.2813 |
|  200 |     2.1527 |   2.2068 |
|  400 |     1.6494 |   1.8101 |
|  600 |     1.4469 |   1.6518 |
|  800 |     1.3386 |   1.5634 |
| 1000 |     1.2645 |   1.5282 |
| 1200 |     1.2027 |   1.4969 |
| 1400 |     1.1556 |   1.4746 |
| 1600 |     1.1170 |   1.4613 |
| 1800 |     1.0923 |   1.4471 |
| 2000 |     1.0732 |   1.4537 |

Raw logs: [`eval_log.txt`](eval_log.txt) and [`training_log.txt`](training_log.txt).

## Reproduce

```sh
./reproduce.sh
```

The script:

1. Clones `nanoGPT` into `./work/nanoGPT/`.
2. Creates a Python venv and installs `torch numpy tiktoken tqdm requests`.
3. Runs `data/shakespeare_char/prepare.py` to build `train.bin` / `val.bin`.
4. Trains with the MPS-friendly flags shown above.
5. Generates samples from the resulting checkpoint with the prompt `ROMEO:`.

The whole pipeline takes roughly 22 minutes on an M-series Mac and produces a
~123 MB checkpoint at `work/nanoGPT/out-shakespeare-char/ckpt.pt` (intentionally
not committed here).

## Why this exists

This is step 1 of an "LLM from scratch" learning track:

1. **Run nanoGPT → train on Shakespeare** ← *this repo*
2. Train your own tokenizer on a custom corpus.
3. Pre-train a 100M–1B parameter model on a small custom corpus.
4. SFT for instruction following.
5. Evaluate against standard benchmarks.

## Attribution

- Model & training code: [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)
  (MIT). Not vendored — fetched at reproduction time.
- Dataset: [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
  (public domain text).

## License

MIT — see [`LICENSE`](LICENSE).
