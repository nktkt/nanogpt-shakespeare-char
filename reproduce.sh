#!/usr/bin/env bash
# Reproduce the char-level GPT training on Tiny Shakespeare.
# Tested on macOS (Apple Silicon, MPS) with Python 3.14 and PyTorch 2.11.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
WORK="$ROOT/work"
mkdir -p "$WORK"
cd "$WORK"

# 1. Clone nanoGPT
if [ ! -d nanoGPT ]; then
  git clone https://github.com/karpathy/nanoGPT.git
fi
cd nanoGPT

# 2. Python venv + deps
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet torch numpy tiktoken tqdm requests

# 3. Prepare Tiny Shakespeare (char-level)
python data/shakespeare_char/prepare.py

# 4. Train (Apple Silicon / MPS, fp32, no torch.compile)
python train.py config/train_shakespeare_char.py \
  --device=mps \
  --compile=False \
  --dtype=float32 \
  --max_iters=2000 \
  --lr_decay_iters=2000 \
  --eval_interval=200 \
  --eval_iters=50 \
  --log_interval=20

# 5. Sample from the trained checkpoint
python sample.py \
  --out_dir=out-shakespeare-char \
  --device=mps \
  --num_samples=2 \
  --max_new_tokens=300 \
  --start="ROMEO:" \
  --seed=42
