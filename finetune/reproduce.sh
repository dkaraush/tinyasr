#!/bin/bash
# Run in a fresh checkout with models present and a Python environment activated.
set -euo pipefail
cd "$(dirname "$0")/.."
finetune/build.sh
python finetune/download.py
python finetune/corpus.py
python finetune/align.py
python finetune/train.py --cross --name cross --epochs 8 --save 4
python finetune/test_training.py
finetune/package.sh work/cross-8.tzf
model=release/TinyASR-FA-EN/en-fa-tuned.tzf
python finetune/evaluate.py work/en-fa.tzf base-dev
python finetune/evaluate.py "$model" cross-8-dev
python finetune/evaluate.py work/en-fa.tzf base-test --split test
python finetune/evaluate.py "$model" tuned-test --split test
python finetune/evaluate.py work/en-fa.tzf base-auto-test --split test --mode auto
python finetune/evaluate.py "$model" routed-test --split test --mode turns --specialists
python finetune/turns.py "$model" --split test
python finetune/check_fa.py
python finetune/report.py
