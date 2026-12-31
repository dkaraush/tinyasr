#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -u finetune/more_speech.py
python -u finetune/extra_split.py
python -u finetune/specialists.py extra
python -u finetune/specialists.py large --epochs 4 --save 2 --keep 3 --lr 0.0007
