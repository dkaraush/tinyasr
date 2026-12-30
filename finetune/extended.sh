#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python finetune/align.py --extended
python finetune/train.py --cross --extended --name speech --epochs 8 --save 4 6 --mixed-weight 3
for epoch in 4 6 8; do
    python finetune/evaluate.py "work/speech-$epoch.tzf" "speech-$epoch-dev"
done
