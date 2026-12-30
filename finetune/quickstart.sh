#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest=release/TinyASR-FA-EN
finetune/build.sh
python3 finetune/checkpoints.py restore "$dest"
finetune/package.sh "$dest/en-fa-tuned.tzf"
cp finetune/results/* "$dest/"
