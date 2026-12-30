#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .local/cargo/bin/cargo ]]; then
    export CARGO_HOME="$PWD/.local/cargo" RUSTUP_HOME="$PWD/.local/rustup"
    export PATH="$CARGO_HOME/bin:$PATH"
fi
mkdir -p work
for file in en-fa.tzf en-ru-uk.tzf fa.tzf silero_vad.onnx tinylid.bin; do
    gzip -cd "models/$file.gz" > "work/$file.tmp"
    mv "work/$file.tmp" "work/$file"
done
cargo build --release --features finetune --bin bilingual
