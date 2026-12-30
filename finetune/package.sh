#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
dir="release/TinyASR-FA-EN"
mkdir -p "$dir"
source_model="${1:-work/cross-8.tzf}"
if [[ "$source_model" != "$dir/en-fa-tuned.tzf" ]]; then
    cp "$source_model" "$dir/en-fa-tuned.tzf"
fi
cp target/release/bilingual LICENSE work/{en-ru-uk.tzf,fa.tzf,silero_vad.onnx,tinylid.bin} \
    finetune/{LICENSE-SILERO,LICENSE-HAMTECH,NOTICE.md,beam_runtime.py,transcribe,Transcribe.command,Conversation.command,Persian.command,README.fa.md} "$dir/"
chmod +x "$dir"/{transcribe,Transcribe.command,Conversation.command,Persian.command,bilingual}
