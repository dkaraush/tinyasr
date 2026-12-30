#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest=release/TinyASR-FA-EN
for file in metrics.json podcast-metrics.json phone-metrics.json fa-specialist.json article-check.json \
        assisted-metrics.json specialist-experiments.json refinement-experiments.json spacing.tsv balanced-metrics.json joint-experiments.json \
        beam_runtime.py article-replay.json lexical.json lex-experiments.json en-fa-mwer.tzf risk-experiments.json radio-metrics.json review-experiments.json consensus-experiments.json; do
    test -s "$dest/$file"
done
(
    cd "$dest"
    shasum -a 256 ./*.tzf bilingual tinylid.bin silero_vad.onnx transcribe beam_runtime.py spacing.tsv ./*.command ./*.json ./*.md LICENSE LICENSE-SILERO LICENSE-HAMTECH > SHA256SUMS
    shasum -c SHA256SUMS
)
(
    cd release
    tmp="$(mktemp -d .archive-XXXXXXXX)"
    trap 'rm -f "$tmp/bundle.zip" "$tmp/source.zip"; rmdir "$tmp"' EXIT
    zip -q -1 -r "$tmp/bundle.zip" TinyASR-FA-EN -x '*/.DS_Store'
    unzip -tq "$tmp/bundle.zip"
    (cd .. && zip -q -r "release/$tmp/source.zip" Cargo.toml LICENSE README.md .gitignore src include finetune \
        -x '*/__pycache__/*' '*.pyc' '*/.DS_Store')
    unzip -tq "$tmp/source.zip"
    mv "$tmp/bundle.zip" TinyASR-FA-EN-mac-arm64.zip
    mv "$tmp/source.zip" TinyASR-FA-EN-source.zip
    shasum -a 256 TinyASR-FA-EN-mac-arm64.zip TinyASR-FA-EN-source.zip > SHA256SUMS
)
