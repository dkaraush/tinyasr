#!/bin/bash
# One-time install for tinyasr.js --speakers 2. No recordings are needed.
set -euo pipefail
dir="$HOME/.cache/tinyasr"
mkdir -p "$dir"
cd "$dir"
npm install --prefix "$dir" --no-audit --no-fund sherpa-onnx-node@1.13.8

base=https://github.com/k2-fsa/sherpa-onnx/releases/download
seg=sherpa-onnx-pyannote-segmentation-3-0
if [ ! -s segmentation.onnx ]; then
    curl -fL --retry 2 "$base/speaker-segmentation-models/$seg.tar.bz2" |
        tar -xjO "$seg/model.onnx" > segmentation.onnx.part
    mv segmentation.onnx.part segmentation.onnx
fi
# "recongition" is the spelling of the upstream release tag.
if [ ! -s embedding.onnx ]; then
    curl -fL --retry 2 "$base/speaker-recongition-models/nemo_en_titanet_small.onnx" \
        -o embedding.onnx.part
    mv embedding.onnx.part embedding.onnx
fi
node -e 'require("sherpa-onnx-node")'
echo "Speaker models installed in $dir"
