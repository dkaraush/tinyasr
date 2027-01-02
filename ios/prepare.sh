#!/bin/bash
# Prepare the native library and uncompressed English resources for a physical iPhone.
set -euo pipefail
cd "$(dirname "$0")/.."
out=target/ios
mkdir -p "$out"
cargo build --release --features c-api --target aarch64-apple-ios --target-dir target
cp target/aarch64-apple-ios/release/libtinyasr.a "$out/"
cp include/tinyasr.h "$out/"
gzip -dc models/en-es-it-pt.tzf.gz > "$out/en.tzf"
gzip -dc models/silero_vad.onnx.gz > "$out/vad.onnx"
echo "Ready in $PWD/$out"
