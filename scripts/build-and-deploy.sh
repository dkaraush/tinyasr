#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/3] Building static aarch64 Rust worker for Mi A2..."
cargo build --release --target aarch64-unknown-linux-musl --bin tinyasr-worker

echo "[2/3] Building zero-dependency Go desktop app..."
mkdir -p "$ROOT/bin"
(cd "$ROOT/desktop" && go test ./... && go build -ldflags="-s -w" -o "$ROOT/bin/tinyasr-note" .)

echo "[3/4] Building Android companion APK (if Android SDK is installed)..."
if [[ -d "${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}" ]]; then
  "$ROOT/scripts/build-android-apk.sh"
else
  echo "Android SDK not found; skipping APK build."
fi

echo "[4/4] Deploying worker + EN/ID models (+ APK if built) to Mi A2..."
"$ROOT/bin/tinyasr-note" deploy-phone --repo-root "$ROOT"
echo "Done."
