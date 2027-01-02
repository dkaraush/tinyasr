#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ANDROID_DIR="$ROOT/android"
OUT_APK="$ROOT/bin/tinyasr-note.apk"
INSTALL=0

if [[ "${1:-}" == "--install" ]]; then
  INSTALL=1
fi

SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
if [[ ! -d "$SDK" ]]; then
  echo "error: Android SDK not found at $SDK" >&2
  exit 1
fi

if [[ -x "$SDK/build-tools/36.1.0/aapt2" ]]; then
  BT="$SDK/build-tools/36.1.0"
else
  BT="$(find "$SDK/build-tools" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)"
fi
if [[ -f "$SDK/platforms/android-36/android.jar" ]]; then
  ANDROID_JAR="$SDK/platforms/android-36/android.jar"
else
  ANDROID_JAR="$(find "$SDK/platforms" -mindepth 2 -maxdepth 2 -name android.jar | sort -V | tail -n 1)"
fi

if [[ -z "${BT:-}" || ! -x "$BT/aapt2" || ! -f "${ANDROID_JAR:-}" ]]; then
  echo "error: missing build-tools or android.jar in $SDK" >&2
  exit 1
fi

KEYSTORE="$HOME/.config/tinyasr-note/android-debug.jks"
if [[ ! -f "$KEYSTORE" ]]; then
  mkdir -p "$(dirname "$KEYSTORE")"
  chmod 700 "$(dirname "$KEYSTORE")"
  keytool -genkeypair -v \
    -keystore "$KEYSTORE" \
    -storepass android -keypass android \
    -alias androiddebugkey \
    -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=TinyASR Note,O=Personal,C=ID" >/dev/null 2>&1
  chmod 600 "$KEYSTORE"
fi

BUILD="$(mktemp -d -t tinyasr-apk-XXXXXX)"
trap 'rm -rf "$BUILD"' EXIT
mkdir -p "$BUILD/res" "$BUILD/gen" "$BUILD/classes" "$BUILD/dex" "$ROOT/bin"

echo "[1/5] Compiling resources (aapt2)..."
"$BT/aapt2" compile --dir "$ANDROID_DIR/res" -o "$BUILD/res/compiled.zip"

echo "[2/5] Linking manifest & resources..."
"$BT/aapt2" link \
  --manifest "$ANDROID_DIR/AndroidManifest.xml" \
  -I "$ANDROID_JAR" \
  --java "$BUILD/gen" \
  -o "$BUILD/unsigned.apk" \
  "$BUILD/res/compiled.zip"

echo "[3/5] Compiling Java sources..."
mapfile -t JAVA_SRCS < <(find "$ANDROID_DIR/src" "$BUILD/gen" -name '*.java')
javac --release 11 -cp "$ANDROID_JAR" -d "$BUILD/classes" "${JAVA_SRCS[@]}"

echo "[4/5] Converting bytecode to DEX (d8)..."
mapfile -t CLASS_FILES < <(find "$BUILD/classes" -name '*.class')
"$BT/d8" --min-api 24 --lib "$ANDROID_JAR" --output "$BUILD/dex" "${CLASS_FILES[@]}"
(cd "$BUILD/dex" && jar uf "$BUILD/unsigned.apk" classes.dex)

echo "[5/5] Aligning & signing APK..."
"$BT/zipalign" -f 4 "$BUILD/unsigned.apk" "$BUILD/aligned.apk"
"$BT/apksigner" sign \
  --ks "$KEYSTORE" \
  --ks-pass pass:android \
  --key-pass pass:android \
  --ks-key-alias androiddebugkey \
  --out "$OUT_APK" \
  "$BUILD/aligned.apk"

ls -lh "$OUT_APK"

if [[ "$INSTALL" -eq 1 ]]; then
  echo "Installing APK on connected device..."
  adb install -r "$OUT_APK"
fi
