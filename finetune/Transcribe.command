#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
file="$(osascript -e 'POSIX path of (choose file with prompt "فایل صوتی یا ویدیویی را انتخاب کنید")')" || exit 0
output="$(mktemp "$HOME/Desktop/TinyASR-XXXXXXXX")"
trap 'rm -f "$output"' EXIT
./transcribe "$@" "$file" | tee "$output"
if [[ ! -s "$output" || ! "$(tr -d '[:space:]' < "$output")" ]]; then
    echo 'گفتاری پیدا نشد.'
    exit 1
fi
mv -n "$output" "$output.txt"
printf '\n%s\n' "$output.txt"
open -t "$output.txt"
