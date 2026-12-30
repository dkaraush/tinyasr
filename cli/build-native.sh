#!/bin/sh
# Build for the CPU running this command. No npm or Cargo downloads.
set -eu
cd "$(dirname "$0")/.."
export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
cargo build --offline --release --features c-api --lib --target-dir target
include=${NODE_INCLUDE:-$(node -p 'require("path").resolve(process.execPath,"../../include/node")')}
tmp=target/release/tinyasr.node.$$
${CC:-cc} -O3 -Wall -Wextra -fPIC -shared -I"$include" -Iinclude cli/native.c \
    target/release/libtinyasr.a -lm -lpthread -ldl -o "$tmp"
mv "$tmp" target/release/tinyasr.node
