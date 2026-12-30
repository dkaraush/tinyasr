# TinyASR Node CLI

From the repository root, build the native engine once on the computer
that will run it. The build needs Rust, Cargo, a C compiler and the Node.js
headers on Linux. Set `NODE_INCLUDE` to the directory containing `node_api.h`
if your Node installation keeps it elsewhere. The local Rust build works
offline. Rebuild after moving machines or changing the Rust source.

```sh
./cli/build-native.sh
./tinyasr.js --engine=native --threads=3 --beam=1 input.m4a
./tinyasr.js --engine=native --threads=2 input.m4a transcript.txt
```

Omitting the engine uses the original single-threaded WebAssembly build.
Use `--engine=relaxed` for Relaxed SIMD. Both WebAssembly options accept
`--threads=N` and use the checked-in browser binaries. Beam 4 is the
original CLI default. Beam 1 matches the browser demo's faster greedy
decoding. Changing the beam or engine can change the wording.

Audio is decoded with FFmpeg or the FFmpeg WebAssembly build in
`~/lif-os/public/System/ffmpeg/`. A file without an output path streams to
stdout. Diagnostics and progress go to stderr.

```sh
./tinyasr.js --engine=relaxed --threads=4 --beam=1 input.m4a
./tinyasr.js recordings/
./tinyasr.js recordings/ existing-output-dir/
```

Use a trailing slash for directory arguments. Each recording produces
`FILENAME.EXT.txt`. Existing transcripts are overwritten after successful
recognition. Language detection runs for each file.

To add speaker labels, run `./setup-speakers.sh` once and add
`--speakers` for two voices or `--speakers=3` for three. This reads the
whole recording and identifies speakers before transcription begins.
