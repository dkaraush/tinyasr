# TinyASR Node CLI

From the repository root, build the native engine once on the computer
that will run it. The build needs Rust, Cargo, a C compiler and the Node.js
headers on Linux. Set `NODE_INCLUDE` to the directory containing `node_api.h`
if your Node installation keeps it elsewhere. The local Rust build works
offline. Rebuild after moving machines or changing the Rust source.

```sh
./cli/build-native.sh
./tinyasr.js input.m4a
./tinyasr.js input.m4a transcript.txt
./tinyasr.js --threads=3 --beam=1 input.m4a
```

The default is native Rust with two threads and beam 4. Use `--engine=wasm`
or `--engine=relaxed` to run the checked-in WebAssembly binaries without
building Rust. Both default to one thread. All engines accept `--threads=N`
and `--beam=1` for the browser demo's faster greedy decoding. Changing the
beam or engine can change the wording.

Audio is decoded with FFmpeg or the FFmpeg WebAssembly build in
`~/lif-os/public/System/ffmpeg/`. A file without an output path streams to
stdout. Diagnostics and progress go to stderr. The clock shows the audio
position in `MM:SS` during decoding and transcription. Speaker identification
keeps `00:00 / duration` visible. It starts at 0% while finding speech, then
reports the percentage of voice embeddings processed. The final line shows
the recording length and speed relative to real time.

```sh
./tinyasr.js --engine=relaxed --threads=4 --beam=1 input.m4a
./tinyasr.js recordings/
./tinyasr.js recordings/ existing-output-dir/
./tinyasr.js --list=files.txt
```

Use a trailing slash for directory arguments. The output directory must
already exist. In directory mode, `abc.m4a` produces `abc.txt` and `abc.json`.
An explicit output such as `notes.txt` produces `notes.txt` and `notes.json`.
When the destination text file exists, the CLI prints `already done` and
skips that file, even if its JSON is missing. This also applies to `--json`
replay. Choose a new output path to regenerate a transcript.
A single input without an output path writes only text to stdout.

`--list=files.txt` reads a UTF-8 file once and processes one audio path per
line in order. Relative paths start in the current working directory.
Absolute paths and `~/` work too. Blank lines and existing `.txt` and `.json`
entries are ignored. Missing files and unsupported names are reported.
By default each recording gets its own adjacent `.txt` and `.json` files.
You can also supply an existing output directory ending in `/`.
List mode skips complete pairs and writes only missing outputs for
incomplete pairs. Use `--json` separately for replay.

All audio backends default to `--speakers=2`. The short form `--speakers`
also selects two. Use `--speakers=3` for three speakers or `--no-speakers`
to skip identification. A change of speaker starts a new line. Labels are
`א:`, `ב:` in Hebrew and `A:`, `B:` in other languages. Use `--ann` for
sentence and speaker timestamps such as `[01:23] A:`. Timing and speaker
assignments are estimates. The requested count guides clustering.
During overlapping speech the label goes to the speaker covering more
of the word, keeping the previous speaker on a tie. The transcript can
therefore use fewer speakers than the detector reports.

```sh
./tinyasr.js --ann abc.m4a abc.txt
./tinyasr.js --json abc.json
./tinyasr.js --json --no-ann abc.json plain.txt
./tinyasr.js --json --ann recordings/ existing-output-dir/
```

Both TinyASR CLIs read the same JSON format. Replay uses the original
annotation setting unless overridden with `--ann` or `--no-ann`. It reads
only `.json` files in directory mode, leaves the JSON untouched and
requires no audio, models or native build.

The JSON includes the source filename, language and detection probability
when available, duration in seconds, sample count and rate, and engine
settings. `turns` records speaker intervals and original IDs. `speakerCount`
counts voices in those intervals, and `wordSpeakers` lists the speaker
numbers actually assigned to words. `segments`
contains the text used for replay, with start and end times in seconds,
speaker numbers starting at 1, and timed `words`. `windows` preserves
engine-specific decoder output, including raw words or frame and
confidence data.

Run `./setup-speakers.sh` once to install the speaker models, or use
`--no-speakers` to run without them.
