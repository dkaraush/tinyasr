# tinyasr for Python

Python bindings for [tinyasr](../README.md) built with PyO3 (`abi3`, Python ≥ 3.11).
The package exposes the speech recognizer, the `tinylid` spoken language identifier,
and streaming, with audio decoding and model loading built into the wheel. It does not
require FFmpeg or other external native libraries.

## Installation and building

For development inside the repository:

```bash
source "$HOME/.cargo/env"
cd python
python3 -m venv .venv
.venv/bin/pip install maturin pytest numpy
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release
```

To build a wheel:

```bash
cd python
.venv/bin/maturin build --release
```

The wheel is `cp311-abi3` and contains `tinyasr/__init__.py`, `tinyasr/_hub.py`,
`tinyasr/tinyasr.abi3.so`, and the third-party license notices. The binding has its
own Cargo workspace in `python/`; the root crate is not modified.

## Quick start

```python
from tinyasr import TinyASR, lid

asr = TinyASR.from_pretrained("es")
print(asr.transcribe("meeting.mp3"))

for word in asr.transcribe_words("audio.m4a", lang="es"):
    print(f"[{word.start:6.2f} - {word.end:6.2f}] {word.text}")
```

`transcribe` returns the text directly, and `transcribe_words` returns a list of
`Word` objects with `text`, `start`, `end`, and `join`. The audio argument can be:

- a path (`str` or `os.PathLike`) to an audio file;
- `bytes`, `bytearray`, or `memoryview` containing an encoded audio file;
- a C-contiguous `float32` buffer with 16 kHz mono PCM (for example a
  `numpy.ndarray`, `array('f')`, or `memoryview`).

Supported formats:

| Format | Decoding |
|---|---|
| WAV | Built-in Rust decoder: 8/16/24/32-bit PCM and 32/64-bit float, any channel count up to 64 |
| MP3 | Symphonia |
| M4A / MP4 / AAC | Symphonia (`isomp4` + AAC) |
| WebM / MKV | Symphonia (`mkv`), with Opus through `symphonia-opus` and Vorbis through Symphonia |
| OGG / Opus / Vorbis | Symphonia + `symphonia-opus` |
| FLAC | Symphonia |

The format is detected from the stream content; the path extension is only a hint.
All decoded audio is mixed to mono and resampled to 16 kHz before being passed to the
recognizer. Decoding and inference release the GIL.

## Language identification

```python
from tinyasr import lid
from tinyasr._hub import SUPPORTED_LANGUAGES

detector = lid.Model.from_pretrained()
found = detector.detect("audio.webm", SUPPORTED_LANGUAGES)
if found is not None:
    lang, confidence = found
    print(lang, confidence)

asr = TinyASR.from_pretrained(found[0])
print(asr.transcribe("audio.webm", lang=found[0]))
```

`lid.Model.detect(audio, candidates=None)` accepts a path, encoded bytes, or a 16 kHz
`float32` buffer. `candidates` can be a comma-separated string or any iterable of
language codes; `None` or an empty value uses every language in the model. It returns
`(code, probability)` or `None`.

`SUPPORTED_LANGUAGES` (in `tinyasr._hub`) contains the language codes that have an ASR
model; the examples use it to restrict the `tinylid` candidates.

## Streaming

### Live session (`Session`)

`TinyASR.session(lang, beam=0, low_cpu=False, clock=None)` creates a session for a
single language. Feed it 16 kHz mono `float32` PCM blocks; the recommended block size
is 320 ms (`5120` samples), although `push` accepts blocks of any size.

```python
from tinyasr import TinyASR

asr = TinyASR.from_pretrained("es", para=False)
session = asr.session("es", beam=4, low_cpu=True)

state = {"committed": [], "open": [], "tail": []}

def apply(events):
    for ev in events:
        if ev.type == "commit":
            state["committed"].extend(ev.words)
            state["open"] = []
            state["tail"] = []
        elif ev.type == "replace":
            state["committed"] = list(ev.words)
            state["open"] = []
            state["tail"] = []
        elif ev.type == "partial":
            state["open"] = ev.open
            state["tail"] = ev.tail
        # ev.type == "eou" is a diagnostic (end-of-turn probability)

events = session.push(block_float32)  # 5120 samples, for example
apply(events)
apply(session.finish())
```

Event semantics:

| Event | Fields | Meaning |
|---|---|---|
| `Commit` | `type == "commit"`, `words` | Final words appended to the already committed text |
| `Partial` | `type == "partial"`, `open`, `tail` | Replaces the previous partial; `open` is the full-context part and `tail` is the streaming part |
| `Replace` | `type == "replace"`, `words` | Replaces everything committed (emitted by `finish()` when `tinypar` is loaded) |
| `Eou` | `type == "eou"`, `at`, `p` | End-of-turn diagnostic |

The visible text is `committed + open + tail`. `Session` also provides
`set_context(title=None, description=None, caption=None, score=0.0)` and
`set_context_phrases(phrases, score=0.0)` for biasing recognition.

### Chunked transcription (`Transcription`)

For recorded audio or for a second full-context pass:

```python
tr = asr.transcription("es", beam=4)
tr.set_context(title="Weekly meeting")
tr.push(block_float32)
tr.finish()

for piece in tr:          # or tr.next() until it returns None
    for word in piece:
        print(word.start, word.end, word.text)
```

`Transcription` exposes `lang`, `duration`, `position`, `progress`, `push`, `finish`,
`next`, `set_context`, `set_context_phrases`, and is iterable. `Session` and
`Transcription` are single-threaded and cannot be shared between threads.

## Exposed API

### `tinyasr` module

- `version() -> int`: core format/API version.
- `SAMPLE_RATE == 16000`, `DEFAULT_BEAM == 4`, `DEFAULT_CONTEXT_SCORE`.
- `tinyasr.lid.Model`: spoken language identification model.
- `TinyASR`, `Session`, `Transcription`, `Word`, `Commit`, `Replace`, `Partial`, `Eou`.
- `TinyASR.from_pretrained(...)` and `lid.Model.from_pretrained(...)` are attached from
  `_hub.py` when the package is imported.

### `TinyASR`

| Method / property | Description |
|---|---|
| `TinyASR.from_pretrained(model="en", *, vad=True, para=True, default_lang=None, models_dir=None, cache_dir=None, local_files_only=False, revision="main", token=None, repo_id=None)` | Resolves an alias, local model, cache entry, or Hugging Face download, decompresses `.gz`, and loads ASR + VAD + `tinypar` |
| `TinyASR.from_bytes(asr, vad)` | Loads uncompressed `.tzf` and `silero_vad.onnx` from bytes |
| `TinyASR.from_files(asr_path, vad_path)` | Loads from paths; the `.tzf` is streamed from disk |
| `set_para(para=None)` / `set_para_file(path)` | Attaches or removes `tinypar` (bytes or path) |
| `set_threads(n)` | Threads used by parallel steps in the recognizer |
| `languages` | Language codes of the model, in model order |
| `chunk_ms` | Streaming block size in milliseconds |
| `default_lang` | Language used when `lang=` is omitted; readable and writable |
| `transcribe(audio, *, lang=None, beam=0)` | Returns the text |
| `transcribe_words(audio, *, lang=None, beam=0)` | Returns `list[Word]` |
| `session(lang, *, beam=0, low_cpu=False, clock=None)` | Creates a streaming `Session` |
| `transcription(lang, *, beam=0)` | Creates a chunked `Transcription` |

`beam=0` uses `DEFAULT_BEAM`; `beam=1` is greedy. `low_cpu=True` uses greedy decoding
between sentences and reduces re-decoding for real-time use.

### `lid.Model`

| Method / property | Description |
|---|---|
| `lid.Model.from_pretrained(*, vad=True, models_dir=None, cache_dir=None, local_files_only=False, revision="main", token=None, repo_id=None)` | Loads `tinylid.bin` and, when `vad=True`, attaches Silero VAD |
| `from_bytes(data)` / `from_file(path)` | Loads `tinylid.bin` from bytes or a path |
| `languages`, `has_vad` | Model languages and whether a VAD is attached |
| `set_vad(data)` / `set_vad_file(path)` | Attaches Silero VAD |
| `set_threads(n)` | Threads for `predict_parallel` and `detect` |
| `predict(audio, *, sample_rate=16000, exact=False)` | Returns `{code: p}` probabilities for a `float32` buffer |
| `predict_parallel(audio, *, sample_rate=16000, exact=False)` | Same, using the configured threads |
| `restrict(probs, langs)` | Restricts a probability dict to the given languages |
| `detect(audio, candidates=None)` | Returns `(code, p)` or `None`; accepts a path, bytes, or buffer |
| `speech(audio)` | Returns only the speech found by VAD as `array('f')` |
| `log_mel(audio, *, sample_rate=16000)` | Log-mel of the first 30 s as `array('f')` |

`predict`, `predict_parallel`, `speech`, and `log_mel` take `float32` PCM; use `detect`
to decode files or encoded bytes.

## Model resolution

`TinyASR.from_pretrained` accepts:

- language codes and bundle names: `"es"`, `"ES"`, `"es-ES"`, `"pt_BR"`, `"fr-de"`,
  `"en-km"`, `"en-es-it-pt"`, and so on;
- paths to a `.tzf` or `.tzf.gz` file (gzip files are decompressed to a temporary file
  when needed);
- a local models directory (uses the `"en"` alias by default);
- names with an extension, such as `"en-km.tzf.gz"`.

Lookup order:

1. `models_dir` or the `TINYASR_MODELS_DIR` environment variable.
2. The local cache (`cache_dir` or the platform cache directory; `TINYASR_CACHE_DIR`
   overrides it).
3. A download from Hugging Face (`TelegramMessenger/TinyASR`, revision `main`), unless
   `local_files_only=True` or `TINYASR_OFFLINE` / `HF_HUB_OFFLINE` is set.

Additional environment variables: `TINYASR_HF_REPO`, `HF_ENDPOINT`, `HF_TOKEN`, and
`HUGGING_FACE_HUB_TOKEN`. Local and remote `.gz` files are decompressed transparently.

`vad` and `para` accept `True` (resolve automatically), a path, bytes, or `False`. In
`TinyASR`, `vad` is required and `para=False` disables paragraph formatting. In
`lid.Model`, `vad=False` disables the VAD.

`default_lang` is inferred from the alias or path when not passed explicitly
(`"es-ES"` → `"es"`, `"pt_BR"` → `"pt"`, `"en-km.tzf.gz"` → `"en"`, `"zh-CN"` → `"zh"`,
`"nb"` → `"no"`). `from_files` leaves it as `None`; for a multilingual model, pass
`lang=` or set `asr.default_lang`.

## What was added over the original implementation

The original core is a Rust library with a C API and WebAssembly support; this binding
does not modify its code and builds on top of it. The additions live in `python/`:

- **PyO3 bindings** in `python/src/`, providing the `tinyasr` package and the
  `tinyasr.lid` submodule as an `abi3` wheel for Python 3.11 and newer.
- **High-level Python API**: `TinyASR.from_pretrained`, `transcribe`, and
  `transcribe_words` return text or a word list directly and accept a path, encoded
  bytes, or a `float32` buffer in the same call.
- **Audio decoding in Rust**: a built-in WAV decoder plus lossy formats (MP3, M4A/MP4,
  WebM/MKV, OGG, and FLAC) via Symphonia and `symphonia-opus`, including mono downmixing
  and resampling to 16 kHz. This did not exist in the core and does not depend on
  FFmpeg.
- **Ergonomic model loading**: alias and multilingual bundle resolution, local/cache/
  Hugging Face lookup, `.gz` decompression, and inferred `default_lang`. Previously
  these were the C API user's responsibility.
- **Audio input for `tinylid`**: `lid.Model.detect` accepts the same formats as
  `transcribe`, not only pre-decoded PCM.
- **Python streaming objects**: `Word`, `Commit`, `Replace`, `Partial`, `Eou`,
  `Session`, and iterable `Transcription`, with the GIL released around heavy calls and
  `lid.Model.from_pretrained`.
- **Examples, tests, and fixtures**: `examples/transcribe_file.py`,
  `examples/stream_microphone.py`, API tests, and `tests/fixtures/audio.wav` together
  with its MP3, M4A, WebM, OGG, and FLAC conversions generated with FFmpeg. The tests
  do not need FFmpeg at runtime.

Already part of the core: ASR inference, the `.tzf` model format, Silero VAD
integration, `tinypar`, `tinylid`, streaming with events, and language identification.

## Examples

- `examples/transcribe_file.py`: transcribes a file (WAV, MP3, M4A, WebM, OGG, or
  FLAC), with optional timestamps, thread count, `--model`, `--models-dir`, and
  automatic language detection through `tinylid` when `--lang` is omitted.
- `examples/stream_microphone.py`: live microphone transcription using 320 ms blocks.
  It requires `pip install sounddevice numpy` (neither is a dependency of the wheel).

```bash
python examples/transcribe_file.py audio.mp3 --lang es
python examples/transcribe_file.py audio.webm --timestamps
python examples/stream_microphone.py --lang es --low-cpu
```

## Tests

```bash
cd python
.venv/bin/pytest -q tests
```

The tests use the real models in `../models/` and check, among other things, decoding
of the compressed formats against the expected transcription, language detection on
those files, and streaming sessions.

## Licenses

tinyasr itself is Apache-2.0. The binding includes Symphonia 0.6.1 and
`symphonia-opus` 0.1.3, both under MPL-2.0; the notices and license text are in
`THIRD_PARTY_NOTICES.md` and `licenses/MPL-2.0.txt`, and both files are included in the
wheel.
