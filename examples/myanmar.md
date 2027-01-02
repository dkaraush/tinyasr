# Myanmar (Burmese) example

TinyASR ships a dedicated Burmese model (`models/my.tzf.gz`, 34.2 MiB
gzipped; FLEURS WER 6.8 in the README benchmark table). This page shows
the minimal C API usage and one independent field test, so Burmese users
do not have to guess the language code or audio format.

## Minimal C example

Audio must be mono float, 16 kHz, in `[-1, 1]`. One language per
recognition: pass `"my"` exactly (not a list).

```c
#include "tinyasr.h"
#include <stdio.h>

int main(void) {
    char err[512];
    /* Uncompressed .tzf + Silero VAD .onnx paths */
    tinyasr_models *m = tinyasr_load_file("my.tzf", "silero_vad.onnx",
                                          err, sizeof err);
    if (!m) { fprintf(stderr, "%s\n", err); return 1; }

    tinyasr_file *f = tinyasr_file_new(m, "my", 0, err, sizeof err);
    if (!f) { fprintf(stderr, "%s\n", err); return 1; }

    /* Feed 16 kHz mono float samples, then read the JSON result
       (text, punctuation and word timestamps) per tinyasr.h. */
    return 0;
}
```

## Independent test notes (2026-12-29)

Tested with the prebuilt single-thread WASM build (beam = 4) on Burmese
TTS narration with a known script. CER = character edit distance /
ground-truth characters, spaces and punctuation stripped, NFC.

| Clip | Audio | Speed | CER |
|---|---|---|---|
| Clean narration | 45.7 s | 2.7x realtime | 5.4% |
| Many English loanwords | 32.6 s | 3.0x realtime | 14.0% |
| Loanword clip + pink noise | 32.6 s | 2.5x realtime | 15.8% |

Observations:

- Output is proper Unicode Burmese: combining marks and stacked
  characters are correct, with phrase spacing, punctuation and
  word-level timestamps.
- Most errors are English loanwords transliterated into Burmese script
  (e.g. "scan" -> "စကန်", "Flash" -> "ဖလက်") and small phonetic slips.
  Meaning is almost always recoverable; a proofreading pass helps for
  code-switched speech.
- Caveat: this is clean TTS plus synthetic noise, not real-world audio
  (music, overlapping speech and dialects were not tested).
