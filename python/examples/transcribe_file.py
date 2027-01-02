#!/usr/bin/env python3
"""Transcribe an audio file with tinyasr.

Supports WAV, MP3, M4A/MP4, WebM/MKV, OGG and FLAC files.

Minimal use from Python:
    from tinyasr import TinyASR

    asr = TinyASR.from_pretrained("es")
    print(asr.transcribe("audio.mp3"))       # or encoded audio bytes

Examples:
    python examples/transcribe_file.py audio.mp3 --lang es
    python examples/transcribe_file.py audio.m4a --lang es --timestamps
    python examples/transcribe_file.py audio.webm
    python examples/transcribe_file.py audio.wav --model ../models/en-km.tzf.gz --lang km

If --lang is omitted, tinylid detects the spoken language first. Models are
looked up in --models-dir (default: the repository's models/ folder when
present), the local cache, or downloaded from Hugging Face.
"""

import argparse
import sys
from pathlib import Path

from tinyasr import TinyASR, lid
from tinyasr._hub import SUPPORTED_LANGUAGES

REPO_MODELS = Path(__file__).resolve().parents[2] / "models"


def join_words(words) -> str:
    out = []
    for w in words:
        if out and not w.join and not out[-1].endswith("\n"):
            out.append(" ")
        out.append(w.text)
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Transcribe an audio file with tinyasr")
    ap.add_argument("audio", type=Path, help="input audio file (WAV, MP3, M4A, WebM, OGG, FLAC)")
    ap.add_argument("--lang", help="language code (e.g. en, es); omit to detect with tinylid")
    ap.add_argument("--model", help="model alias, name, or .tzf[.gz] path (default: --lang)")
    ap.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_MODELS if REPO_MODELS.is_dir() else None,
        help="directory with local model files (default: repo models/ or cache/HF)",
    )
    ap.add_argument("--beam", type=int, default=4, help="beam width (1 is greedy/fastest)")
    ap.add_argument("--threads", type=int, default=1, help="threads for decoding (1 = caller only)")
    ap.add_argument("--no-para", action="store_true", help="disable tinypar paragraph formatting")
    ap.add_argument("--timestamps", action="store_true", help="print each word with its times")
    args = ap.parse_args()

    try:
        lang = args.lang
        if lang is None and args.model is None:
            detector = lid.Model.from_pretrained(models_dir=args.models_dir)
            found = detector.detect(args.audio, SUPPORTED_LANGUAGES)
            if found is None:
                print("no speech detected", file=sys.stderr)
                return 1
            lang, confidence = found
            print(f"detected language: {lang} ({confidence:.2f})", file=sys.stderr)

        asr = TinyASR.from_pretrained(
            args.model or lang,
            models_dir=args.models_dir,
            para=not args.no_para,
        )
        if args.threads > 1:
            asr.set_threads(args.threads)

        if args.timestamps:
            words = asr.transcribe_words(args.audio, lang=lang, beam=args.beam)
            for w in words:
                if w.text in ("\n", "\n\n"):
                    print()
                else:
                    print(f"[{w.start:6.2f} - {w.end:6.2f}] {w.text}")
            print(join_words(words))
        else:
            print(asr.transcribe(args.audio, lang=lang, beam=args.beam))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
