#!/usr/bin/env python3
"""Live microphone transcription with tinyasr.

Streams 16 kHz mono audio to a ``Session`` in 320 ms blocks and shows the
open sentence as it changes; committed words never change (except for a final
``Replace`` when tinypar is loaded at the end).

Install microphone support first:
    pip install sounddevice numpy

Examples:
    python examples/stream_microphone.py --lang es
    python examples/stream_microphone.py --lang en --duration 15
    python examples/stream_microphone.py --lang es --device 2 --low-cpu

Press Ctrl+C (or let --duration elapse) to finish and print the final text.
"""

import argparse
import queue
import sys
import time
from pathlib import Path

from tinyasr import TinyASR

SAMPLE_RATE = 16000
BLOCK_SAMPLES = 5120  # 320 ms, the streaming chunk of tinyasr
REPO_MODELS = Path(__file__).resolve().parents[2] / "models"


def join_words(words) -> str:
    out = []
    for w in words:
        if out and not w.join and not out[-1].endswith("\n"):
            out.append(" ")
        out.append(w.text)
    return "".join(out)


class LiveText:
    """Accumulates session events into committed + open + tail words."""

    def __init__(self) -> None:
        self.committed = []
        self.open = []
        self.tail = []

    def apply(self, events) -> None:
        for ev in events:
            if ev.type == "commit":
                self.committed.extend(ev.words)
                self.open = []
                self.tail = []
            elif ev.type == "replace":
                self.committed = list(ev.words)
                self.open = []
                self.tail = []
            elif ev.type == "partial":
                self.open = ev.open
                self.tail = ev.tail
            # "eou" is a diagnostic (end-of-turn probability); nothing to show.

    @property
    def text(self) -> str:
        return join_words(self.committed + self.open + self.tail)


def main() -> int:
    try:
        import sounddevice as sd
    except ImportError:
        print("microphone support needs sounddevice: pip install sounddevice numpy", file=sys.stderr)
        return 1

    ap = argparse.ArgumentParser(description="Stream microphone audio to tinyasr")
    ap.add_argument("--lang", help="language of the session (default: inferred from --model, else en)")
    ap.add_argument("--model", help="model alias, name, or .tzf[.gz] path (default: --lang)")
    ap.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_MODELS if REPO_MODELS.is_dir() else None,
        help="directory with local model files (default: repo models/ or cache/HF)",
    )
    ap.add_argument("--beam", type=int, default=4, help="beam width (1 = greedy/fastest)")
    ap.add_argument("--low-cpu", action="store_true", help="use greedy mid-sentence and fewer re-decodes")
    ap.add_argument("--no-para", action="store_true", help="disable tinypar paragraph formatting")
    ap.add_argument("--device", help="input device name or index (default: system default)")
    ap.add_argument("--duration", type=float, help="stop after this many seconds")
    args = ap.parse_args()

    asr = TinyASR.from_pretrained(
        args.model or args.lang or "en",
        models_dir=args.models_dir,
        para=not args.no_para,
    )
    lang = args.lang or asr.default_lang
    if lang is None:
        print("pass --lang: this model has several languages", file=sys.stderr)
        return 1
    session = asr.session(lang, beam=args.beam, low_cpu=args.low_cpu)
    state = LiveText()
    audio_q: queue.Queue = queue.Queue()

    def on_audio(indata, frames, time_info, status) -> None:
        if status:
            print(status, file=sys.stderr)
        audio_q.put(indata[:, 0].copy())

    def update(events) -> None:
        before = state.text
        state.apply(events)
        current = state.text
        if current != before and sys.stdout.isatty():
            sys.stdout.write("\r\x1b[K" + current)
            sys.stdout.flush()

    started = time.monotonic()
    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=BLOCK_SAMPLES,
            device=args.device,
            callback=on_audio,
        ):
            while args.duration is None or time.monotonic() - started < args.duration:
                try:
                    block = audio_q.get(timeout=0.25)
                except queue.Empty:
                    continue
                update(session.push(block))
    except KeyboardInterrupt:
        pass
    finally:
        update(session.finish())
        if sys.stdout.isatty():
            sys.stdout.write("\r\x1b[K")
        print(state.text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
