"""Measure multi-pass decoding against fixed automatic and specialist baselines."""

import json
import sys
from pathlib import Path

from corpus import WORK, digest, load
from evaluate import evaluate
from media_eval import check
from report import compare, verify
from turns import turns

RELEASE = Path("release/TinyASR-FA-EN")
MODEL = WORK / "cross-8.tzf"


def run(dev=False):
    if dev:
        evaluate(MODEL, load("dev"), "assist-dev", mode="turns", specialists="assist")
        return
    for name, rows in (
        ("test", load("test")),
        ("phone", load("phone-test")),
        ("media", check()),
        ("fresh-fa", load("fresh-fa")),
        ("turns-test", turns("test")),
    ):
        evaluate(MODEL, rows, "assist-" + name, mode="turns", specialists="assist")


def report():
    if digest(MODEL.read_bytes()) != digest((RELEASE / "en-fa-tuned.tzf").read_bytes()):
        raise ValueError("Unexpected bilingual model")
    for filename in ("en-ru-uk.tzf", "fa.tzf", "silero_vad.onnx", "tinylid.bin"):
        if (WORK / filename).read_bytes() != (RELEASE / filename).read_bytes():
            raise ValueError("Unexpected file: " + filename)
    results = dict(
        model=verify(MODEL),
        calibration=1.25,
        context=1.3,
        beam=4,
        test=compare("base-auto-test", "assist-test"),
        previous=compare("routed-test", "assist-test"),
        telephone=compare("base-phone", "assist-phone"),
        fresh_persian=compare("base-fresh-fa", "assist-fresh-fa"),
        constructed_turns=compare("base-turns-test", "assist-turns-test"),
    )
    media = dict(
        samples=120,
        seconds=sum(r["seconds"] for r in check()),
        source="areffarhadi/persian-media-eval",
        split="test",
        revision="87e6a08541dc854b932297e9ef2b2948b29d109c",
        selection="first 120 distinct source ids sorted by SHA256 of filename",
    )
    for tag in ("media-quality", "assist-media", "media-podcast", "media-fa"):
        media[tag] = compare("media-base", tag)["media"]
    results["media"] = media
    (RELEASE / "assisted-metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        run("--dev" in sys.argv)
