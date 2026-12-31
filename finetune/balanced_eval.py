"""Verify language evidence and learned Persian word boundaries, end to end."""

import argparse
import json
from pathlib import Path

from corpus import WORK, digest, load
from evaluate import evaluate
from media_eval import check
from report import compare, verify
from spacing import write_rules

MODEL = WORK / "refine-2.tzf"
RELEASE = Path("release/TinyASR-FA-EN")


def measure(name, rows):
    return evaluate(MODEL, rows, "balanced-" + name, mode="turns", specialists="balanced")


def validate():
    write_rules(WORK / "spacing.tsv")
    items = load("dev") + load("extra-dev")
    old = evaluate(MODEL, items, "original-combined-dev", mode="turns", specialists="assist")
    balanced = measure("dev", items)
    if balanced["all"]["wer"] >= old["all"]["wer"]:
        raise ValueError("No validation gain")


def report():
    if MODEL.read_bytes() != (RELEASE / "en-fa-conversation.tzf").read_bytes():
        raise ValueError("Unexpected conversation weights")
    rules = (WORK / "spacing.tsv").read_bytes()
    (RELEASE / "spacing.tsv").write_bytes(rules)
    scores = dict(
        model=verify(MODEL),
        rules_sha256=digest(rules),
        beam=4,
        rules=len(rules.splitlines()),
        test=compare("base-auto-test", "balanced-test"),
        validation={
            "previous_decoder": json.loads((WORK / "original-combined-dev.json").read_text()),
            "current_decoder": json.loads((WORK / "balanced-dev.json").read_text()),
        },
        previous_decoder=compare("refine-2-assisted-test", "balanced-test"),
        earlier_default=compare("assist-test", "balanced-test"),
        fresh_fa=compare("base-fresh-fa", "balanced-fresh-fa"),
        media=compare("media-base", "balanced-media"),
        phone=compare("base-phone", "balanced-phone"),
    )
    (RELEASE / "balanced-metrics.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["validate", "test", "additional", "report"])
    arg = p.parse_args()
    if arg.part == "validate":
        validate()
    elif arg.part == "test":
        measure("test", load("test"))
    elif arg.part == "additional":
        measure("fresh-fa", load("fresh-fa"))
        measure("media", check())
        measure("phone", load("phone-test"))
    else:
        report()
