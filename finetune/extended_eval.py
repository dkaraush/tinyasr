"""Choose the public-speech candidate by dev WER, then measure on fixed holdouts."""

import json
import shutil
from pathlib import Path

from corpus import WORK, load
from evaluate import evaluate
from phone_eval import alternate
from report import compare, verify


def choose():
    scores = {}
    for epoch in (4, 6, 8):
        result = json.loads((WORK / f"speech-{epoch}-dev.json").read_text())
        scores[epoch] = result["all"]["wer"]
    return min(scores, key=scores.get)


def main():
    release = Path("release/TinyASR-FA-EN")
    epoch = choose()
    selected = WORK / f"speech-{epoch}.tzf"
    print("Selected", selected, flush=True)
    model = release / "en-fa-podcast.tzf"
    shutil.copyfile(selected, model)
    evaluate(model, load("test"), "speech-test")
    evaluate(model, load("phone-test"), "speech-phone", mode="turns", specialists=True)
    train = load("aligned") + load("phone") + load("podcast")
    data = dict(
        model=verify(model),
        epochs=epoch,
        clips=len(train),
        seconds=sum(x["seconds"] for x in train),
        podcast_clips=len(load("podcast")),
        phone_clips=len(load("phone")),
        weights_only=compare("base-test", "speech-test"),
        routed_phone=compare("base-phone", "routed-phone"),
        extended_routed_phone=compare("base-phone", "speech-phone"),
        affix_spacing_wer={
            name: alternate(name)["free"]["wer"]
            for name in ("base-phone", "routed-phone", "speech-phone")
        },
    )
    (release / "podcast-metrics.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
