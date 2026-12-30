"""Pairwise comparison for the literal --mixed and --podcast runner paths."""

import json
from pathlib import Path

from corpus import BASE, load
from evaluate import evaluate
from phone_eval import alternate
from report import compare, verify

if __name__ == "__main__":
    release = Path("release/TinyASR-FA-EN")
    rows = load("phone-test")
    result = {}
    for name, model in [
        ("base", BASE),
        ("podcast", release / "en-fa-podcast.tzf"),
        ("mixed", release / "en-fa-tuned.tzf"),
    ]:
        key = "direct-" + name
        evaluate(model, rows, key)
        result[name] = dict(affix_spacing_wer=alternate(key)["free"]["wer"])
        if name != "base":
            result[name].update(weights_only=compare("direct-base", key), model=verify(model))
    (release / "phone-metrics.json").write_text(json.dumps(result, indent=2) + "\n")
