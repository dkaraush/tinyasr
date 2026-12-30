"""Measure the unmodified Persian specialist shipped for --fa."""

import json
from pathlib import Path

from corpus import WORK, load
from evaluate import evaluate
from phone_eval import alternate
from report import compare

if __name__ == "__main__":
    release = Path("release/TinyASR-FA-EN")
    evaluate(WORK / "fa.tzf", load("phone-test"), "direct-fa")
    data = compare("direct-base", "direct-fa")
    data["affix_spacing_wer"] = alternate("direct-fa")["free"]["wer"]
    (release / "fa-specialist.json").write_text(json.dumps(data, indent=2) + "\n")
