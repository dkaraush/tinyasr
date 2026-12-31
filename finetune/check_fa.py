"""Fresh monolingual check for the automatic routing policy."""

import json
from pathlib import Path

from corpus import BASE, WORK, fleurs, load, normalize
from download import DATA, FLEURS, get
from evaluate import evaluate

if __name__ == "__main__":
    url = FLEURS + "fa_ir/"
    get(url + "dev.tsv", DATA / "fa_ir-dev.tsv")
    get(url + "audio/dev.tar.gz", DATA / "fa_ir-dev.tar.gz", 64 << 20)
    old = sum((load(s) for s in ("train", "dev", "test")), [])
    prompts = {normalize(x["ref"]) for x in old}
    hashes = {x["sha256"] for x in old}
    examples = [
        dict(x, split="test")
        for x in fleurs("fa_ir", "dev")
        if normalize(x["ref"]) not in prompts and x["sha256"] not in hashes
    ]
    (WORK / "fresh-fa.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in examples)
    )
    evaluate(BASE, examples, "base-fresh-fa", mode="auto")
    evaluate(
        Path("release/TinyASR-FA-EN/en-fa-tuned.tzf"),
        examples,
        "quality-fresh-fa",
        mode="turns",
        specialists=True,
    )
