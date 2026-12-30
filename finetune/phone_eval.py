"""Post-selection test of telephone recordings, including an alternate spacing diagnostic."""

import argparse
import json
import re
from pathlib import Path

from corpus import BASE, WORK, load, normalize
from evaluate import evaluate, score


def standardize(text):
    text = normalize(text)
    text = re.sub(r"\b(نمی|می)\s+(?=[آ-ی])", r"\1", text)
    return re.sub(r"(?<=[آ-ی])\s+(ها|های|هایی|تر|ترین|ام|ات|اش|مان|تان|شان)\b", r"\1", text)


def alternate(name):
    rows = []
    for line in (WORK / f"{name}.predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        rows.append(dict(row, ref=standardize(row["ref"]), hyp=standardize(row["hyp"])))
    return score(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("name")
    p.add_argument("--baseline", action="store_true")
    args = p.parse_args()
    items = load("phone-test")
    if args.baseline:
        evaluate(BASE, items, "base-phone", mode="auto")
    evaluate(args.model, items, args.name, mode="turns", specialists=True)
    for name in ("base-phone", args.name):
        print(name, "with affix spacing normalized", alternate(name)["free"]["wer"])
