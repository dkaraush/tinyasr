"""Learn conservative Persian word boundaries from public training transcripts."""

import collections
import re

from corpus import WORK, clean, load, normalize
from download import DATA

ZWNJ = "\u200c"
TOKEN = re.compile(r"[آ-ی]{2,}( [آ-ی]{2,})?")


def training_text():
    # The original and enlarged dev sets come from the upstream train archive.
    dev = {normalize(x["ref"]) for s in ("dev", "extra-dev") for x in load(s)}
    refs = {}
    for row in (DATA / "fa_ir-train.tsv").read_text().splitlines():
        text = clean(row.split("\t")[2])
        key = normalize(text)
        if key and key not in dev:
            refs.setdefault(key, text)
    for part in ("test", "fresh-fa", "phone-test", "media-test"):
        if {normalize(x["ref"]) for x in load(part)} & refs.keys():
            raise ValueError(f"Overlap with {part}")
    return sorted(refs.values())


def learn(sentences, minimum=6, ratio=3):
    joined, sequences = collections.Counter(), collections.Counter()
    for sentence in sentences:
        for w in sentence.split():
            if w.count(ZWNJ) == 1:
                parts = [normalize(x) for x in w.split(ZWNJ)]
                if all(len(x) >= 2 for x in parts):
                    joined[" ".join(parts)] += 1
        seq = normalize(sentence).split()
        sequences.update(seq)
        sequences.update(
            a + " " + b for a, b in zip(seq, seq[1:], strict=False) if len(a) > 1 and len(b) > 1
        )
    pairs = {w for w in sequences if " " in w} | set(joined)
    changes = {}
    for pair in sorted(pairs):
        if not TOKEN.fullmatch(pair):
            continue
        glued = pair.replace(" ", "")
        separate = sequences[pair]
        if separate >= minimum and separate >= ratio * (sequences[glued] + 1) and not joined[pair]:
            if glued not in changes or separate > sequences[changes[glued]]:
                changes[glued] = pair
        if joined[pair] >= minimum and joined[pair] >= ratio * (separate + 1):
            changes[pair] = pair.replace(" ", ZWNJ)
    return changes


def write_rules(dest):
    sentences = training_text()
    rules = learn(sentences)
    dest.write_text("".join(a + "\t" + b + "\n" for a, b in sorted(rules.items())))
    print("training sentences", len(sentences), "spacing rules", len(rules), flush=True)


if __name__ == "__main__":
    write_rules(WORK / "spacing.tsv")
