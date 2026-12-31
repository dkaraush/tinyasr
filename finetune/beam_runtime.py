"""Local selection among TinyASR transcripts. Runs with the standard library."""

# Mac system Python may be older than 3.10. Reject odd or unequal pairs explicitly.
# ruff: noqa: B905
import json
import math
import re
import sys
import unicodedata
from pathlib import Path


def clean(s):
    s = unicodedata.normalize("NFKC", s).translate(str.maketrans("يىك’", "ییک'"))
    s = re.sub(r"[\u064b-\u065f\u0640\u200e\u200f\ufeff]", "", s)
    return " ".join(s.split())


def normalize(s):
    s = clean(s).casefold().replace("\u200c", "").replace("'", "")
    s = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in s)
    return " ".join(re.sub(r"[\W_]+", " ", s).split())


def parse(line):
    parts = []
    for row in line.split("\x1f"):
        fields = row.split("\t")
        if (
            len(fields) < 2
            or len(fields) > 26
            or len(fields) % 2
            or fields[0] not in ("en", "fa", "mixed")
        ):
            raise ValueError("Invalid candidate fields")
        pairs = [(float(score), raw) for score, raw in zip(fields[2::2], fields[3::2])]
        if any(not math.isfinite(s) for s, _ in pairs) or any(
            x[0] < y[0] for x, y in zip(pairs, pairs[1:])
        ):
            raise ValueError("Invalid or unsorted scores")
        parts.append(dict(branch=fields[0], anchor=fields[1], paths=pairs))
    return parts


def vocab_features(seq, freq):
    latin = 0
    known = [0.0, 0.0]
    prob = [0.0, 0.0]
    miss = [0.0, 0.0]
    pieces = short = characters = digits = 0
    for word in seq:
        alphabet = int(any("a" <= c <= "z" for c in word))
        if alphabet:
            latin += 1
            if any("آ" <= c <= "ی" for c in word):
                pieces += 1
        if any(c.isdigit() for c in word):
            digits += 1
            continue
        if len(word) == 1:
            short += 1
        characters += len(word)
        f = freq.get(word)
        if f:
            known[alphabet] += 1
            prob[alphabet] += math.log(f) / 10
        else:
            miss[alphabet] += len(word) / 5
    repeat = sum(a == b for a, b in zip(seq, seq[1:]))
    return [len(seq), characters / 5, short, digits, repeat, pieces, latin, *known, *prob, *miss]


def paths(span):
    # Compare complete candidate texts. Preserve original punctuation if
    # several spellings normalize to the same words.
    anchor = span["anchor"]
    seq = normalize(anchor)
    candidates = {}
    for ll, raw in span["paths"]:
        key = normalize(raw)
        if key and key not in candidates:
            candidates[key] = (ll, raw)
    if not seq or not candidates:
        return [(0.0, anchor)]
    top = next(iter(candidates.values()))[0]
    return [(candidates.get(seq, (top,))[0] - top, anchor)] + [
        (ll - top, raw) for k, (ll, raw) in candidates.items() if k != seq
    ]


def dot(x, y):
    if len(x) != len(y):
        raise ValueError("Wrong number of scoring coefficients")
    return math.fsum(a * b for a, b in zip(x, y))


def choose(span, coef, freq, threshold=0.0):
    options = paths(span)
    scores = [dot([ll, *vocab_features(normalize(raw).split(), freq)], coef) for ll, raw in options]
    scores[0] += threshold
    return options[max(range(len(options)), key=scores.__getitem__)][1]


def main():
    root = Path(__file__).resolve().parent
    params = json.loads((root / "lexical.json").read_text(encoding="utf-8"))
    freq = params["frequencies"]
    for row in sys.stdin:
        chunks = []
        for span in parse(row.rstrip("\n")):
            text = choose(span, params["coefficients"][span["branch"]], freq, params["threshold"])
            if text:
                chunks.append(text)
        print(" ".join(chunks))


if __name__ == "__main__":
    main()
