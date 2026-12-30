"""Export raw joiner inputs and verify native projections on matching training audio."""

import re

import numpy as np
from align import read_example
from corpus import WORK, load, run
from tzf import Joiner

START = WORK / "refine-4.tzf"
RAW = WORK / "raw"
ENC = "joiner.encoder_proj"
DEC = "joiner.decoder_proj"
OUT = "joiner.output_linear"


def items():
    rows = [
        r for name in ("aligned", "cross", "phone", "podcast", "more-bilingual") for r in load(name)
    ]
    if not all(r["split"] == "train" for r in rows):
        raise ValueError("Non-training label in projection inputs")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training feature")
    return rows


def path(row):
    return RAW / (row["id"] + ".bin")


def prepare(rows):
    RAW.mkdir(exist_ok=True)
    jobs = []
    for r in rows:
        if path(r).exists():
            continue
        label = re.sub(r"[^\w\s\u200c.,?!،؟'\-]", " ", r["ref"])
        jobs.append(("raw-" + r["lang"], r["pcm"], label, path(r)))
    if jobs:
        for i in range(0, len(jobs), 150):
            replies = run(START, jobs[i : i + 150])
            if any(x != "ok" for x in replies):
                raise ValueError([x for x in replies if x != "ok"][:3])
            print("native", i + len(replies), flush=True)


def native_input(a):
    """Match TinyASR's per-row INT8 activation, rounding ties away from zero."""
    peak = np.max(np.abs(a), axis=1, keepdims=True)
    inverse = np.divide(np.float32(127), peak, out=np.zeros_like(peak), where=peak != 0)
    scaled = a * inverse
    magnitude = np.abs(scaled)
    whole = np.floor(magnitude)
    rounded = whole + ((magnitude - whole) >= 0.5)
    return np.copysign(rounded, scaled) * (peak / np.float32(127))


def check(row, model):
    old = read_example(row["feature"])
    raw = read_example(path(row))
    np.testing.assert_array_equal(raw[2], old[2])
    if raw[3] != old[3]:
        raise ValueError("Inconsistent vocabulary")
    for idx, layer in enumerate((ENC, DEC)):
        w, b = model.parameters(layer)
        projected = native_input(raw[idx]) @ w.T + b
        np.testing.assert_allclose(projected, old[idx], atol=0.0002, rtol=0.0001)


if __name__ == "__main__":
    data = items()
    model = Joiner(START)
    prepare(data[:2])
    check(data[0], model)
    print("raw outputs match projected states", flush=True)
    prepare(data)
    for r in data:
        check(r, model)
    print("verified", len(data), flush=True)
