"""Generate native training-only N-best paths, without transcript prompts."""

import argparse
import collections
import struct
import tempfile
import time
from pathlib import Path

import numpy as np
from corpus import WORK, digest, load, normalize, run
from rapidfuzz.distance import Levenshtein
from specialists import MODELS
from tzf import Joiner

MODELS = {"mixed": WORK / "refine-2.tzf", **MODELS}
NBEST = 8
RISK = WORK / "risk"


def sources(key):
    if key == "mixed":
        rows = [r for r in load("aug") if r["group"] == "mixed"]
    else:
        rows = load("tdt-" + key) + load("tdt-" + key + "-extra")
    if len(rows) != len({r["sha256"] for r in rows}) or any(
        r["split"] != "train" or r["group"] != key for r in rows
    ):
        raise ValueError("Invalid N-best training partition")
    if key == "mixed":
        originals = {r["id"]: r for r in load("aligned") if r["group"] == "mixed"}
        for r in rows:
            source = originals[r["id"].removeprefix("aug-")]
            if r["ref"] != source["ref"] or source["split"] != "train":
                raise ValueError("Augmentation provenance mismatch")
    for name in ("dev", "extra-dev", "fresh-fa", "phone-test", "media-test", "test"):
        held = load(name)
        for identify in (lambda r: r["sha256"], lambda r: normalize(r["ref"])):
            if set(map(identify, rows)) & set(map(identify, held)):
                raise ValueError("Overlap with " + name)
    return rows


def unpack(data):
    if data[:4] != b"NB01":
        raise ValueError("Not a native beam export")
    frames, width, vocab, count = struct.unpack_from("<4I", data, 4)
    if not (0 < frames <= 512 and width == 512 and vocab in (1056, 2080) and 0 < count <= 32):
        raise ValueError("Unexpected N-best shape")
    start = 20

    def matrix(n):
        nonlocal start
        r = np.frombuffer(data, "<f4", n * width, start).reshape(n, width)
        start += 4 * n * width
        if not np.isfinite(r).all():
            raise ValueError("Invalid state")
        return r

    enc = matrix(frames)
    paths = []
    for _ in range(count):
        score, length = struct.unpack_from("<fI", data, start)
        start += 8
        ids = np.frombuffer(data, "<u4", length, start).astype("int64")
        start += 4 * length
        if not np.isfinite(score) or np.any((ids < 1) | (ids >= vocab)):
            raise ValueError("Invalid path")
        if paths and score > paths[-1][0]:
            raise ValueError("Unsorted beam scores")
        paths.append((score, ids, matrix(length + 1)))
    if start != len(data):
        raise ValueError("Unexpected extra bytes")
    return enc, vocab, paths


def candidates(item, paths, pieces):
    # Match the native word join convention and ignore the EOU symbol.
    ref = normalize(item["ref"]).split()
    unique = {}
    for score, ids, dec in paths:
        hyp = normalize("".join(pieces[i] for i in ids if i != 12).replace("▁", " "))
        if hyp and hyp not in unique:
            errors = Levenshtein.distance(ref, hyp.split())
            unique[hyp] = (errors, score, ids, dec)
    return list(unique.values())


def generate(key):
    rows = sources(key)
    model = MODELS[key]
    m = Joiner(model)
    directory = RISK / (key + "-" + digest(m.base)[:12] + "-" + str(NBEST))
    directory.mkdir(exist_ok=True, parents=True)
    stats = collections.Counter()
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        for i in range(0, len(rows), 20):
            group = rows[i : i + 20]
            jobs = []
            for r in group:
                name = r["sha256"] + ".bin"
                if not (directory / name).exists():
                    if digest(Path(r["pcm"]).read_bytes()) != r["sha256"]:
                        raise ValueError("Training audio hash mismatch")
                    jobs.append(("nbest-" + r["lang"], r["pcm"], Path(tmp) / name))
            if jobs:
                replies = run(model, jobs, beam=NBEST)
                for job, answer in zip(jobs, replies, strict=True):
                    if answer != "ok":
                        raise ValueError(answer)
                    unpack(job[-1].read_bytes())
                    job[-1].replace(directory / job[-1].name)
            for r in group:
                r["beam"] = str(directory / (r["sha256"] + ".bin"))
                _, _, paths = unpack(Path(r["beam"]).read_bytes())
                hypotheses = candidates(r, paths, m.pieces)
                if hypotheses:
                    errors = [h[0] for h in hypotheses]
                    stats.update(
                        counted=1,
                        words=len(normalize(r["ref"]).split()),
                        first=errors[0],
                        best=min(errors),
                        differing=int(min(errors) != max(errors)),
                        distinct=len(errors),
                    )
            print(key, i + len(group), dict(stats), round(time.monotonic() - start, 1), flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=MODELS)
    generate(p.parse_args().key)
