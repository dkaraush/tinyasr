"""Align public article readings to the supplied article texts, for training only."""

import concurrent.futures
import json
import re

import numpy as np
from corpus import PCM, WORK, clean, digest, features, load, normalize, run
from download import DATA, ROOT, get

PODCAST = ROOT + "PerSets/tarjoman-persian-asr/resolve/66eed4c67f6447b300b6418182ebe61cbec72df5/train/"
EPISODES = ("413833713", "413833714", "413833715", "413833718")
DEST = DATA / "tarjoman"


def fetch(key):
    for suffix in (".json", ".MP3"):
        get(PODCAST + key + suffix, DEST / (key + suffix))


def download():
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, EPISODES))


def segments(key):
    import subprocess

    # Prefer low-energy boundaries over fixed hard cuts. Reject clipped ends below.
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(DEST / (key + ".MP3")),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ]
    )
    x = np.frombuffer(raw, "<f4")
    frames = x[: len(x) // 320 * 320].reshape(-1, 320)
    power = np.square(frames).mean(axis=1)
    smoothed = np.convolve(power, np.ones(8) / 8, mode="same")
    start = 0
    while start + 5 * 50 <= len(power):
        end = len(power)
        if end - start > 17 * 50:
            lo, hi = start + 8 * 50, start + 16 * 50
            end = lo + int(smoothed[lo:hi].argmin())
        audio = frames[start:end].tobytes()
        name = f"tarjoman-{key}-{start}"
        path = PCM / (name + ".f32")
        path.write_bytes(audio)
        yield dict(
            id=name,
            pcm=str(path),
            sha256=digest(audio),
            seconds=len(audio) / 64000,
            start=start / 50,
            episode=key,
            lang="fa",
            group="fa",
            split="train",
        )
        start = end


def align_article(key):
    from difflib import SequenceMatcher

    from rapidfuzz.distance import Levenshtein

    article = json.loads((DEST / (key + ".json")).read_text())["content"]
    tokens = [w for w in clean(re.sub("<[^>]+>", " ", article)).split() if normalize(w)]
    reference = []
    offsets = []
    for index, word in enumerate(tokens):
        pieces = normalize(word).split()
        offsets.extend([index] * len(pieces))
        reference.extend(pieces)
    parts = list(segments(key))
    response = run(WORK / "fa.tzf", [("fa", r["pcm"]) for r in parts])
    transcript = [normalize(line.split("\t", 1)[1]).split() for line in response]
    full = [w for row in transcript for w in row]
    mapping = {}
    for i, j, length in SequenceMatcher(None, full, reference, autojunk=False).get_matching_blocks():
        if length >= 2:
            mapping.update((i + k, j + k) for k in range(length))
    pos = 0
    accepted = []
    for part, hyp in zip(parts, transcript, strict=True):
        left, right = mapping.get(pos), mapping.get(pos + len(hyp) - 1)
        pos += len(hyp)
        if left is None or right is None or right <= left or len(hyp) < 6:
            continue
        target = reference[left : right + 1]
        if Levenshtein.distance(target, hyp) / len(target) > 0.12:
            continue
        if not (1 <= len(target) / part["seconds"] <= 4.5):
            continue
        # The article provides the labels. Never use recognition output as ground truth.
        label = " ".join(tokens[offsets[left] : offsets[right] + 1])
        if normalize(label).split() != target:
            continue
        accepted.append(dict(part, ref=label, article_start=left, article_end=right + 1))
    print(key, "accepted", len(accepted), "of", len(parts), flush=True)
    return accepted


if __name__ == "__main__":
    download()
    used = sum([load(s) for s in ("train", "dev", "test", "phone-test", "fresh-fa")], [])
    prompts = {normalize(r["ref"]) for r in used}
    hashes = {r["sha256"] for r in used}
    rows = []
    for key in EPISODES:
        for item in align_article(key):
            if item["sha256"] not in hashes and normalize(item["ref"]) not in prompts:
                rows.append(item)
                prompts.add(normalize(item["ref"]))
                hashes.add(item["sha256"])
    if not rows:
        raise ValueError("No matching speech segments")
    features(rows, "podcast")
