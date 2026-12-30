"""Prepare fixed, transcript-disjoint partitions and cache the native RNN-T inputs."""

import collections
import hashlib
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
from beam_runtime import clean as clean
from beam_runtime import normalize as normalize
from download import DATA

WORK = Path("work")
BASE = WORK / "en-fa.tzf"
CLI = Path("target/release/bilingual")
VAD = WORK / "silero_vad.onnx"
LID = WORK / "tinylid.bin"
PCM = WORK / "pcm"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare_audio(source, key):
    path = PCM / (key + ".f32")
    if not path.exists():
        x, sr = sf.read(source, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if sr != 16000:
            raw = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "f32le",
                    "-ar",
                    str(sr),
                    "-ac",
                    "1",
                    "-i",
                    "-",
                    "-ar",
                    "16000",
                    "-f",
                    "f32le",
                    "-",
                ],
                input=x.astype("<f4").tobytes(),
                stdout=subprocess.PIPE,
                check=True,
            ).stdout
            x = np.frombuffer(raw, "<f4")
        if not (3200 <= len(x) <= 4000000 and np.isfinite(x).all() and np.max(np.abs(x)) > 0.0001):
            raise ValueError(f"Bad audio: {key}")
        x.astype("<f4").tofile(path)
    return dict(
        id=key, pcm=str(path), sha256=digest(path.read_bytes()), seconds=path.stat().st_size / 64000
    )


def mixed():
    base = DATA / "perle"
    meta = [json.loads(row) for row in (base / "metadata.jsonl").read_text().splitlines()]
    # Group duplicate prompts together. No scores, genders or ASR predictions used.
    prompts = {normalize(row["transcript"]) for row in meta}
    rank = {p: i for i, p in enumerate(sorted(prompts, key=lambda p: digest(p.encode())))}
    for row in meta:
        ref = clean(row["transcript"])
        i = rank[normalize(ref)]
        part = "train" if i < len(rank) * 2 // 3 else "dev" if i < len(rank) * 4 // 5 else "test"
        filename = row["audio_file"]
        item = prepare_audio(base / filename, Path(filename).stem)
        yield dict(**item, lang="fa", group="mixed", split=part, ref=ref)


def fleurs(locale, split, archive_path=None):
    prefix = DATA / f"{locale}-{split}"
    rows = [line.split("\t") for line in prefix.with_suffix(".tsv").read_text().splitlines()]
    manifest = {row[1]: row for row in rows}
    seen = set()
    with tarfile.open(archive_path or prefix.with_suffix(".tar.gz"), "r|gz") as archive:
        try:
            for member in archive:
                name = Path(member.name).name
                if not member.isfile() or name not in manifest:
                    continue
                row = manifest[name]
                ref, lang = clean(row[2]), locale[:2]
                if normalize(ref) in seen:
                    continue
                wav = archive.extractfile(member).read()
                item = prepare_audio(io.BytesIO(wav), f"{lang}-{split}-{name[:-4]}")
                seen.add(normalize(ref))
                part = ("dev" if len(seen) <= 18 else "train") if split == "train" else "test"
                yield dict(**item, lang=lang, group=lang, split=part, ref=ref, prompt=row[0])
        except (tarfile.ReadError, EOFError) as err:
            if "unexpected end" not in str(err).lower() and "end-of-stream" not in str(err).lower():
                raise
    if len(seen) < 40:
        raise ValueError(f"Incomplete FLEURS prefix: {prefix} ({len(seen)} prompts)")


def load(part):
    return [json.loads(s) for s in (WORK / f"{part}.jsonl").read_text().splitlines()]


def run(model, requests, beam=4, lid=False, specialists=False):
    cmd = [CLI, model, VAD, str(beam)] + ([LID] if lid or specialists else [])
    if specialists:
        cmd += [WORK / "en-ru-uk.tzf", WORK / "fa.tzf"]
        if specialists == "assist":
            cmd.append("--assist")
        elif specialists in ("balanced", "consensus"):
            cmd.extend(["--" + specialists, WORK / "spacing.tsv"])
        elif specialists == "review":
            cmd.extend(["--review", WORK / "spacing.tsv", WORK / "risk/mixed-2.tzf"])
    data = "".join("\t".join(map(str, row)) + "\n" for row in requests)
    replies = subprocess.run(
        cmd, input=data, capture_output=False, stdout=subprocess.PIPE, check=True, text=True
    ).stdout.splitlines()
    if len(replies) != len(requests):
        raise RuntimeError("Unexpected number of replies")
    return replies


def features(items, output="aligned", model=BASE, directory="features"):
    items = [item for item in items if item["seconds"] <= 20]
    location = WORK / directory
    location.mkdir(exist_ok=True)
    jobs = []
    for item in items:
        if item["split"] != "train":
            raise ValueError("Only training references may be aligned")
        label = re.sub(r"[^\w\s\u200c.,?!،؟'\-]", " ", item["ref"])
        jobs.append((item["lang"], item["pcm"], label, location / (item["id"] + ".bin")))
    results = run(model, jobs)
    accepted = []
    for item, result, job in zip(items, results, jobs, strict=True):
        if result == "ok":
            accepted.append(dict(item, feature=str(job[-1])))
    print("Training features", collections.Counter(results), flush=True)
    (WORK / f"{output}.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in accepted)
    )


def cross_language():
    # The Persian mode permits English tokens. Teach that branch with English speech, too.
    rows = [
        dict(x, id="cross-" + x["id"], lang="fa", group="cross")
        for x in load("train")
        if x["group"] == "en"
    ]
    features(rows, "cross")


def main():
    PCM.mkdir(exist_ok=True)
    rows = list(mixed())
    for locale in ("en_us", "fa_ir"):
        for split in ("train", "test"):
            rows.extend(fleurs(locale, split))
    for key in (lambda x: x["sha256"], lambda x: normalize(x["ref"])):
        seen = {}
        for x in rows:
            if not key(x) or seen.setdefault(key(x), x["split"]) != x["split"]:
                raise ValueError(f"Cross-partition duplicate or empty sample: {x['id']}")
    for part in ("train", "dev", "test"):
        subset = [x for x in rows if x["split"] == part]
        print(
            part,
            collections.Counter(x["group"] for x in subset),
            round(sum(x["seconds"] for x in subset)),
            flush=True,
        )
        (WORK / f"{part}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in subset)
        )
    features(load("train"))
    cross_language()


if __name__ == "__main__":
    main()
