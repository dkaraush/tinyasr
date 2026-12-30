"""Decode alternatives from audio only. Keep the unmodified public runner as anchor."""

import argparse
import json
import subprocess
import time

from beam_runtime import parse as parse


def decode(cli, model, va, lid, en, fa, rules, pcm):
    # The subprocess does not receive any reference, split name or language hint.
    cmd = [cli, model, va, "4", lid, en, fa, "--paths", rules]
    data = "".join("turns\t" + str(name) + "\n" for name in pcm)
    text = subprocess.check_output(cmd, input=data, text=True)
    lines = text.removesuffix("\n").split("\n")
    if len(lines) != len(pcm):
        raise ValueError("Missing or extra response lines")
    return [parse(line) for line in lines]


def collect(part):
    from corpus import CLI, LID, VAD, WORK, digest, load

    directory = WORK / "rank"
    directory.mkdir(exist_ok=True)
    ids = load("dev") + load("extra-dev") if part == "dev" else load(part)
    expected = {}
    if part in ("dev", "test", "media-test", "fresh-fa", "phone-test"):
        prior = {"media-test": "media", "phone-test": "phone"}.get(part, part)
        expected = {r["id"]: r["hyp"] for r in load("balanced-" + prior + ".predictions")}
    models = [
        WORK / "refine-2.tzf",
        VAD,
        LID,
        WORK / "en-ru-uk.tzf",
        WORK / "fa.tzf",
        WORK / "spacing.tsv",
    ]
    meta = [digest(f.read_bytes()) for f in [CLI, *models]]
    dest = directory / (part + ".beam.jsonl")
    start = time.monotonic()
    with dest.with_suffix(".partial").open("w") as out:
        for i in range(0, len(ids), 15):
            rows = ids[i : i + 15]
            values = decode(CLI, *models, [r["pcm"] for r in rows])
            for row, spans in zip(rows, values, strict=True):
                hyp = " ".join(p["anchor"] for p in spans if p["anchor"])
                if expected and hyp != expected[row["id"]]:
                    raise ValueError("Anchor is different from the shipped model " + row["id"])
                record = dict(id=row["id"], sha256=row["sha256"], spans=spans)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(part, i + len(rows), round(time.monotonic() - start, 1), flush=True)
    dest.with_suffix(".partial").replace(dest)
    dest.with_suffix(".meta").write_text(json.dumps(meta) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "part",
        choices=[
            "dev",
            "test",
            "fresh-fa",
            "media-test",
            "radio-test",
            "train",
            "extra-train",
            "phone-test",
        ],
    )
    collect(p.parse_args().part)
