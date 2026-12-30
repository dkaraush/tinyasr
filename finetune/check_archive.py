"""Verify extracted release artifacts against cached predictions, offline."""

import json
import subprocess
import tempfile
from pathlib import Path

from corpus import LID, VAD, load


def check():
    release = Path("release")
    subprocess.run(["shasum", "-c", "SHA256SUMS"], cwd=release, check=True)
    with tempfile.TemporaryDirectory(prefix="TinyASR extracted ") as root:
        subprocess.run(
            ["unzip", "-qq", release / "TinyASR-FA-EN-mac-arm64.zip", "-d", root], check=True
        )
        bundle = Path(root) / "TinyASR-FA-EN"
        subprocess.run(
            ["shasum", "-c", "SHA256SUMS"], cwd=bundle, stdout=subprocess.DEVNULL, check=True
        )
        selected = json.loads((bundle / "refinement-experiments.json").read_text())["selected"]
        data = load("balanced-test.predictions")
        old = load(selected["assisted"] + "-assisted-test.predictions")
        examples = []
        for new, previous in zip(data, old, strict=True):
            if new["id"] != previous["id"]:
                raise ValueError("Mismatched predictions")
            if new["hyp"] != previous["hyp"]:
                examples.append(new)
        examples.extend(next(r for r in data if r["group"] == g) for g in ("mixed", "en", "fa"))
        output = subprocess.check_output(
            [
                bundle / "bilingual",
                bundle / "en-fa-conversation.tzf",
                bundle / VAD.name,
                "4",
                bundle / LID.name,
                bundle / "en-ru-uk.tzf",
                bundle / "fa.tzf",
                "--balanced",
                bundle / "spacing.tsv",
            ],
            input="".join("turns\t" + r["pcm"] + "\n" for r in examples),
            text=True,
        )
        if [s.split("\t", 1)[1] for s in output.splitlines()] != [r["hyp"] for r in examples]:
            raise ValueError("Extracted recognizer did not replay the recorded outputs")
        print(len(examples), "predictions matched after extraction")
        lexical = load("rank/lex-test.predictions")
        changed = {}
        for orig, new in zip(data, lexical, strict=True):
            if orig["id"] != new["id"]:
                raise ValueError("Lexical test mismatch")
            if orig["hyp"] != new["hyp"]:
                changed.setdefault(new["group"], new)
        if not changed:
            raise ValueError("No transcript distinguishes the two modes")
        for example in changed.values():
            wav = Path(root) / "lexical test.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-y",
                    "-f",
                    "f32le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-i",
                    example["pcm"],
                    "-c:a",
                    "pcm_f32le",
                    wav,
                ],
                check=True,
            )
            result = subprocess.check_output(
                [bundle / "transcribe", "--lexical", wav], text=True
            ).strip()
            if result != example["hyp"].strip():
                raise ValueError("Unexpected extracted lexical output")
        print(len(changed), "lexical predictions matched after extraction")


if __name__ == "__main__":
    check()
