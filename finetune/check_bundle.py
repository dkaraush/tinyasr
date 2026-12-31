"""Offline smoke tests for the shipped macOS runner."""

import json
import subprocess
import tempfile
from pathlib import Path

from corpus import digest, load

folder = Path("release/TinyASR-FA-EN")
experiments = json.loads((folder / "refinement-experiments.json").read_text())
direct = experiments["selected"]["direct"]
modes = [
    ("--assisted", "assist-test"),
    ("--quality", "routed-test"),
    ("--mixed", "tuned-test"),
    ("--podcast", "speech-test"),
    ("--fa", "media-fa"),
    ("--en", "tdt-en-base-dev"),
]
if direct != "cross-8":
    modes.append(("--refined", direct + "-direct-test"))
    if (
        digest((folder / "en-fa-refined.tzf").read_bytes())
        != experiments["direct"]["model"]["tuned_sha256"]
    ):
        raise ValueError("Wrong refined model in bundle")
if (folder / "risk-experiments.json").exists():
    risk = json.loads((folder / "risk-experiments.json").read_text())["mixed"]
    expected = risk["training"]["epochs"][3]["export_sha256"]
    if digest((folder / "en-fa-mwer.tzf").read_bytes()) != expected:
        raise ValueError("Wrong word error checkpoint")
    modes.append(("--mwer", "risk/mixed-4-direct-dev"))
assisted = experiments["selected"]["assisted"]
if assisted != "cross-8":
    modes.append(("--conversation", "balanced-test"))
    if (
        digest((folder / "en-fa-conversation.tzf").read_bytes())
        != experiments["assisted"]["model"]["tuned_sha256"]
    ):
        raise ValueError("Wrong conversation model in bundle")
if (folder / "lexical.json").exists():
    modes.append(("--lexical", "rank/lex-test"))
for mode, tag in modes:
    samples = load(tag + ".predictions")
    sample = samples[0]
    if mode == "--lexical":
        sample = next(
            x
            for x, y in zip(samples, load("balanced-test.predictions"), strict=True)
            if x["hyp"] != y["hyp"]
        )
    if mode == "--mwer":
        sample = next(r for r in samples if r["group"] == "mixed")
    if mode == "--conversation":
        previous = load(assisted + "-assisted-test.predictions")
        # Prefer a sample which distinguishes the prior and the current decoder.
        sample = next(
            (x for x, y in zip(samples, previous, strict=True) if x["hyp"] != y["hyp"]), sample
        )
    with tempfile.TemporaryDirectory() as temp:
        sound = Path(temp) / "two languages.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-i",
                sample["pcm"],
                "-c:a",
                "pcm_f32le",
                sound,
            ],
            check=True,
        )
        text = subprocess.check_output([folder / "transcribe", mode, sound], text=True).strip()
        if text != sample["hyp"].strip():
            raise ValueError(f"{mode} differed from batch decoding")
        if mode == "--conversation":
            default = subprocess.check_output([folder / "transcribe", sound], text=True).strip()
            if default != text:
                raise ValueError("Unexpected default")
        print(mode, "replays saved prediction")
for name, metric in [("en-fa-tuned", "metrics"), ("en-fa-podcast", "podcast-metrics")]:
    info = json.loads((folder / (metric + ".json")).read_text())
    if digest((folder / (name + ".tzf")).read_bytes()) != info["model"]["tuned_sha256"]:
        raise ValueError("Wrong model in bundle")
if (folder / "balanced-metrics.json").exists():
    report = json.loads((folder / "balanced-metrics.json").read_text())
    if digest((folder / "spacing.tsv").read_bytes()) != report["rules_sha256"]:
        raise ValueError("Wrong boundary rules")
print("Checkpoint hashes OK")
