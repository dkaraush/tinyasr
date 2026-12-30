"""Run macOS launchers with the native chooser and text viewer stubbed."""

import os
import subprocess
import tempfile
from pathlib import Path

from corpus import load

folder = Path("release/TinyASR-FA-EN")
with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    desk = root / "Desktop"
    desk.mkdir()
    audio = root / "Test recording.wav"
    sample = load("dev")[0]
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
            audio,
        ],
        check=True,
    )
    for name, body in (
        ("osascript", 'printf "%s\\n" "$CLIP"'),
        ("open", 'test "$1" = -t && test -s "$2"'),
    ):
        stub = root / name
        stub.write_text("#!/bin/bash\n" + body + "\n")
        stub.chmod(0o700)
    env = dict(os.environ, HOME=d, PATH=d + ":" + os.environ["PATH"], CLIP=str(audio))
    for launcher, mode in [
        ("Transcribe", "--conversation"),
        ("Conversation", "--conversation"),
        ("Persian", "--fa"),
    ]:
        before = set(desk.iterdir())
        expected = subprocess.check_output([folder / "transcribe", mode, audio], text=True).strip()
        subprocess.run(
            [folder / (launcher + ".command")], env=env, stdout=subprocess.PIPE, check=True
        )
        outputs = set(desk.iterdir()) - before
        if len(outputs) != 1:
            raise ValueError(f"{launcher}: expected one new file")
        path = outputs.pop()
        if path.suffix != ".txt" or path.read_text().strip() != expected or not expected:
            raise ValueError(f"{launcher}: output differed from CLI")
        print(launcher, mode, "ok")
