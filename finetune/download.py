"""Fetch the pinned public speech collections into the local work directory."""

import concurrent.futures
import json
import re
import subprocess
import sys
from pathlib import Path

DATA = Path("work/data")
ROOT = "https://huggingface.co/datasets/"
PERLE = (
    ROOT
    + "Perle-ai/ASR_Code_Switch/resolve/1cc5950241e02500c43e39e8f37cce93c2dca5fb/data/persian_english/"
)
FLEURS = ROOT + "google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/"


def get(url, dest, length=None):
    if dest.exists() and dest.stat().st_size and (not length or dest.stat().st_size == length):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    args = [
        "curl",
        "-fsSL",
        "--retry",
        "5",
        "--retry-all-errors",
        "--connect-timeout",
        "20",
        "--max-time",
        "600",
    ]
    if length:
        args += ["--range", f"0-{length - 1}", "--max-filesize", str(length)]
    subprocess.run(args + ["-o", str(tmp), url], check=True)
    if not tmp.stat().st_size or (length and tmp.stat().st_size != length):
        raise ValueError(f"Unexpected size of {tmp}")
    tmp.replace(dest)
    return dest


def perle():
    base = DATA / "perle"
    meta = get(PERLE + "metadata.jsonl", base / "metadata.jsonl")
    items = [json.loads(row)["audio_file"] for row in meta.read_text().splitlines()]
    if len(set(items)) != 300 or not all(re.fullmatch(r"[a-z0-9-]+\.mp3", s) for s in items):
        raise ValueError("Unexpected corpus manifest")

    def download(name):
        return get(PERLE + "audio/" + name, base / name)

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(download, sorted(items)), 1):
            if i % 25 == 0:
                print(f"Perle {i}/{len(items)}", flush=True)


def fleurs():
    for locale in ("en_us", "fa_ir"):
        for split in ("train", "test"):
            url = FLEURS + locale + "/"
            get(url + split + ".tsv", DATA / f"{locale}-{split}.tsv")
            # Only a prefix of each large archive is needed. Use complete WAV members.
            get(url + f"audio/{split}.tar.gz", DATA / f"{locale}-{split}.tar.gz", 64 << 20)


if __name__ == "__main__":
    for job in sys.argv[1:] or ["perle", "fleurs"]:
        {"perle": perle, "fleurs": fleurs}[job]()
