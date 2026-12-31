"""Public Hamtech radio archive and pinned Shenasa verification metadata."""

import hashlib
import re
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile

from download import DATA, ROOT, get

RADIO = DATA / "radio"
LABELS = (
    ROOT + "shenasa/persian-radio-verified-asr/resolve/54796a19ac2f01467a76045b6295da0d2de59a0a/"
)
AUDIO = "https://drive.usercontent.google.com/download?id=1jyvhdZHn0s5Owkr21k5Ff-c96sIQLtEu&export=download&confirm=t"
TOTAL = 2484411335
TABLES = {
    "kept.csv": (
        "labels/kept_clips.csv",
        "458545f94c9ef78995595177305f3210f5997d61bf8260b2a6b55d6a4d5c0ceb",
    ),
    "test.csv": (
        "test300/metadata.csv",
        "d654d5fb31c0c92e685bc2aadc6667b1dff95b55eab8e57aad57032177470108",
    ),
}


def checksum(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(begin, end):
    return subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "--retry-all-errors",
            "--max-time",
            "75",
            "--range",
            f"{begin}-{end - 1}",
            "--max-filesize",
            str(end - begin),
            AUDIO,
        ]
    )


def manifests():
    import csv

    RADIO.mkdir(exist_ok=True, parents=True)
    data = {}
    for name, (path, expected) in TABLES.items():
        dest = get(LABELS + path, RADIO / name)
        if checksum(dest) != expected:
            raise ValueError(f"{name} checksum mismatch")
        with dest.open() as f:
            data[name] = list(csv.DictReader(f))

    def episode(row):
        return row["original_file"].rsplit("_", 1)[0]

    test = data["test.csv"]
    excluded = set(map(episode, test))
    eligible = [
        r
        for r in data["kept.csv"]
        if r["label_source"] == "original_confirmed"
        and r["in_test300"] == "False"
        and r["sibling_only"] == "False"
        and r["label"] == r["orig_transcript"]
        and float(r["orig_confidence"]) >= 0.9
        and len(r["orig_transcript"].split()) >= 4
        and episode(r) not in excluded
    ]
    if len(eligible) != 615 or len(test) != 300:
        raise ValueError("Unexpected Hamtech split")
    return eligible, test


def download():
    import concurrent.futures
    import os
    from zlib import crc32

    training, test = manifests()
    start = time.monotonic()
    size = 5 << 20
    directory = RADIO / "directory"
    if not directory.exists():
        directory.write_bytes(fetch(TOTAL - size, TOTAL))
    if checksum(directory) != "0861ef536fa35c0e58df15fc670155fca12d90a9451a2d182271efa857ee9ff2":
        raise ValueError("Unexpected remote ZIP index")
    # Keep only the selected ZIP members. An unfilled region is never treated
    # as a valid recording. Every read is checked against the pinned ZIP CRC.
    sparse = RADIO / "partial.zip"
    if not sparse.exists():
        with sparse.open("wb") as target:
            target.seek(TOTAL - size)
            target.write(directory.read_bytes())
    with sparse.open("r+b", buffering=0) as writer, ZipFile(sparse) as z:
        records = sorted(z.infolist(), key=lambda x: x.header_offset)
        ends = {r.filename: nxt.header_offset for r, nxt in zip(records, records[1:], strict=False)}
        ends[records[-1].filename] = z.start_dir
        dest = RADIO / "audio"
        dest.mkdir(exist_ok=True)

        def one(r):
            name = r["original_file"]
            if not re.fullmatch(r"[a-zA-Z0-9_]+\.wav", name):
                raise ValueError(name)
            item = z.getinfo("all_wav/" + name)
            path = dest / name
            if path.exists() and crc32(path.read_bytes()) == item.CRC:
                return
            a, b = item.header_offset, ends[item.filename]
            if not (0 < b - a < 1 << 20):
                raise ValueError("Invalid archive entry")
            data = fetch(a, b)
            if len(data) != b - a or not data.startswith(b"PK\x03\x04"):
                raise ValueError("Unexpected range for " + name)
            if os.pwrite(writer.fileno(), data, a) != len(data):
                raise ValueError("Short write")
            with z.open(item) as f:
                raw = f.read()
            if crc32(raw) != item.CRC or not raw.startswith(b"RIFF"):
                raise ValueError("CRC or WAV mismatch")
            path.write_bytes(raw)

        # Spread the episodes across the download and retain partial progress.
        rows = sorted(
            training + test, key=lambda x: hashlib.sha256(x["original_file"].encode()).hexdigest()
        )
        if len(set(r["original_file"] for r in rows)) != len(rows):
            raise ValueError("Duplicate radio path")
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            for i, _ in enumerate(pool.map(one, rows), 1):
                if i % 25 == 0 or i in (1, len(rows)):
                    print("radio", i, len(rows), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    download()
