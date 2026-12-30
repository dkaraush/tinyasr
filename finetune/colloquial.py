"""Additional phone recordings. Keep the official unseen-speaker AND unseen-prompt test intact."""

import concurrent.futures
import csv
import json
import re
from pathlib import Path

from corpus import WORK, clean, features, load, normalize, prepare_audio
from download import DATA, ROOT, get

SOURCES = {
    "read": "persian-colloquial-read-speech/resolve/166e1491c49d7703d34e8e6ae6da8646069bee2b/read/",
    "free": "persian-colloquial-spontaneous-test/resolve/434379cbe6c44e5cd5e66bd8a8704b0c580d41ba/spontaneous/",
}


def shenasa(kind):
    url = ROOT + "shenasa/" + SOURCES[kind]
    base = DATA / "shenasa"
    with get(url + "metadata.csv", base / (kind + ".csv")).open(encoding="utf-8-sig") as src:
        items = list(csv.DictReader(src))

    def download(row):
        if kind == "free":
            split, ref = "test", row["text"]
        elif row["unseen_prompt_test"].lower() in ("true", "1"):
            split, ref = "test", row["verified_text"]
        elif (
            row["test_speaker"].lower() in ("false", "0")
            and row["heldout_prompt"].lower() in ("false", "0")
            and float(row["duration_s"]) <= 20
        ):
            split, ref = "train", row["prompt_text"]
        else:
            return None
        name = row["file_name"]
        if not ref.strip() or not re.fullmatch(r"audio/[a-zA-Z0-9_-]+\.ogg", name):
            raise ValueError(f"Unexpected metadata for {name}")
        path = get(url + name, base / Path(name).name)
        sample = prepare_audio(path, "shenasa-" + path.stem)
        return dict(
            **sample,
            group="fa" if split == "train" else kind,
            lang="fa",
            split=split,
            ref=clean(ref),
            speaker=row["speaker_id"],
            prompt=row.get("prompt_id"),
        )

    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        return [r for r in pool.map(download, items) if r]


def save(rows, name):
    (WORK / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(name, len(rows), round(sum(r["seconds"] for r in rows)), flush=True)


if __name__ == "__main__":
    data = shenasa("read")
    train = [r for r in data if r["split"] == "train"]
    unseen = [r for r in data if r["split"] == "test"]
    if len(unseen) != 30 or not train:
        raise ValueError("Check official split flags")
    for key in ["speaker", "prompt"]:
        if {r[key] for r in train} & {r[key] for r in unseen}:
            raise ValueError("Overlap in " + key)
    free = shenasa("free")
    if len(free) != 40:
        raise ValueError("Expected 40 conversations")
    for key in (lambda r: r["sha256"], lambda r: normalize(r["ref"])):
        if {key(r) for r in train + load("train")} & {
            key(r) for r in free + unseen + load("dev") + load("test") + load("fresh-fa")
        }:
            raise ValueError("Train/eval overlap")
    save(unseen + free, "phone-test")
    save(train, "phone-train")
    features(train, "phone")
