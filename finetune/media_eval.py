"""Fresh Persian-Media evaluation. Do not supply these recordings to training."""

import concurrent.futures
import csv
import json
import re
import sys

from corpus import BASE, WORK, clean, digest, load, normalize, prepare_audio
from download import DATA, ROOT, get
from evaluate import evaluate

URL = ROOT + "areffarhadi/persian-media-eval/resolve/87e6a08541dc854b932297e9ef2b2948b29d109c/test/"
DEST = DATA / "media"


def prepare():
    meta = get(URL + "metadata.csv", DEST / "metadata.csv")
    with meta.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    selected = []
    for r in sorted(rows, key=lambda x: digest(x["file_name"].encode())):
        match = re.fullmatch(r"persian_(\d+)_part\d+\.wav", r["file_name"])
        if not match or match[1] in seen:
            continue
        seen.add(match[1])
        selected.append(r)
        if len(selected) == 120:
            break
    if len(selected) != 120:
        raise ValueError("Unexpected media manifest")

    def get_one(row):
        key = row["file_name"]
        path = get(URL + key, DEST / key)
        item = prepare_audio(path, "media-" + path.stem)
        return dict(**item, lang="fa", group="media", ref=clean(row["text"]), split="test")

    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        items = []
        for n, x in enumerate(pool.map(get_one, selected), 1):
            items.append(x)
            if n % 20 == 0:
                print(n, "media clips", flush=True)
    (WORK / "media-test.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items)
    )


def check():
    rows = load("media-test")
    training = sum([load(s) for s in ("train", "phone", "podcast")], [])
    for key in (lambda r: r["sha256"], lambda r: normalize(r["ref"])):
        if {key(r) for r in training} & {key(r) for r in rows}:
            raise ValueError("Overlap with training")
    return rows


if __name__ == "__main__":
    if "prepare" in sys.argv:
        prepare()
    else:
        samples = check()
        evaluate(BASE, samples, "media-base", mode="auto")
        evaluate(WORK / "cross-8.tzf", samples, "media-quality", mode="turns", specialists=True)
        evaluate(WORK / "speech-6.tzf", samples, "media-podcast")
        evaluate(WORK / "fa.tzf", samples, "media-fa")
