"""Hold out additional dev recordings before specialist training."""

import json

from corpus import WORK, digest, load, normalize


def main():
    clean = load("extra")
    media = load("media-test")
    for key in (lambda r: r["sha256"], lambda r: normalize(r["ref"])):
        if {key(r) for r in clean} & {key(r) for r in media}:
            raise ValueError("Media evaluation overlap")
    training, dev = [], []
    for lang in ("fa", "en"):
        rows = sorted(
            [x for x in clean if x["group"] == lang], key=lambda x: digest(x["id"].encode())
        )
        if len(rows) < 80:
            raise ValueError("Insufficient additional data")
        dev += [dict(x, split="dev") for x in rows[:48]]
        training += rows[48:]
        print(lang, "train", len(rows) - 48, "extra dev", 48, flush=True)
    for name, rows in (("extra-train", training), ("extra-dev", dev)):
        (WORK / (name + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )


if __name__ == "__main__":
    main()
