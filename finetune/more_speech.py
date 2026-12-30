"""Extend training from pinned FLEURS prefixes without touching existing partitions."""

import concurrent.futures
import json
import subprocess

from corpus import WORK, fleurs, load, normalize
from download import DATA, FLEURS

SIZE = 256 << 20


def extend(locale):
    prefix = DATA / f"{locale}-train.tar.gz"
    dest = DATA / f"{locale}-extra.tar.gz"
    if not dest.exists():
        tmp = dest.with_suffix(".partial")
        begin = prefix.stat().st_size
        tail = dest.with_suffix(".tail")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "--retry-all-errors",
                "--range",
                f"{begin - 4096}-{SIZE - 1}",
                "--max-filesize",
                str(SIZE),
                "--max-time",
                "600",
                "-o",
                str(tail),
                FLEURS + locale + "/audio/train.tar.gz",
            ],
            check=True,
        )
        with prefix.open("rb") as first, tail.open("rb") as last, tmp.open("wb") as out:
            import shutil

            shutil.copyfileobj(first, out)
            first.seek(-4096, 2)
            if first.read() != last.read(4096):
                raise ValueError("Unexpected byte range")
            shutil.copyfileobj(last, out)
        if tmp.stat().st_size != SIZE:
            raise ValueError("Incomplete download")
        tmp.replace(dest)
        tail.unlink()
    print(locale, dest.stat().st_size, flush=True)
    return list(fleurs(locale, "train", archive_path=dest))


def main():
    used = sum(
        [load(s) for s in ("train", "dev", "test", "phone-test", "fresh-fa", "phone", "podcast")],
        [],
    )
    prompts = {normalize(r["ref"]) for r in used}
    hashes = {r["sha256"] for r in used}
    rows = []
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for examples in pool.map(extend, ["fa_ir", "en_us"]):
            batch = []
            for item in examples:
                if item["split"] != "train" or item["seconds"] > 20:
                    continue
                text = normalize(item["ref"])
                if text not in prompts and item["sha256"] not in hashes:
                    prompts.add(text)
                    hashes.add(item["sha256"])
                    batch.append(item)
            rows.extend(batch)
            print(
                examples[0]["lang"], len(batch), round(sum(r["seconds"] for r in batch)), flush=True
            )
    (WORK / "extra.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    )


if __name__ == "__main__":
    main()
