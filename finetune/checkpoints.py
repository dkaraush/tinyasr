"""Pack or restore output-layer changes using the standard library only."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from tzf import B, Joiner, W

BASE = Path("work/en-fa.tzf")
STORE = Path("finetune/checkpoints")
NAMES = ("conversation", "mwer", "tuned", "refined", "podcast")
MANIFEST = STORE / "manifest.json"


def sha(content):
    return hashlib.sha256(content).hexdigest()


def spans(model):
    for name in (W, B):
        shape, offset, bits, *_ = model.tensors[name]
        yield slice(offset, offset + math.prod(shape) * bits // 8)


def pack(model, folder):
    STORE.mkdir(exist_ok=True)
    metadata = {"base": sha(model.base), "outputs": {}}
    for name in NAMES:
        filename = "en-fa-" + name + ".tzf"
        data = (folder / filename).read_bytes()
        restored = bytearray(data)
        delta = bytearray()
        for region in spans(model):
            delta.extend(
                (a - b) % 256 for a, b in zip(data[region], model.base[region], strict=True)
            )
            restored[region] = model.base[region]
        if restored != model.base:
            raise ValueError("Unexpected change outside output layer")
        (STORE / (name + ".delta.gz")).write_bytes(gzip.compress(delta, mtime=0))
        metadata["outputs"][filename] = sha(data)
    for name in ("spacing.tsv", "lexical.json"):
        data = (folder / name).read_bytes()
        (STORE / (name + ".gz")).write_bytes(gzip.compress(data, mtime=0))
        metadata["outputs"][name] = sha(data)
    MANIFEST.write_text(json.dumps(metadata, indent=2) + "\n")


def restore(model, folder):
    meta = json.loads(MANIFEST.read_text())
    if sha(model.base) != meta["base"]:
        raise ValueError("Wrong en-fa.tzf revision. See finetune/README.md.")
    folder.mkdir(exist_ok=True, parents=True)

    def write(filename, data):
        if sha(data) != meta["outputs"][filename]:
            raise ValueError("Checksum mismatch for " + filename)
        (folder / filename).write_bytes(data)
        print("Verified", filename)

    for name in NAMES:
        data = bytearray(model.base)
        delta = gzip.decompress((STORE / (name + ".delta.gz")).read_bytes())
        pos = 0
        for region in spans(model):
            size = region.stop - region.start
            data[region] = bytes(
                (a + b) % 256 for a, b in zip(data[region], delta[pos : pos + size], strict=True)
            )
            pos += size
        if pos != len(delta):
            raise ValueError("Wrong delta size")
        write("en-fa-" + name + ".tzf", data)
    for name in ("spacing.tsv", "lexical.json"):
        write(name, gzip.decompress((STORE / (name + ".gz")).read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["restore", "pack"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    (pack if args.step == "pack" else restore)(Joiner(BASE), args.folder)
