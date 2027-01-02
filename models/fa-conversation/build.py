"""Build the optional conversational Persian TZF from the bundled Persian model."""

import argparse
import gzip
import hashlib
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "a80a02ad9ebf8d07b44ab748f7117a76406dab060b4db24d919095e4aab18d8e"
RESULT = "ef98a313352938e3f9749e5491718070f5cd734d6f5b9bba57aa641789df4d63"


def build():
    with gzip.open(HERE.parent / "fa.tzf.gz", "rb") as src:
        model = bytearray(src.read(40_114_515 + 1))
    if hashlib.sha256(model).hexdigest() != BASE:
        raise ValueError("This projection needs the fa.tzf.gz from tinyasr c2e03f2")

    # Offsets are specific to BASE. Keep the tensor headers between the two payloads.
    weight = 38_953_500
    bias = 39_223_868
    matrix = 512 * 512
    packed = matrix + 2 * (matrix // 64)  # INT8 weights followed by FP16 scales
    with (HERE / "encoder_proj.bin").open("rb") as src:
        projection = src.read(packed + 512 * 4 + 1)
    if len(projection) != packed + 512 * 4:
        raise ValueError("Unexpected projection size")
    model[weight : weight + packed] = projection[:packed]
    model[bias : bias + 512 * 4] = projection[packed:]
    if hashlib.sha256(model).hexdigest() != RESULT:
        raise ValueError("Conversational Persian model failed verification")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new, uncompressed .tzf file")
    args = parser.parse_args()
    try:
        data = build()
        with args.output.open("xb") as dest:
            dest.write(data)
    except (OSError, EOFError, ValueError, zlib.error) as error:
        parser.error(str(error))
