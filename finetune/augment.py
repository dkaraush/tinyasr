"""Pitch/speed and background variation of training utterances only."""

import numpy as np
from corpus import PCM, digest, features, load


def augment():
    rng = np.random.default_rng(814)
    rows = []
    for row in load("aligned"):
        if row["split"] != "train":
            raise ValueError("Non-training example")
        speed = float(rng.choice([0.91, 0.95, 1.05, 1.09]))
        x = np.fromfile(row["pcm"], "<f4")
        y = np.interp(np.arange(0, len(x) - 1, speed), np.arange(len(x)), x)
        y += rng.normal(0, np.std(y) * 10 ** (-rng.uniform(19, 35) / 20), len(y))
        raw = y.clip(-1, 1).astype("<f4").tobytes()
        key = "aug-" + row["id"]
        target = PCM / (key + ".f32")
        target.write_bytes(raw)
        rows.append(dict(row, id=key, pcm=str(target), sha256=digest(raw), seconds=len(y) / 16000))
    features(rows, "aug")


if __name__ == "__main__":
    augment()
