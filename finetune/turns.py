"""Secondary stress test: two distinct FLEURS utterances with a change of language."""

import argparse
from pathlib import Path

from corpus import BASE, PCM, load
from evaluate import evaluate


def turns(split):
    if split not in ("dev", "test"):
        raise ValueError("Use held-out recordings only")
    examples = load(split)
    pairs = zip(
        [r for r in examples if r["group"] == "en"],
        [r for r in examples if r["group"] == "fa"],
        strict=False,
    )
    result = []
    for i, pair in enumerate(pairs):
        left, right = pair if i % 2 else pair[::-1]
        key = f"turns-{split}-{i}"
        path = PCM / (key + ".f32")
        dur = 0.8
        path.write_bytes(
            Path(left["pcm"]).read_bytes()
            + bytes(int(dur * 64000))
            + Path(right["pcm"]).read_bytes()
        )
        result.append(
            dict(
                group="turns",
                split=split,
                id=key,
                pcm=str(path),
                ref=left["ref"] + " " + right["ref"],
                seconds=left["seconds"] + right["seconds"] + dur,
                sources=[left["id"], right["id"]],
            )
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--name", default="routed")
    args = p.parse_args()
    pairs = turns(args.split)
    evaluate(BASE, pairs, f"base-turns-{args.split}", mode="auto")
    evaluate(args.model, pairs, f"{args.name}-turns-{args.split}", mode="turns", specialists=True)
    evaluate(BASE, pairs, f"stock-merged-{args.split}", mode="turns")
