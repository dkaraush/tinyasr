"""Audit all six trainable tensors and compare with fixed dev incumbents."""

import json
from pathlib import Path

import numpy as np
from candidate_eval import development
from corpus import BASE, WORK, digest, load
from evaluate import evaluate
from joint import LAYERS
from raw import START
from report import compare
from tzf import Joiner

RELEASE = Path("release/TinyASR-FA-EN")


def audit(path):
    source = Joiner(START)
    candidate = Joiner(path)
    restored = bytearray(candidate.base)
    changes = {}
    for layer in LAYERS:
        for tensor in (".weight", ".bias"):
            name = layer + tensor
            if candidate.tensors[name] != source.tensors[name]:
                raise ValueError(f"Different layout for {name}")
            shape, offset, bits, *_ = source.tensors[name]
            end = offset + int(np.prod(shape)) * bits // 8
            restored[offset:end] = source.base[offset:end]
        before = source.parameters(layer)
        after = candidate.parameters(layer)
        if not all(np.isfinite(a).all() for a in after):
            raise ValueError("Non-finite checkpoint")
        changes[layer] = sum(
            int(np.count_nonzero(a != b)) for a, b in zip(before, after, strict=True)
        )
    if bytes(restored) != source.base or min(changes.values()) == 0:
        raise ValueError("Expected changes to all joiner layers only")
    return dict(
        base_sha256=digest(BASE.read_bytes()),
        start_sha256=digest(source.base),
        tuned_sha256=digest(candidate.base),
        bytes=len(candidate.base),
        changed=changes,
    )


def main():
    variants = ("joint-1", "joint-3")
    result = {"models": {tag: audit(WORK / (tag + ".tzf")) for tag in variants}}
    for mode, incumbent in (("direct", "refine-4"), ("assisted", "refine-2")):
        suffix = "-dev" if mode == "direct" else "-assisted-dev"
        scores = {tag: development(tag + suffix) for tag in (incumbent,) + variants}
        winner = min(scores, key=lambda key: scores[key]["all"]["wer"])
        result[mode] = dict(development=scores, selected=winner)
        print(mode, winner, flush=True)
        if winner == incumbent:
            continue
        model = WORK / (winner + ".tzf")
        name = winner + "-" + mode + "-test"
        if mode == "direct":
            evaluate(model, load("test"), name)
            ref = "base-test"
        else:
            evaluate(model, load("test"), name, mode="turns", specialists="assist")
            ref = "base-auto-test"
        result[mode]["test"] = compare(ref, name)
        result[mode]["previous"] = compare(incumbent + "-" + mode + "-test", name)
    (RELEASE / "joint-experiments.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
