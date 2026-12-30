"""Align competing paths once, preserving native beam scores as the anchor."""

import argparse
import time
from pathlib import Path

import align
import numpy as np
import tdt
import torch
from competition import MODELS, candidates, generate, unpack
from corpus import digest
from tzf import Joiner

LIMIT = 4


def subset(hyps):
    # Bound memory per example while preserving a better candidate when possible.
    if len(set(h[0] for h in hyps)) < 2:
        return []
    chosen = hyps[:LIMIT]
    best = min(hyps, key=lambda x: x[0])
    if chosen[0][0] != best[0] and min(h[0] for h in chosen) != best[0]:
        chosen[-1] = best
    elif len(set(h[0] for h in chosen)) == 1:
        chosen[-1] = next(h for h in hyps if h[0] != chosen[0][0])
    return chosen


def prepare(key, device):
    start = time.monotonic()
    torch.set_num_threads(4)
    model = Joiner(MODELS[key])
    params = model.parameters()
    routine = align.align_states
    if key != "mixed":
        routine = tdt.align_states
        params += model.parameters("joiner.duration_linear")
    params = [torch.from_numpy(a).to(device) for a in params]
    rows = generate(key)
    output = Path(rows[0]["beam"]).parent / "posteriors"
    output.mkdir(exist_ok=True)
    total = 0
    for i, row in enumerate(rows, 1):
        path = Path(row["beam"])
        cache = output / (path.stem + "-" + digest(row["ref"].encode())[:12] + ".npz")
        if cache.exists():
            continue
        enc, size, paths = unpack(path.read_bytes())
        options = subset(candidates(row, paths, model.pieces))
        if not options:
            np.savez(cache, errors=np.array([]))
            continue
        if size != (2080 if key == "mixed" else 1056):
            raise ValueError("Wrong language branch")
        aligned = [
            routine(row, *params, enc.copy(), dec.copy(), labels, size)
            for _, _, labels, dec in options
        ]
        data = {k: np.concatenate([a[k] for a in aligned]) for k in ("h", "label", "blank", "emit")}
        total += len(data["h"])
        np.savez(
            cache,
            **data,
            path_id=np.repeat(np.arange(len(options)), [len(a["h"]) for a in aligned]),
            scores=np.array([h[1] for h in options], dtype="f"),
            errors=np.array([h[0] for h in options], dtype="f"),
        )
        if i % 20 == 0 or i in (1, len(rows)):
            print(key, "aligned", i, total, round(time.monotonic() - start, 1), flush=True)
    return rows, output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=MODELS)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    prepare(args.key, args.device)
