"""Refine alignments with the adapted model and balance English inside Persian."""

import argparse

import numpy as np
import torch
from align import align
from corpus import WORK, features, load
from evaluate import evaluate
from train import fit
from tzf import Joiner

START = WORK / "cross-8.tzf"


def main(args):
    torch.set_num_threads(4)
    if args.prepare:
        features(load("extra-train"), "more-bilingual")
    rows = [r for s in ("aligned", "phone", "podcast", "more-bilingual") for r in load(s)]
    if len({x["sha256"] for x in rows}) != len(rows):
        raise ValueError("Duplicated training audio")
    print("unique", len(rows), "seconds", round(sum(r["seconds"] for r in rows)), flush=True)
    rows += load("cross")
    out = WORK / "realigned"
    out.mkdir(exist_ok=True)
    w, b = [torch.from_numpy(a).to(args.device) for a in Joiner(START).parameters()]
    for i, row in enumerate(rows, 1):
        if row["split"] != "train":
            raise ValueError("Only training audio may be realigned")
        dest = out / (row["id"] + ".npz")
        if not dest.exists():
            np.savez(dest, **align(row, w, b))
        if i % 200 == 0:
            print("realigned", i, flush=True)
    fit(args, base=START, refined=rows)
    for epoch in sorted(set(args.save + [args.epochs])):
        if epoch > args.epochs:
            continue
        key = args.name + "-" + str(epoch)
        path = WORK / (key + ".tzf")
        evaluate(path, load("dev"), key + "-dev")
        evaluate(path, load("dev"), key + "-assisted-dev", mode="turns", specialists="assist")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--save", nargs="+", type=int, default=[2])
    p.add_argument("--name", default="refine")
    p.add_argument("--keep", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=0.0007)
    p.add_argument("--mixed-weight", type=float, default=4.0)
    p.add_argument("--extra-english", type=float, default=1.5)
    main(p.parse_args())
