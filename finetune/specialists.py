"""Align and adapt TinyASR's native token-duration specialists."""

import argparse

from corpus import WORK, features, load

MODELS = {"en": WORK / "en-ru-uk.tzf", "fa": WORK / "fa.tzf"}


def prepare(lang, extra=False):
    items = load("train") + load("phone") + load("podcast")
    if extra:
        items = load("extra-train")
    rows = [r for r in items if r["group"] == lang]
    name = "tdt-" + lang + ("-extra" if extra else "")
    features(rows, name, MODELS[lang], "features-tdt")


def train(lang, extra, device, args):
    from evaluate import evaluate
    from tdt import align_all
    from train import fit

    name = "tdt-" + lang
    parts = [name] + ([name + "-extra"] if extra else [])
    args.name = name + ("-large" if extra else "-initial")
    align_all(lang, MODELS[lang], device, parts)
    fit(args, MODELS[lang], parts)
    dev = [r for r in (load("extra-dev") if extra else load("dev")) if r["group"] == lang]
    evaluate(MODELS[lang], dev, name + ("-large" if extra else "") + "-base-dev")
    for epoch in sorted(set(args.save + [args.epochs])):
        if epoch <= args.epochs:
            key = args.name + "-" + str(epoch)
            evaluate(WORK / (key + ".tzf"), dev, key + "-dev")


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "extra", "initial", "large"])
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--save", nargs="+", type=int, default=[2, 4])
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--keep", type=float, default=1.5)
    p.set_defaults(mixed_weight=1.0)
    args = p.parse_args()
    torch.set_num_threads(4)
    for lang in MODELS:
        if args.action in ("prepare", "extra"):
            prepare(lang, args.action == "extra")
        else:
            train(lang, args.action == "large", args.device, args)
