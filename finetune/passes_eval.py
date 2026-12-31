"""Measure multi-pass decoders with the same dev and test IDs as balanced."""

import argparse
import json
from pathlib import Path

from candidate_eval import development
from competition import MODELS, RISK
from corpus import WORK, load
from evaluate import evaluate, score
from report import compare
from risk_eval import audit_rows

RELEASE = Path("release/TinyASR-FA-EN")


def candidate(mode, replay=False):
    items = load("dev") + load("extra-dev")
    combined = []
    for key in ("mixed", "en", "fa"):
        rows = [x for x in items if x["group"] == key]
        name = f"risk/{mode}-{key}-dev"
        if not replay or not (WORK / (name + ".predictions.jsonl")).exists():
            evaluate(MODELS["mixed"], rows, name, mode="turns", specialists=mode)
        preds = load(name + ".predictions")
        if any(
            (r["id"], r["ref"], r["pcm"], "dev") != (y["id"], y["ref"], y["pcm"], y["split"])
            for r, y in zip(rows, preds, strict=True)
        ):
            raise ValueError("Invalid development split")
        combined += preds
    old = development("balanced-dev")
    new = score(combined)
    print(mode, "validation", old["all"]["wer_errors"], new["all"]["wer_errors"], flush=True)
    stats = dict(previous=old, candidate=new)
    if mode == "review":
        stats["reviewer"] = audit_rows(MODELS["mixed"], RISK / "mixed-2.tzf", 2080)
    if (
        new["all"]["wer_errors"] < old["all"]["wer_errors"]
        and new["mixed"]["wer_errors"] <= old["mixed"]["wer_errors"]
    ):
        name = f"risk/{mode}-test"
        evaluate(MODELS["mixed"], load("test"), name, mode="turns", specialists=mode)
        stats["baseline"] = compare("base-auto-test", name)
        stats["paired"] = compare("balanced-test", name)
    (RELEASE / (mode + "-experiments.json")).write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("review", "consensus"))
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    candidate(args.mode, args.replay)
