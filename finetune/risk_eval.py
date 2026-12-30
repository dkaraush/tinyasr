"""Audit N-best training, select on dev, and compare on paired recordings."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from candidate_eval import development
from competition import MODELS, RISK
from corpus import WORK, digest, load
from evaluate import evaluate
from report import compare
from tzf import B, Joiner, W

RELEASE = Path("release/TinyASR-FA-EN")
EPOCHS = (2, 4)


def audit_rows(base, path, rows):
    source, model = Joiner(base), Joiner(path)
    restored = bytearray(model.base)
    count = 0
    for name, old, new in zip((W, B), source.parameters(), model.parameters(), strict=True):
        if model.tensors[name] != source.tensors[name]:
            raise ValueError("Unexpected tensor layout")
        _, pos, bits, *_ = source.tensors[name]
        end = pos + old[:rows].size * bits // 8
        restored[pos:end] = source.base[pos:end]
        if not np.all(np.isfinite(new)):
            raise ValueError("Nonfinite parameters")
        count += int(np.count_nonzero(old != new))
    if bytes(restored) != source.base or count == 0:
        raise ValueError("Expected only the selected rows of the output layer to change")
    return dict(
        base_sha256=digest(source.base),
        tuned_sha256=digest(model.base),
        changed=count,
        bytes=len(model.base),
    )


def check(key):
    source = Joiner(MODELS[key])
    training = json.loads((RISK / (key + "-fit.json")).read_text())
    if training["source"] != digest(source.base):
        raise ValueError("Wrong source checkpoint")
    changes = {}
    for epoch in EPOCHS:
        model = Joiner(RISK / f"{key}-{epoch}.tzf")
        if digest(model.base) != training["epochs"][epoch - 1]["export_sha256"]:
            raise ValueError("Training hash mismatch")
        count = audit_rows(
            MODELS[key], RISK / f"{key}-{epoch}.tzf", 2080 if key == "mixed" else 1056
        )["changed"]
        changes[str(epoch)] = count
    return dict(training=training, changed=changes)


def dev(key, mode, replay=False):
    items = load("dev") + load("extra-dev")
    base = MODELS[key]
    options = {}
    if key != "mixed":
        items = [r for r in items if r["group"] == key]
    elif mode == "balanced":
        options = dict(mode="turns", specialists="balanced")
    else:
        base = WORK / "refine-4.tzf"
    tests = {"previous": base, **{str(i): RISK / f"{key}-{i}.tzf" for i in EPOCHS}}
    result = {}
    for variant, path in tests.items():
        name = f"risk/{key}-{variant}-{mode}-dev"
        if mode == "balanced" and variant == "previous":
            name = "balanced-dev"
        elif not (replay and (WORK / (name + ".predictions.jsonl")).is_file()):
            evaluate(path, items, name, **options)
        preds = load(name + ".predictions")
        if any(
            x["id"] != y["id"] or x["ref"] != y["ref"] or x["pcm"] != y["pcm"]
            for x, y in zip(items, preds, strict=True)
        ):
            raise ValueError("Mismatched development data")
        result[variant] = development(name)
    selected = min(tests, key=lambda x: result[x]["all"]["wer_errors"])
    print(key, mode, {v: s["all"]["wer_errors"] for v, s in result.items()}, selected, flush=True)
    stats = dict(dev=result, selected=selected)
    if selected != "previous":
        held = load("test")
        if key != "mixed":
            held = [x for x in held if x["group"] == key]
        prior = f"risk/{key}-previous-{mode}-test"
        if mode == "balanced":
            prior = "balanced-test"
        elif key == "mixed":
            prior = "refine-4-direct-test"
        else:
            evaluate(base, held, prior, **options)
        tag = f"risk/{key}-{selected}-{mode}-test"
        evaluate(tests[selected], held, tag, **options)
        stats["test"] = compare(prior, tag)
        if key == "mixed":
            stats["baseline"] = compare(
                "base-auto-test" if mode == "balanced" else "base-test", tag
            )
    return stats


def evaluate_key(key, replay):
    stats = check(key)
    for mode in ["balanced", "direct"] if key == "mixed" else ["direct"]:
        stats[mode] = dev(key, mode, replay)
    (RISK / (key + "-audit.json")).write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=list(MODELS) + ["report"])
    p.add_argument("--replay", action="store_true", help="reuse local dev outputs from this run")
    args = p.parse_args()
    if args.key == "report":
        stats = {k: json.loads((RISK / (k + "-audit.json")).read_text()) for k in MODELS}
        # The four-epoch checkpoint remains a separate, reproducible artifact
        # for known-language mixed speech regardless of the automatic winner.
        export = RISK / "mixed-4.tzf"
        if digest(export.read_bytes()) != stats["mixed"]["training"]["epochs"][3]["export_sha256"]:
            raise ValueError("Unexpected four-epoch checkpoint")
        shutil.copyfile(export, RELEASE / "en-fa-mwer.tzf")
        (RELEASE / "risk-experiments.json").write_text(json.dumps(stats, indent=2) + "\n")
    else:
        evaluate_key(args.key, args.replay)
