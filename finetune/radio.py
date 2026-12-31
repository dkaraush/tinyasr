"""Radio training and adaptation with disjoint original Hamtech episode IDs."""

import argparse
import collections
import json
from pathlib import Path

from corpus import BASE, WORK, clean, digest, features, load, normalize, prepare_audio
from evaluate import evaluate
from radio_source import RADIO, download, manifests
from report import compare
from specialists import MODELS

RELEASE = Path("release/TinyASR-FA-EN")
FA = MODELS["fa"]


def episode(r):
    return r["original_file"].rsplit("_", 1)[0]


def partition():
    pool, human = manifests()
    result = {"test": human, "train": [], "dev": []}
    for r in pool:
        result["dev" if int(digest(episode(r).encode()), 16) % 5 == 0 else "train"].append(r)
    record = {}
    for part, rows in result.items():
        for r in rows:
            if record.setdefault(episode(r), part) != part:
                raise ValueError("Overlapping Hamtech episode")
    return result


def build():
    download()
    partitions = partition()
    # Reserve existing references, including earlier training prompts, before
    # looking for new training examples. Keep all human transcripts for scoring.
    old = [
        r
        for s in (
            "train",
            "dev",
            "test",
            "extra-dev",
            "extra-train",
            "phone-test",
            "phone",
            "podcast",
            "fresh-fa",
            "media-test",
        )
        for r in load(s)
    ]
    hashes = {x["sha256"] for x in old}
    refs = {normalize(x["ref"]) for x in old}
    for part in ("test", "dev", "train"):
        rows = []
        removed = collections.Counter()
        for row in partitions[part]:
            name = row["original_file"]
            ref = clean(row["gold" if part == "test" else "orig_transcript"])
            key = normalize(ref)
            audio = prepare_audio(RADIO / "audio" / name, "radio-" + Path(name).stem)
            if abs(audio["seconds"] - float(row["duration"])) > 0.015 or not key:
                raise ValueError("Mismatched radio metadata for " + name)
            if part != "test" and (audio["sha256"] in hashes or key in refs):
                removed["duplicate"] += 1
                continue
            if part == "test" and audio["sha256"] in hashes:
                raise ValueError("Repeated radio test audio")
            rows.append(
                dict(
                    **audio,
                    lang="fa",
                    group="fa",
                    split=part,
                    episode=episode(row),
                    program=row["program"],
                    ref=ref,
                )
            )
            hashes.add(audio["sha256"])
            refs.add(key)
        if part == "test" and len(rows) != 300:
            raise ValueError("Incomplete human reference set")
        print(
            part,
            len(rows),
            len({r["episode"] for r in rows}),
            round(sum(r["seconds"] for r in rows)),
            removed,
            flush=True,
        )
        (WORK / f"radio-{part}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    audit()


def audit():
    rows = {s: load("radio-" + s) for s in ("train", "dev", "test")}
    for key in ("episode", "sha256", "ref"):
        seen = {}
        for part, samples in rows.items():
            for sample in samples:
                value = normalize(sample[key]) if key == "ref" else sample[key]
                if sample["split"] != part or seen.setdefault(value, part) != part:
                    raise ValueError("Overlapping radio " + key)
    return {
        s: dict(
            files=len(rs),
            seconds=sum(r["seconds"] for r in rs),
            episodes=len({r["episode"] for r in rs}),
            programs=len({r["program"] for r in rs}),
        )
        for s, rs in rows.items()
    }


def fit_radio():
    import torch
    from tdt import align_all
    from train import fit

    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    audit()
    features(load("radio-train"), "radio-tdt", FA, "features-tdt")
    parts = ["tdt-fa", "tdt-fa-extra", "radio-tdt"]
    align_all("fa", FA, device, parts)
    args = argparse.Namespace(
        device=device, lr=0.0006, epochs=4, save=[2], name="radio", keep=2.0, mixed_weight=1.0
    )
    fit(args, FA, parts)
    tests = load("radio-dev")
    for tag in ("base", "2", "4"):
        path = FA if tag == "base" else WORK / f"radio-{tag}.tzf"
        evaluate(path, tests, f"radio-{tag}-dev")


def report():
    from candidate_eval import development
    from risk_eval import audit_rows

    scores = {name: development(f"radio-{name}-dev")["all"] for name in ("base", "2", "4")}
    winner = min(scores, key=lambda k: scores[k]["wer"])
    results = dict(
        partitions=audit(),
        training_count=len(load("radio-tdt")),
        rehearsal_count=len(load("tdt-fa")) + len(load("tdt-fa-extra")),
        selected=winner,
        development=scores,
        checkpoints={k: audit_rows(FA, WORK / f"radio-{k}.tzf", 1056) for k in ("2", "4")},
    )
    held = load("radio-test")
    evaluate(BASE, held, "radio-original-test")
    evaluate(FA, held, "radio-base-test")
    results["specialist"] = compare("radio-original-test", "radio-base-test")
    if winner != "base":
        model = WORK / f"radio-{winner}.tzf"
        evaluate(model, held, "radio-adapted-test")
        results["test"] = compare("radio-base-test", "radio-adapted-test")
        results["baseline"] = compare("radio-original-test", "radio-adapted-test")
        evaluate(model, load("media-test"), "radio-media")
        results["media"] = compare("media-fa", "radio-media")
        items = [r for r in load("test") if r["group"] == "fa"]
        evaluate(FA, items, "radio-fa-baseline")
        evaluate(model, items, "radio-fa-adapted")
        results["fa"] = compare("radio-fa-baseline", "radio-fa-adapted")
    (RELEASE / "radio-metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["prepare", "train", "report"])
    step = p.parse_args().step
    {"prepare": build, "train": fit_radio, "report": report}[step]()
