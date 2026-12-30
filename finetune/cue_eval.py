"""Measure English specialist decoding with word cues from a separate TinyASR pack."""

import json

from corpus import WORK, load, normalize, run
from evaluate import evaluate, score
from report import compare


def cue_terms(text):
    return " ".join(x for x in normalize(text).split() if len(x) >= 3 and x.isalpha())


def cues(rows, name, strength):
    source = load(name + ".predictions")
    if len(source) != len(rows) or not all(
        a["id"] == b["id"] for a, b in zip(rows, source, strict=True)
    ):
        raise ValueError("Mismatched first pass")
    jobs = [(f"en@{strength}", r["pcm"], cue_terms(r["hyp"])) for r in source]
    resp = run(WORK / "en-ru-uk.tzf", jobs)
    guesses = [
        dict(row, hyp=value.split("\t", 1)[1], detected="en")
        for row, value in zip(rows, resp, strict=True)
    ]
    print(strength, score(guesses)["all"]["wer"], flush=True)
    return guesses


def main():
    directory = WORK / "fusion"
    directory.mkdir(exist_ok=True)
    secondary = directory / "en-es-it-pt.tzf"
    dev = [x for s in ("dev", "extra-dev") for x in load(s) if x["group"] == "en"]
    test = [x for x in load("test") if x["group"] == "en"]
    if not (directory / "en-es-it-pt.predictions.jsonl").exists():
        evaluate(secondary, dev, "fusion/en-es-it-pt")
    attempts = {}
    for strength in (0.55, 0.95):
        trial = directory / f"cross-en-en-es-it-pt-{strength}.predictions.jsonl"
        proposed = (
            load("fusion/" + trial.stem)
            if trial.exists()
            else cues(dev, "fusion/en-es-it-pt", strength)
        )
        if len(proposed) != len(dev) or not all(
            a["id"] == b["id"] and a["split"] == "dev" for a, b in zip(proposed, dev, strict=True)
        ):
            raise ValueError("Only validation recordings may be used for selection")
        attempts[strength] = score(proposed)["en"]["wer"]
    best = min(attempts, key=attempts.get)
    evaluate(secondary, test, "fusion/en-es-it-pt-test")
    candidate = cues(test, "fusion/en-es-it-pt-test", best)
    (WORK / "cued-test.predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in candidate)
    )
    if not (WORK / "tdt-en-base-test.predictions.jsonl").exists():
        evaluate(WORK / "en-ru-uk.tzf", test, "tdt-en-base-test")
    result = dict(
        additional_model=secondary.name,
        development=attempts,
        selected=best,
        test=compare("tdt-en-base-test", "cued-test")["en"],
    )
    (WORK / "cued-test.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
