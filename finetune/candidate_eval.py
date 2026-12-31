"""Audit experimental specialists. Select on extra validation only."""

import json
from pathlib import Path

from corpus import WORK, load
from evaluate import evaluate, score
from report import compare
from specialists import MODELS

RELEASE = Path("release/TinyASR-FA-EN")


def development(name):
    rows = load(name + ".predictions")
    if not all(x["split"] == "dev" for x in rows):
        raise ValueError("Selection requires development data only")
    return score(rows)


def audit(lang):
    prefix = "tdt-" + lang
    rows = load(prefix) + load(prefix + "-extra")
    if not all(r["split"] == "train" and r["group"] == lang for r in rows):
        raise ValueError("Wrong language or training split")
    initial = {
        k: development(prefix + "-" + k + "-dev")["all"]["wer"]
        for k in ("base", "initial-2", "initial-4", "initial-6")
    }
    scores = {
        k: development(prefix + "-large-" + k + "-dev")["all"]["wer"] for k in ("base", "2", "4")
    }
    best = min(scores, key=scores.get)
    result = dict(
        training_files=len(rows),
        seconds=sum(x["seconds"] for x in rows),
        initial_dev_wer=initial,
        extra_dev_wer=scores,
        chosen=best,
    )
    print(lang, scores, flush=True)
    if best != "base":
        test = [r for r in load("test") if r["group"] == lang]
        selected = WORK / (prefix + "-large-" + best + ".tzf")
        evaluate(MODELS[lang], test, prefix + "-base-test")
        evaluate(selected, test, prefix + "-candidate-test")
        result["test"] = compare(prefix + "-base-test", prefix + "-candidate-test")[lang]
    return result


if __name__ == "__main__":
    results = {lang: audit(lang) for lang in MODELS}
    (RELEASE / "specialist-experiments.json").write_text(json.dumps(results, indent=2) + "\n")
