"""Corpus-level scores from stock Rust Transcription, with no reference hints."""

import argparse
import collections
import json
import re
from pathlib import Path

from corpus import WORK, load, normalize, run
from rapidfuzz.distance import Levenshtein


def score(rows):
    groups = collections.defaultdict(collections.Counter)
    for r in rows:
        a, b = [normalize(r[k]) for k in ("ref", "hyp")]
        words, guess = a.split(), b.split()
        eng = [x for x in words if re.search("[a-z]", x)]
        pred = [x for x in guess if re.search("[a-z]", x)]
        stats = dict(
            n=1,
            seconds=r["seconds"],
            words=len(words),
            wer_errors=Levenshtein.distance(words, guess),
            chars=len(a.replace(" ", "")),
            cer_errors=Levenshtein.distance(a.replace(" ", ""), b.replace(" ", "")),
            latin_words=len(eng),
            latin_errors=Levenshtein.distance(eng, pred),
        )
        for group in (r["group"], "all"):
            groups[group].update(stats)
    return {
        k: dict(
            v,
            wer=v["wer_errors"] / v["words"],
            cer=v["cer_errors"] / v["chars"],
            latin_wer=v["latin_errors"] / v["latin_words"] if v["latin_words"] else None,
        )
        for k, v in groups.items()
    }


def evaluate(model, items, name, beam=4, mode="given", specialists=False):
    jobs = [(r["lang"] if mode == "given" else mode, r["pcm"]) for r in items]
    responses = run(model, jobs, beam, mode != "given", specialists)
    rows = []
    for r, reply in zip(items, responses, strict=True):
        detected, text = reply.split("\t", 1)
        rows.append(dict(**r, detected=detected, hyp=text))
    (WORK / f"{name}.predictions.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    )
    summary = score(rows)
    (WORK / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(name, " ".join(f"{k}: {v['wer']:.2%} ({v['n']})" for k, v in summary.items()), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("name")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--mode", choices=["given", "auto", "turns"], default="given")
    p.add_argument("--specialists", action="store_true")
    args = p.parse_args()
    evaluate(args.model, load(args.split), args.name, args.beam, args.mode, args.specialists)
