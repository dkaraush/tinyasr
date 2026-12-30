"""Measure the same held-out Tarjoman passage with the current runner."""

import json
import re
from pathlib import Path

from beam_rank import ROOT, vocabulary
from beam_runtime import choose
from beam_text import decode
from corpus import CLI, LID, VAD, WORK, normalize, run
from evaluate import score
from podcast import DEST, EPISODES, segments


def main():
    release = Path("release/TinyASR-FA-EN")
    fixed = json.loads((release / "article-check.json").read_text())
    key = fixed["episode"]
    if key in EPISODES:
        raise ValueError("Podcast training overlap")
    body = json.loads((DEST / (key + ".json")).read_text())["content"]
    lo, hi = fixed["selected_segments"]
    a, b = fixed["article_word_span"]
    article = normalize(re.sub("<[^>]+>", " ", body)).split()
    if len(article) != fixed["total_article_words"]:
        raise ValueError("Mismatched reference")
    parts = list(segments(key))[lo:hi]
    seconds = sum(r["seconds"] for r in parts)
    if abs(seconds - fixed["base"]["seconds"]) > 1e-4:
        raise ValueError("Mismatched recording")
    pcm = [r["pcm"] for r in parts]
    specialist = [s.split("\t", 1)[1] for s in run(WORK / "fa.tzf", [("fa", f) for f in pcm])]
    groups = decode(
        CLI,
        WORK / "refine-2.tzf",
        VAD,
        LID,
        WORK / "en-ru-uk.tzf",
        WORK / "fa.tzf",
        WORK / "spacing.tsv",
        pcm,
    )
    (ROOT / "article.beam.jsonl").write_text(
        "".join(
            json.dumps(dict(id=r["id"], sha256=r["sha256"], spans=g), ensure_ascii=False) + "\n"
            for r, g in zip(parts, groups, strict=True)
        )
    )
    config = json.loads((ROOT / "lex.json").read_text())
    freq = vocabulary()

    def lexical(span):
        return choose(span, config["coefficients"][span["branch"]], freq, config["threshold"])

    outputs = dict(
        fa=specialist,
        conversation=[p["anchor"] for g in groups for p in g],
        lexical=[lexical(p) for g in groups for p in g],
    )
    result = dict(episode=key, reference=fixed["reference"], base=fixed["base"])
    for name, pred in outputs.items():
        stats = score(
            [dict(group="podcast", seconds=seconds, ref=" ".join(article[a:b]), hyp=" ".join(pred))]
        )["all"]
        result[name] = stats
        print(name, stats["wer_errors"], stats["wer"], flush=True)
    (release / "article-replay.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
