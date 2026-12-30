"""Approximate one-episode transfer check. Keep one contiguous body, including errors."""

import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from corpus import BASE, WORK, normalize, run
from evaluate import score
from podcast import DEST, EPISODES, fetch, segments

key = "413833719"
if key in EPISODES:
    raise ValueError("Evaluation recording used in training")
fetch(key)
parts = list(segments(key))
article = json.loads((DEST / (key + ".json")).read_text())["content"]
reference = normalize(re.sub("<[^>]+>", " ", article)).split()


def decode(model, rows):
    lines = run(model, [("fa", row["pcm"]) for row in rows])
    return [normalize(s.split("\t", 1)[1]).split() for s in lines]


def flatten(rows):
    return [w for row in rows for w in row]


# The independent stock Persian specialist anchors only the two outer boundaries.
anchors = decode(WORK / "fa.tzf", parts)
spans = SequenceMatcher(None, flatten(anchors), reference, autojunk=False).get_matching_blocks()
mapping = {i + n: j + n for i, j, length in spans if length >= 3 for n in range(length)}
position = 0
starts, ends = [], []
for k, words in enumerate(anchors):
    if words and position in mapping:
        starts.append((k, mapping[position]))
    position += len(words)
    if words and position - 1 in mapping:
        ends.append((k + 1, mapping[position - 1] + 1))
lo, a = starts[0]
hi, b = ends[-1]
if b - a < len(reference) * 0.5 or hi - lo < len(parts) * 0.5:
    raise ValueError("Insufficient article coverage")
heldout = parts[lo:hi]
release = Path("release/TinyASR-FA-EN")
stats = dict(
    episode=key,
    total_segments=len(parts),
    selected_segments=[lo, hi],
    article_word_span=[a, b],
    total_article_words=len(reference),
    reference="article text with automatic outer alignment",
)
for name, path in (
    ("base", BASE),
    ("podcast", release / "en-fa-podcast.tzf"),
    ("mixed", release / "en-fa-tuned.tzf"),
):
    guessed = flatten(decode(path, heldout))
    stats[name] = score(
        [
            dict(
                group="podcast",
                seconds=sum(x["seconds"] for x in heldout),
                ref=" ".join(reference[a:b]),
                hyp=" ".join(guessed),
            )
        ]
    )["all"]
    print(name, stats[name]["words"], stats[name]["wer"], flush=True)
(release / "article-check.json").write_text(json.dumps(stats, indent=2) + "\n")
