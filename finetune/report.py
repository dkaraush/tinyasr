"""Recompute paired test metrics, verify checkpoint scope and export a portable scorecard."""

import json
from pathlib import Path

import numpy as np
from corpus import BASE, WORK, digest, load, normalize
from evaluate import score
from rapidfuzz.distance import Levenshtein
from tzf import B, Joiner, W


def compare(first, second):
    def predictions(name):
        return [
            json.loads(row) for row in (WORK / f"{name}.predictions.jsonl").read_text().splitlines()
        ]

    orig, new = predictions(first), predictions(second)
    if len(new) != len(orig) or not orig:
        raise ValueError("Missing or unequal evaluation sets")
    rng = np.random.default_rng(814)
    result = {}
    a, b = score(orig), score(new)
    for name in a:
        paired = []
        for x, y in zip(orig, new, strict=True):
            for key in ("id", "ref", "group", "pcm"):
                if x[key] != y[key] or x["split"] != "test" or y["split"] != "test":
                    raise ValueError("Mismatched or non-test data")
            if name not in ("all", x["group"]):
                continue
            words = normalize(x["ref"]).split()
            paired.append(
                [len(words)]
                + [Levenshtein.distance(words, normalize(r["hyp"]).split()) for r in (x, y)]
            )
        # Paired utterance bootstrap, descriptive only. No independence assumption across speakers verified.
        arr = np.array(paired)
        n = len(arr)
        total, before, after = arr.sum(0).tolist()
        samples = arr[rng.integers(0, n, (2000, n))].sum(1)
        if before != a[name]["wer_errors"] or after != b[name]["wer_errors"]:
            raise ValueError("Metric mismatch")
        result[name] = dict(
            clips=n,
            words=total,
            errors_before=before,
            errors_after=after,
            wer_before=before / total,
            wer_after=after / total,
            target=before / total / 4,
            ratio=before / after if after else None,
            reduction=1 - after / before if before else None,
            reduction_pp_interval=np.percentile(
                100 * (samples[:, 1] - samples[:, 2]) / samples[:, 0], [2.5, 97.5]
            ).tolist(),
            cer_before=a[name]["cer"],
            cer_after=b[name]["cer"],
            latin_wer_before=a[name]["latin_wer"],
            latin_wer_after=b[name]["latin_wer"],
        )
        print(
            second,
            name,
            n,
            before,
            after,
            f"{before / total:.2%} -> {after / total:.2%}, {before / after:.2f}x",
        )
    return result


def verify(path):
    base, tuned = Joiner(BASE), Joiner(path)
    if len(base.base) != len(tuned.base):
        raise ValueError("Model size changed")
    restored = bytearray(tuned.base)
    for key in (W, B):
        shape, pos, bits, *_ = base.tensors[key]
        length = int(np.prod(shape)) * bits // 8
        restored[pos : pos + length] = base.base[pos : pos + length]
    if bytes(restored) != base.base:
        raise ValueError("Unexpected change outside output layer")
    count = sum(
        int(np.count_nonzero(a != b))
        for a, b in zip(base.parameters(), tuned.parameters(), strict=True)
    )
    if count == 0:
        raise ValueError("Unmodified checkpoint")
    return dict(
        base_sha256=digest(base.base),
        tuned_sha256=digest(tuned.base),
        bytes=len(tuned.base),
        changed=count,
    )


if __name__ == "__main__":
    release = Path("release/TinyASR-FA-EN")
    results = dict(
        model=verify(release / "en-fa-tuned.tzf"),
        training=dict(
            clips=len(load("aligned")),
            seconds=sum(r["seconds"] for r in load("aligned")),
            english_reused_in_fa_mode=len(load("cross")),
            epochs=8,
        ),
        weights_only=compare("base-test", "tuned-test"),
        automatic=compare("base-auto-test", "routed-test"),
        fresh_persian=compare("base-fresh-fa", "quality-fresh-fa"),
        constructed_turns=compare("base-turns-test", "routed-turns-test"),
        constructed_turns_routing_only=compare("base-turns-test", "stock-merged-test"),
    )
    out = json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    (release / "metrics.json").write_text(out)
    print(results["model"])
