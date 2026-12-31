"""Fit a small pairwise reranker from cached TinyASR training beams."""

import argparse
import collections
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
from beam_runtime import choose
from beam_runtime import paths as paths
from beam_runtime import vocab_features as vocab_features
from competition import MODELS, NBEST, RISK, sources, unpack
from corpus import WORK, digest, load, normalize
from download import get
from evaluate import score
from rapidfuzz.distance import Levenshtein
from report import compare
from tzf import Joiner

ROOT = WORK / "rank"
WORDS = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/525f9b560de45753a5ea01069454e72e9aa541c6/content/2018/"
FILES = {
    "en": "5351ff405b1126ef555791dd4d9798a48e3e9a501a9fc481a9da957752cfb458",
    "fa": "96ea178f77022cdb2d358feb75a4fc474754daa224a4beba296ad777a514bdf7",
}


def vocabulary():
    result = collections.Counter()
    for lang, sha in FILES.items():
        path = get(WORDS + lang + "/" + lang + "_50k.txt", ROOT / (lang + ".txt"))
        if digest(path.read_bytes()) != sha:
            raise ValueError("Unexpected word count file")
        for line in path.read_text().splitlines():
            raw, n = line.rsplit(" ", 1)
            w = normalize(raw)
            if w and " " not in w and re.fullmatch(r"[a-z]+" if lang == "en" else r"[آ-ی]+", w):
                result[w] += int(n)
    return dict(result)


def cached_training():
    for key, model in MODELS.items():
        m = Joiner(model)
        folder = RISK / (key + "-" + digest(m.base)[:12] + "-" + str(NBEST))
        for r in sources(key):
            if r["split"] != "train":
                raise ValueError("Ranking requires only training examples")
            _, _, rows = unpack((folder / (r["sha256"] + ".bin")).read_bytes())
            beam = []
            for ll, ids, _ in rows:
                text = "".join(m.pieces[t] for t in ids if t != 12).replace("▁", " ").strip()
                beam.append((ll, text))
            if beam:
                yield r, paths(dict(anchor=beam[0][1], paths=beam))


def examples(freq):
    pairs = []
    for r, options in cached_training():
        ref = normalize(r["ref"]).split()
        rows = []
        for ll, text in options:
            seq = normalize(text).split()
            feature = np.r_[ll, vocab_features(seq, freq)]
            rows.append((Levenshtein.distance(ref, seq), feature))
        differences = []
        for (a, x), (b, y) in itertools.combinations(rows, 2):
            if a != b:
                differences.append((x - y if a < b else y - x))
        if differences:
            pairs.append((r["group"], np.stack(differences)))
    return pairs


def fit(rows, penalty):
    # Group-normalized pairwise logistic loss, L2 regularization and Newton steps.
    x = np.concatenate(rows)
    mass = np.concatenate([np.full(len(r), 1 / len(r)) for r in rows])
    beta = np.zeros(x.shape[1])
    for _ in range(25):
        d = 1 / (1 + np.exp(np.clip(x @ beta, -40, 40)))
        gradient = penalty * beta - x.T @ (mass * d)
        hessian = penalty * np.eye(len(beta)) + (x.T * (mass * d * (1 - d))) @ x
        change = np.linalg.solve(hessian, gradient)
        beta -= change
        if np.max(np.abs(change)) < 1e-8:
            break
    return beta


def spans(part):
    records = load("dev") + load("extra-dev") if part == "dev" else load(part)
    groups = load("rank/" + part + ".beam")
    for r, g in zip(records, groups, strict=True):
        if r["id"] != g["id"] or r["sha256"] != g["sha256"]:
            raise ValueError("Unexpected audio identity")
        yield r, g["spans"]


def oracle(part):
    data = []
    for r, s in spans(part):
        candidates = [paths(p) for p in s]
        ref = normalize(r["ref"]).split()

        # Descriptive upper bound only. No path choice or reference from
        # this diagnostic is stored in the runtime or feature caches.
        def errors(words, ref=ref):
            return Levenshtein.distance(ref, normalize(" ".join(words)).split())

        a = errors([o[0][1] for o in candidates])
        b = errors([max(o, key=lambda x: x[0])[1] for o in candidates])
        if math.prod(len(v) for v in candidates) > 20000:
            raise ValueError("Too many options for oracle")
        low = min(errors([x[1] for x in alt]) for alt in itertools.product(*candidates))
        data.append((r["group"], [1, len(ref), a, b, low]))
    summary = {}
    for key in ["mixed", "fa", "en", "all"]:
        values = np.sum([v for g, v in data if g == key or key == "all"], axis=0).tolist()
        print(part, key, values, flush=True)
        summary[key] = dict(
            zip(["clips", "words", "anchor", "highest_score", "oracle"], values, strict=True)
        )
    (ROOT / "dev-oracle.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def verify(records, rank):
    result = []
    for r, beams in records:
        text = " ".join(x for x in (rank(p) for p in beams) if x)
        result.append(dict(r, hyp=text))
    return score(result), result


def main():
    freq = vocabulary()
    pairs = examples(freq)
    print(
        "training",
        collections.Counter(g for g, _ in pairs),
        sum(len(x) for g, x in pairs),
        flush=True,
    )
    records = list(spans("dev"))
    result = {}
    grid = []
    for penalty in (2, 10, 40):
        global_fit = fit([x for _, x in pairs], penalty)
        for separate in (False, True):
            coefs = {
                key: fit([x for g, x in pairs if key == g], penalty) if separate else global_fit
                for key in MODELS
            }
            name = f"{penalty}-" + ("per" if separate else "shared")
            result[name] = {key: v.tolist() for key, v in coefs.items()}
            for threshold in (0.0, 0.5, 1.5):

                def ranking(p, c=coefs, t=threshold):
                    return choose(p, c[p["branch"]], freq, t)

                stats, _ = verify(records, ranking)
                errors = {k: v["wer_errors"] for k, v in stats.items()}
                grid.append(dict(name=name, threshold=threshold, errors=errors))
                print(name, threshold, errors)
    (ROOT / "fit.json").write_text(json.dumps(result, indent=2) + "\n")

    best = min(grid, key=lambda x: (x["errors"]["all"], x["errors"]["mixed"]))
    selected = dict(
        best,
        coefficients=result[best["name"]],
        grid=grid,
        by_group=dict(collections.Counter(g for g, _ in pairs)),
        pairs=sum(len(x) for g, x in pairs),
    )
    (ROOT / "lex.json").write_text(json.dumps(selected, indent=2) + "\n")


SETS = {
    "test": ("base-auto-test", "balanced-test"),
    "fresh-fa": ("base-fresh-fa", "balanced-fresh-fa"),
    "media-test": ("media-base", "balanced-media"),
    "phone-test": ("base-phone", "balanced-phone"),
    "radio-test": ("radio-original-test", "rank/radio-conversation"),
}


def export(tag, config, rank_for_part, parts):
    metrics = dict(selected=config, parts={})
    for part in parts:
        name = "rank/" + tag + "-" + part
        records = list(spans(part))
        _, rows = verify(records, rank_for_part(part))
        before, previous = SETS[part]
        if len(rows) != len({r["id"] for r in rows}) or any(r["split"] != "test" for r in rows):
            raise ValueError("Invalid evaluation split")
        (WORK / (name + ".predictions.jsonl")).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
        if part == "radio-test":
            _, anchors = verify(records, lambda p: p["anchor"])
            (WORK / (previous + ".predictions.jsonl")).write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in anchors)
            )
        metrics["parts"][part] = dict(
            original=compare(before, name), conversation=compare(previous, name)
        )
        specialist = {
            "radio-test": "radio-base-test",
            "media-test": "media-fa",
            "phone-test": "direct-fa",
        }.get(part)
        if specialist:
            metrics["parts"][part]["fa_specialist"] = compare(specialist, name)
    if set(parts) == set(SETS):
        dest = Path("release/TinyASR-FA-EN") / (tag + "-experiments.json")
        dest.write_text(json.dumps(metrics, indent=2) + "\n")


def lexical(parts):
    config = json.loads((ROOT / "lex.json").read_text())
    freq = vocabulary()

    def rank(p):
        return choose(p, np.asarray(config["coefficients"][p["branch"]]), freq, config["threshold"])

    cues = json.loads((ROOT / "pronunciation.json").read_text())
    config["pronunciation_dev"] = cues
    config["dev_diagnostic"] = json.loads((ROOT / "dev-oracle.json").read_text())
    config["vocabulary_sha256"] = FILES
    config["vocabulary_size"] = len(freq)
    export("lex", config, lambda _: rank, parts)
    if set(parts) == set(SETS):
        params = dict(
            coefficients=config["coefficients"],
            threshold=config["threshold"],
            frequencies=freq,
            source=WORDS,
            license="https://creativecommons.org/licenses/by-sa/4.0/",
            attribution="FrequencyWords, Hermit Dave. Normalized and merged English and Persian OpenSubtitles 2018 word counts.",
        )
        target = Path("release/TinyASR-FA-EN/lexical.json")
        target.write_text(json.dumps(params, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["train", "oracle", "evaluate"])
    p.add_argument("--part", choices=list(SETS))
    args = p.parse_args()
    if args.step == "train":
        main()
    elif args.step == "oracle":
        oracle("dev")
    else:
        lexical([args.part] if args.part else list(SETS))
