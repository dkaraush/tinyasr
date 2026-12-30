"""Generate pronunciation hints for mixed speech from training or public vocabulary."""

import collections
import itertools
import json
import re

from beam_rank import ROOT, sources, spans, vocabulary
from corpus import WORK, digest, normalize, run
from download import get
from rapidfuzz.distance import Levenshtein

DICT = "https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict"
CONSONANTS = dict(
    zip(
        "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split(),
        "ب چ د د ف گ ه ج ک ل م ن نگ پ ر س ش ت ت و و ی ز ژ".split(),
        strict=True,
    )
)
VOWELS = {
    "AE": ("", "ا"),
    "AA": ("ا", ""),
    "AH": ("", "ا"),
    "AO": ("ا", "و"),
    "AW": ("او",),
    "AY": ("ای",),
    "EH": ("",),
    "ER": ("ر",),
    "EY": ("ی", ""),
    "IH": ("ی", ""),
    "IY": ("ی",),
    "OW": ("و",),
    "OY": ("وی",),
    "UH": ("و", ""),
    "UW": ("و",),
}


def forms(phones):
    chunks = []
    for i, phone in enumerate(phones):
        key = phone.rstrip("012")
        if key in CONSONANTS:
            variants = (CONSONANTS[key],)
        elif key in VOWELS:
            variants = VOWELS[key]
            if i == 0:
                variants = tuple(x if x.startswith("ا") else "ا" + x for x in variants)
        else:
            return set()
        chunks.append(variants)
    return {"".join(parts) for parts in itertools.islice(itertools.product(*chunks), 48)}


def lexicon(freq, training):
    path = get(DICT, ROOT / "cmudict.dict")
    if (
        digest(path.read_bytes())
        != "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
    ):
        raise ValueError("Unexpected dictionary")
    lookup = collections.defaultdict(set)
    for line in path.read_text().splitlines():
        word, *sounds = line.partition("#")[0].split()
        word = word.partition("(")[0]
        if (word in freq or word in training) and re.fullmatch("[a-z]{3,}", word):
            for form in forms(sounds):
                if len(form) >= 3:
                    lookup[form].add(word)
    return {
        f: sorted(words, key=lambda w: (-training[w], -freq.get(w, 0), w))[:2]
        for f, words in lookup.items()
    }


def propose(span, english, lookup, freq, training):
    latin = set(re.findall("[a-z]{3,}", english.casefold()))
    seen = set()
    for raw in [span["anchor"]] + [v for _, v in span["paths"][:4]]:
        for w in normalize(raw).split():
            if not re.fullmatch("[آ-ی]{3,}", w):
                continue
            for suffix in ("", "های", "ها", "ی", "ه"):
                if not w.endswith(suffix):
                    continue
                form = w.removesuffix(suffix).replace("آ", "ا")
                for word in lookup.get(form, []):
                    if word in seen or word in latin:
                        continue
                    similar = any(
                        len(term) >= 4
                        and len(word) >= 4
                        and (term.startswith(word) or word.startswith(term))
                        for term in latin
                    )
                    if not (
                        similar or training[word] or (len(form) >= 4 and freq.get(word, 0) >= 500)
                    ):
                        continue
                    if freq.get(form, 0) >= 300 and not similar:
                        continue
                    seen.add(word)
                    yield word


def main():
    grouped = [(r, s[0]) for r, s in spans("dev") if len(s) == 1 and s[0]["branch"] == "mixed"]
    outputs = run(WORK / "en-ru-uk.tzf", [("en", r["pcm"]) for r, _ in grouped])
    freq = vocabulary()
    training = collections.Counter(
        w for x in sources("mixed") for w in re.findall("[a-z]{3,}", normalize(x["ref"]))
    )
    lookup = lexicon(freq, training)
    print("pronunciations", len(lookup))
    jobs = []
    active = []
    for (r, span), out in zip(grouped, outputs, strict=True):
        prompt = out.split("\t")[1]
        proposed = list(propose(span, prompt, lookup, freq, training))
        if not proposed:
            continue
        cues = re.findall("[a-zA-Z]{3,}", prompt)
        for weight in (1.3, 1.8):
            jobs.append((f"fa@{weight}", r["pcm"], " ".join(cues + proposed)))
        active.append((r, span, proposed))
    changes = [0, 0]
    replies = run(WORK / "refine-2.tzf", jobs, specialists="assist")
    for idx, (r, span, cues) in enumerate(active):
        ref = normalize(r["ref"]).split()
        options = [span["anchor"]] + [v.split("\t", 1)[1] for v in replies[2 * idx : 2 * idx + 2]]
        errs = [Levenshtein.distance(ref, normalize(x).split()) for x in options]
        for i in range(2):
            changes[i] += errs[i + 1] - errs[0]
        print(" ".join(cues), errs)
    result = dict(
        eligible=len(grouped),
        suggestions=len(active),
        changes=dict(zip(["1.3", "1.8"], changes, strict=True)),
    )
    (ROOT / "pronunciation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
