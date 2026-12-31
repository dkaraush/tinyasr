"""Re-score the adapted bilingual candidates on validation before testing."""

import json
import shutil
from pathlib import Path

from candidate_eval import development
from corpus import WORK, load
from evaluate import evaluate
from report import compare, verify

RELEASE = Path("release/TinyASR-FA-EN")


def main():
    rows = [r for s in ("aligned", "phone", "podcast", "more-bilingual") for r in load(s)]
    candidates = {}
    for key in ("cross-8", "refine-2", "refine-4"):
        if key == "cross-8":
            name = "assist-dev"
        else:
            name = key + "-assisted-dev"
        candidates[key] = dict(direct=development(key + "-dev"), assisted=development(name))
    # Preserve the incumbent on ties. Compare assisted decoding and standalone
    # decoding separately, using the same validation utterances and beam width.
    results = dict(
        training_files=len(rows),
        seconds=sum(x["seconds"] for x in rows),
        selected={},
        development=candidates,
    )
    for mode in ("direct", "assisted"):
        winner = min(candidates, key=lambda k: candidates[k][mode]["all"]["wer"])
        results["selected"][mode] = winner
        print(mode, winner, flush=True)
        if winner == "cross-8":
            continue
        model = WORK / (winner + ".tzf")
        name = winner + "-" + mode + "-test"
        if mode == "direct":
            evaluate(model, load("test"), name)
            ref = "base-test"
            shutil.copyfile(model, RELEASE / "en-fa-refined.tzf")
        else:
            evaluate(model, load("test"), name, mode="turns", specialists="assist")
            ref = "base-auto-test"
            shutil.copyfile(model, RELEASE / "en-fa-conversation.tzf")
        results[mode] = dict(model=verify(model), test=compare(ref, name))
    (RELEASE / "refinement-experiments.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
