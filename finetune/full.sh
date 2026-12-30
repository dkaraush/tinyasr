#!/bin/bash
# End-to-end public data recipe. Run from a fresh checkout with Python activated.
set -euo pipefail
cd "$(dirname "$0")/.."
finetune/reproduce.sh
python finetune/colloquial.py
python finetune/podcast.py
finetune/extended.sh
python finetune/phone_eval.py work/cross-8.tzf routed-phone --baseline
python finetune/extended_eval.py
python finetune/phone_direct.py
python finetune/podcast_check.py
python finetune/persian_eval.py
python finetune/media_eval.py prepare
python finetune/media_eval.py
python finetune/assisted_eval.py --dev
python finetune/assisted_eval.py
python finetune/assisted_eval.py --report
python finetune/specialists.py prepare
python finetune/specialists.py initial
finetune/expand.sh
python finetune/refine.py --prepare
python finetune/candidate_eval.py
python finetune/refine_eval.py
python finetune/balanced_eval.py validate
python finetune/balanced_eval.py test
python finetune/balanced_eval.py additional
python finetune/balanced_eval.py report
python finetune/raw.py
python finetune/joint.py
python finetune/joint_eval.py
python finetune/augment.py
for language in mixed fa en; do
    python finetune/risk.py "$language"
    python finetune/risk_eval.py "$language"
done
python finetune/risk_eval.py report
python finetune/passes_eval.py consensus
python finetune/passes_eval.py review
python finetune/radio.py prepare
python finetune/radio.py train
python finetune/radio.py report
python finetune/beam_text.py dev
python finetune/beam_rank.py train
python finetune/beam_rank.py oracle
python finetune/beam_cues.py
for split in test fresh-fa media-test phone-test radio-test; do
    python finetune/beam_text.py "$split"
done
python finetune/beam_rank.py evaluate
python finetune/beam_podcast.py
python finetune/test_training.py -v
python finetune/check_bundle.py
python finetune/check_launchers.py
finetune/archive.sh
python finetune/check_archive.py
