# Persian and English fine-tuning

The original TinyASR library still builds with its default features. Enable `finetune` for the batch binary and teacher-forced training features. The exported `.tzf` loads in the standard TinyASR engine. This recipe targets the bilingual RNN-T in `models/en-fa.tzf.gz` at commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`. The separate specialist recipe handles token-duration models. Both paths check the output vocabulary. See [the offline runner](README.fa.md) and [sources](NOTICE.md).

The complete sequence is in `finetune/full.sh`. This includes the additional recordings, the bilingual checkpoints, the specialist experiments and packaging. Run it in place of the shorter `finetune/reproduce.sh` below to rebuild every experiment. The individual steps below document that sequence. The Persian results narrative in the distributed package describes the original local run. The scripts generate fresh JSON reports when repeated.

## Run the tested checkpoints

In a fresh checkout with the five original compressed assets in ``models/``, use Bash, Python 3.10+, gzip, FFmpeg and Rust with edition 2024 support. The following commands build the CLI and reconstruct the checkpoints without downloading speech or running training.

```bash
finetune/quickstart.sh
release/TinyASR-FA-EN/transcribe --conversation sample.wav
release/TinyASR-FA-EN/transcribe --mwer sample.wav
```

The first command line after setup uses automatic routing. The second runs a single bilingual checkpoint in Persian mode for code-switching. The upstream models and default Rust feature set are preserved. Run setup in a clean checkout because it writes to ``work/`` and ``release/``.

The files in ``checkpoints/`` contain gzipped byte differences modulo 256 for the output weight followed by its bias. Each model starts from the same uncompressed ``en-fa.tzf``. The reconstruction script checks the base and every result against [SHA-256 hashes](checkpoints/manifest.json). The additional spacing and lexical assets are gzip-compressed. To export another training run, use ``python3 finetune/checkpoints.py pack release/TinyASR-FA-EN`` in a separate checkout.

### Local evaluation

| Speech | Clips | Original automatic WER | Conversation WER |
| --- | ---: | ---: | ---: |
| Persian and English in one utterance | 60 | 31.07% | 14.91% |
| Persian | 80 | 9.22% | 10.00% |
| English | 133 | 10.84% | 7.68% |
| All | 273 | 13.71% | 9.69% |

This is a local subset of Perle and FLEURS with 5,676 reference words. The automatic comparison includes routing, word boundaries and specialist models. For an isolated weight comparison with the language fixed to Persian, the bilingual MWER checkpoint reduced mixed-speech errors from 288 to 167 out of 959 words. The automatic pipeline regressed on the primary Persian subset. The separate public media and podcast checks do not establish a general improvement on broadcast speech. The main test was measured in several iterations and Perle speaker independence is unknown. See the [paired metrics](results/balanced-metrics.json), [weight-only tests](results/risk-experiments.json), [optional lexical scorer](results/lex-experiments.json) and [Persian report](results/RESULTS.fa.md).

## Reproduce the bilingual training run

Use an isolated checkout with the changes in this folder and in Rust, the model files from the original commit, Rust with edition 2024 support, Python 3.12, curl, gzip and FFmpeg. Commands run from the repository root. This downloads public data and writes generated data under `work/` and models under `release/`. Use a fresh directory to avoid mixing caches or replacing a previous run.

```bash
uv venv --python 3.12
uv pip install -r finetune/requirements.lock
source .venv/bin/activate
finetune/reproduce.sh
cargo test --release --features finetune
```

On this machine Rust is in `.local/cargo/bin`. The build script recognizes it automatically. For other Cargo commands in this checkout, set the shell environment first.

```bash
export CARGO_HOME="$PWD/.local/cargo" RUSTUP_HOME="$PWD/.local/rustup"
export PATH="$CARGO_HOME/bin:$PWD/.venv/bin:$PATH"
```

- `download.py` pins the data revisions. `corpus.py` sorts distinct normalized Perle transcripts by SHA-256, reserves the last fifth for testing and an intermediate block for validation. For each FLEURS language it uses complete recordings in the first 64 MiB of each archive, keeping the first instance of each normalized prompt. The first 18 training prompts form validation. Test audio comes from the test split. `check_fa.py` separately evaluates previously unused Persian FLEURS dev prompts.
- `corpus.py` checks normalized text and PCM hashes for cross-partition overlap. A 20 second cap is used for alignment. The mixed corpus has no speaker IDs, so the split cannot guarantee unseen voices. No private recordings or user transcripts were used.
- Rust emits the original projected encoder outputs, transcript-conditioned predictor outputs, allowed IDs and target tokens. `align.py` computes forward/backward posteriors under the frozen joiner with a blank or one emission per frame. It keeps states with mass above 0.005. This is a fixed-alignment approximation to transducer training. It does not update the encoder or predictor.
- `train.py` fits the final linear weights and biases with AdamW and a straight-through row-wise INT8 quantizer. The bilingual run uses seed 47, learning rate 0.0015, batches of 1024 states, double weight for mixed recordings, and soft targets from the starting model on monolingual examples. English audio also trains the Persian mode that allows both alphabets. Apple MPS was used. Exact floating-point results can vary across platforms.
- `tzf.py` preserves the input header, scales and every other tensor. `report.py` checks this byte by byte, re-scores the saved hypotheses and calculates descriptive paired 95% bootstrap intervals in percentage points with 2000 resamples. The results are local subset measurements. They are not directly comparable to published benchmark tables.
- WER uses word-level Levenshtein distance divided by total reference words. Both sides receive the same normalization of case, punctuation, Arabic versus Persian letters, combining marks, digits, apostrophes and zero-width non-joiners. CER omits spaces. Latin WER restricts both sequences to words containing Latin letters. It can exceed 100% due to insertions.
- `turns.py` is a separate stress test using existing held-out FLEURS clips. It pairs one Persian and one English utterance in alternating order with 800 ms silence. These pairs do not count as additional independent recordings. The baseline uses one language decision per file. The routing ablation keeps the base weights. Quality mode also uses the English and Persian specialist packs. Within-utterance switching is evaluated separately on Perle.
- The routing heuristic was revised after the first evaluation to rejoin adjacent same-language spans and require an independent Latin word. The Persian FLEURS dev sample and phone tests were reserved for a fresh check. The original weights-only comparison uses the unchanged beam-4 decoding path.

## Public recordings and podcast experiment

```bash
python finetune/colloquial.py
python finetune/podcast.py
finetune/extended.sh
python finetune/phone_eval.py work/cross-8.tzf routed-phone --baseline
python finetune/extended_eval.py
```

Run these after the bilingual recipe. Shenasa read-speech training excludes all held-out speakers, all held-out prompts, and clips over 20 seconds. The 30 recordings with both an unseen speaker and an unseen prompt use the verified references. The 40 spontaneous phone recordings are only for testing. We decode full recordings. The supplementary affix-spacing calculation is an approximation, so these numbers should not be compared to paper results with other segmentation or normalization.

Tarjoman episodes 413833713, 413833714, 413833715 and 413833718 are training sources. Audio is cut at low-energy points. The stock Persian specialist identifies matching article spans with adjacent word anchors at both ends. Retain at least six words, one to 4.5 words per second and at most 12% word edits. Targets come from the article text. This automatic alignment favors easy passages. The additional check in `python finetune/podcast_check.py` holds out episode 413833719. It evaluates a single contiguous excerpt using the article as a proxy transcript, with outer endpoints aligned by the stock Persian specialist. Only interpret it as a rough check. The written article may differ from the recording.

New models are trained from the original bilingual weights on the union of the bilingual training recipe, accepted read speech and aligned podcast clips. They use triple weight on mixed-language clips. Candidate selection uses only the original 76 validation recordings. The phone comparisons are saved separately. The test sets are never supplied to the training step.

Use `python finetune/phone_direct.py` after extended evaluation to measure the single-model Persian mode on these recordings. The release includes the raw results in `phone-metrics.json`. The two checkpoints and the automatic router are distinct configurations. The bilingual weights-only test and the public-speech weights-only test use identical language hints and beam width. The automatic results include the effects of utterance splitting, language identification and specialist models.

Use `python finetune/persian_eval.py` for the separate unmodified Persian specialist and, after the assisted evaluation, `python finetune/check_bundle.py` to smoke-test the audio wrapper against the selected checkpoints. The packaged directory is intended for macOS on Apple Silicon. To rebuild for a different CPU, copy the new native executable from `target/release/bilingual` instead of reusing the supplied binary.

After running the evaluation scripts, `finetune/archive.sh` verifies the model and executable checksums and writes a local ZIP. On a fresh checkout, place the following five files under `models/` from the exact upstream revision specified above if they are absent.

```text
en-fa.tzf.gz
en-ru-uk.tzf.gz
fa.tzf.gz
silero_vad.onnx.gz
tinylid.bin.gz
```

## Second-pass decoding and independent interview check

Use the same original Rust model packs and prepared datasets as above. The paths in these commands are relative to the project root.

```bash
python finetune/media_eval.py prepare
python finetune/media_eval.py
python finetune/assisted_eval.py --dev
python finetune/assisted_eval.py
python finetune/assisted_eval.py --report
```

The earlier assisted decoder uses only audio at inference. The current conversation default is described under Persian word boundaries below. The English specialist proposes terms of at least three ASCII letters. The bilingual model receives these through the native context graph with a score of 1.3. On its Persian branch, we add 1.25 to the bias of English alphabetic tokens in memory at load time. The checkpoint on disk is unchanged. For English-detected segments, three or more words with Persian letters allow switching back to the bilingual result. Segments without a standalone English word fall back to the Persian specialist. This adds one or two passes over the audio. The calibration and prompt score were selected on the original dev set. The test corpus has been measured across multiple versions, so its deltas are descriptive.

The 120 Persian-Media test clips were selected by sorting the SHA-256 digests of the filenames and taking at most one clip per numeric source ID. This is a separate media check, including news, entertainment and interviews from social media. The manifest does not establish a TV origin for each clip. The public dataset is reserved for research evaluation. No clip is used in training. The original Persian transcripts use the same local normalization as the other comparisons here. These subset results are not official benchmark scores.

## Training experiments with the specialists and additional speech

```bash
python finetune/specialists.py prepare
python finetune/specialists.py initial
finetune/expand.sh
python finetune/refine.py --prepare
python finetune/candidate_eval.py
python finetune/refine_eval.py
python finetune/test_training.py -v
```

These experiments use the prepared public samples, including the four Tarjoman readings, the telephone training partition and the original FLEURS training examples. For the larger experiments we extend only the pinned FLEURS training archives from 64 to 256 MiB per language, verify the overlapping 4096 bytes and exclude normalized prompts or PCM hashes already present. The first 48 additional eligible samples per language sorted by SHA-256 of the clip ID are reserved for a new validation set. Training and validation records remain in separate manifests. The original tests are unchanged.

For TDT, the duration distribution is read from the frozen INT8 or FP32 head. A non-blank advances one label and zero or more frames. A blank advances at least one frame. The forward-backward recursion traverses diagonals of constant time plus label index and requires termination at the final frame with all labels emitted. The training lattice does not model the beam decoder's finite zero-duration run limit. It is tested against exhaustive enumeration on tiny lattices. We update only the first 1056 rows of the output weight and bias. The English pack's remaining languages, scales and duration head are unchanged.

The bilingual refinement starts from cross-8 and recomputes teacher-forced alignments under those weights. It uses additional monolingual data and an extra loss on English-block label emissions within mixed speech. The alignment caches are separate from the initial run. Development scores for experimental models are saved in work/. Models used for each reported measurement are identified in the corresponding results file.

## Persian word boundaries and projection experiments

After the steps above, the following commands reproduce the new experiments. The scripts audit normalized reference overlap, use development data for selection and keep the original primary test IDs unchanged.

```bash
python finetune/balanced_eval.py validate
python finetune/balanced_eval.py test
python finetune/balanced_eval.py additional
python finetune/balanced_eval.py report
python finetune/raw.py
python finetune/joint.py
python finetune/joint_eval.py
```

The default conversation mode uses the balanced decoder and the conversation checkpoint with the same English context graph. A lone short Latin word requires corroboration from the English recognizer. An independent word of five or more Latin letters, or two independent words of at least two Latin letters each, also qualify. The guard affects which model supplies the words. It cannot change the audio or language of a reference. A second step changes Persian spacing in the hypothesis only. It learns from distinct upstream Persian FLEURS training transcripts, omitting every prompt in the two local development partitions. A spacing change needs six examples and a frequency at least three times the count of its alternative plus smoothing. Joining two words requires actual zero-width non-joiner evidence. The Rust loader checks that no letter is added, removed or substituted. Scoring uses the exact same normalization as in earlier comparisons.

The experimental full joiner starts from the independent four-epoch refined weights. The Rust helper exports the raw acoustic encoder and teacher-forced decoder vectors for each training example. The forward path quantizes the input of each projection to signed 8-bit values per row with ties away from zero. The exporter checks both reconstructed projections against the native reference on every training input. There are 981 unique audio clips plus 96 English clips reused in the bilingual mode. This is the same audio as the refined model.

The encoder projection, predictor projection and output layer are optimized together for three epochs, including their biases. The acoustic encoder and history network remain frozen. Each layer has the calibrated scales from the source checkpoint. Training uses the fixed-alignment approximation with new alignments from the refined checkpoint, half-precision cached features, a straight-through weight quantizer and a KL penalty on top of the blank and token targets. The training scripts export epochs one and three. The model audit checks changes to all three layers and rejects any changed byte outside the six tensors. Selection is by total validation WER independently for known-language and automatically routed speech. Ties keep the incumbent.

For the optional English-only cue experiment, obtain the additional upstream `models/en-es-it-pt.tzf.gz` at the same commit, decompress it to `work/fusion/en-es-it-pt.tzf`, then run `python finetune/cue_eval.py`. This evaluates the selected strength against the English specialist on the English holdout. The extra model is not used by the package. The three-field batch request is `LANG@WEIGHT`, tab, raw PCM path, tab, space-separated acoustic cues. It is separate from the four-field supervised training request and is never populated with reference text.

## Sequence-level word error experiment

Run the following after the baseline and refinement stages. Use a fresh cache when changing the model code or data. No test or development text is passed to the native competing-path search.

```bash
python finetune/augment.py
for language in mixed fa en; do
    python finetune/risk.py "$language"
    python finetune/risk_eval.py "$language"
done
python finetune/risk_eval.py report
python finetune/passes_eval.py consensus
python finetune/passes_eval.py review
```

The feature-gated batch interface accepts three tab-separated fields for this experiment. They are `nbest-LANG`, a raw 16 kHz audio path and an output path. Recordings must be no longer than 20 seconds. The native engine searches eight alternatives with the encoder run once and exports the final log scores, token IDs, projected encoder features and each history's projected predictor states. The binary format starts with NB01. The loader checks dimensions, finite values, ID range and descending score order.

The bilingual run uses 198 speed/noise variants of existing training recordings. The Persian and English runs use their separate specialist training partitions. These are repeated training examples, so they do not increase the count of distinct source recordings. Normalized transcripts are unique within each beam after deduplication. Retain up to four paths with differing word edit counts, including the lowest-error available path. Utterances with constant costs carry no word error gradient and are omitted. Only the training partition supplies the edit costs.

For each alternative we compute a fixed alignment posterior from its own token sequence. Update its native score by adding the sum over alignment states of the blank and token log probability changes weighted by their initial posterior masses. The duration distribution stays fixed for the token-duration models. This approximates the sequence likelihood change. It does not differentiate through search or recompute the full alignment after each update. The objective minimizes expected excess word edits over a softmax of the adjusted scores at temperature 1.5, with a weight of 10 on the mean occupancy-weighted KL divergence to the starting distribution. A straight-through per-row quantizer keeps the original scales. AdamW uses a learning rate of 0.0004, batches of five utterances and four epochs. The byte audit permits changes only to the 2,080 bilingual or 1,056 specialist output rows and their biases.

Compare the two- and four-epoch checkpoints with the incumbent on the same development recordings for the respective modes. Keep the incumbent on ties. The selection uses total word edits. The two optional decoder experiments separately test a conservative agreement rule at speeds 0.96, 1 and 1.04 and a selective additional pass with the two-epoch bilingual model. The latter is eligible only where the previous model selected bilingual output. It requires corroboration of the new English words under the same evidence rule and rejects increases in the number of words with both scripts attached. The test condition for either experiment requires fewer overall development word edits and no increase in development mixed word edits.

## Radio speech

```bash
python finetune/radio.py prepare
python finetune/radio.py train
python finetune/radio.py report
```

The radio recipe retrieves selected ZIP members by byte range from the public Hamtech archive. A sparse local index has a logical size of 2.48 GB. On a filesystem supporting sparse files the actual storage for it is much lower. Pinned checksums cover the two metadata tables and the archive directory. Individual clips must match the directory CRC. All 300 human-reviewed transcripts are reserved for testing. The filename prefix preceding the last underscore is used as the episode identifier. Omit every test episode from training and validation. Keep only the original transcript where confirmation is recorded, the label matches the original, confidence is at least 0.90, and the transcript has at least four words. The score is a source field and has no guarantee of calibrated accuracy. No replacement model-generated labels enter training. Hash the episode identifier modulo five for local validation and reject duplicate audio or normalized text. Episodes are separated, but the same programmes and speakers can recur.

Radio fine-tuning starts from the original Persian specialist. Combine the filtered training data with the earlier Persian recordings for rehearsal. Fit the token-duration output projection for four epochs and select on radio validation at epochs two and four against the base specialist. Compare any validation winner against human-corrected radio labels, the original Persian test subset and media recordings. No broadcast audio is in the release.

## Transcript selection

After the risk, balanced and radio runs, the following commands reproduce the additional tests.

```bash
python finetune/beam_text.py dev
python finetune/beam_rank.py train
python finetune/beam_rank.py oracle
python finetune/beam_cues.py
for split in test fresh-fa media-test phone-test radio-test; do
    python finetune/beam_text.py "$split"
done
python finetune/beam_rank.py evaluate
python finetune/beam_podcast.py
```

For transcript selection, the Rust batch option `--paths` expects the same recognizers and spacing file as `--balanced`. For each routed segment it retains the regular beam-four text as the first choice, then separately decodes up to twelve alternatives from audio with the selected model and the same English cues. This second decode uses the whole segment and a wider search. Spans outside 0.25–30 seconds and empty transcripts retain the original result. Hypotheses carry the native search score, including context refunds. Candidates with matching normalized words collapse to a single option. Preserve the anchor's spelling on ties. Use the best available score as a proxy if the anchor is absent from the wider search. The protocol is a series of unit-separated spans with tab-separated branch, original text and alternating score/text fields. The native process receives only mode and PCM path. The Python collector verifies anchor identity on every previously evaluated file.

The lexical ranker uses the saved eight-path audio-only searches from risk training. For each training clip, compare all pairs with different reference edit distances. The logistic objective prefers the lower-cost choice and weights all pairs from one recording to sum to one. The features include the acoustic score, length, repeated words, digit counts, mixed-script fragments, and word frequency or missing-word length by alphabet. The 14 coefficients are fitted with Newton steps and an L2 penalty. Choose between global and per-branch fits, three regularization strengths and three anchor bonuses on validation. Break ties in overall validation edits using mixed-speech edits. The word-frequency data come from two pinned public lists. The fitted scorer and merged counts are stored in `lexical.json`. All runtime ranking uses candidate text only. `--lexical` requires Python 3.8 or later and the standard library. The default runner and acoustic weights remain independent of it.

The oracle diagnostic uses the reference only to measure the fewest possible edits among combinations of complete candidate spans on development speech. It never writes preferred texts. A separate development experiment converts English pronunciations to plausible Persian spellings, finds possible additional English cues in mixed-speech candidates and decodes the audio again with those cues. It covers only recordings routed to a single mixed span. Both checks are reported separately from the trained scorer. The held-out podcast check reuses the original article bounds and scores the contiguous passage once. The article text is an approximate reference.
