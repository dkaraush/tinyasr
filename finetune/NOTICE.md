# TinyASR FA / EN

This local build adapts [TinyASR by Dmytro Karaush](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84) under Apache 2.0. See LICENSE. The bilingual checkpoints have a fine-tuned joiner output layer. The conversation and refined variants continue from the first adapted model with extra public speech, including the aligned Tarjoman readings. The MWER variant uses perturbed versions of existing training utterances and a fixed-beam word-error objective. The original English and Persian specialist packs and tinylid are unmodified. Changes in this build include a Rust feature for supervised training, an ARM index calculation fix, a local transcription client and routing between speech spans.

The original models credit [YODAS v3](https://huggingface.co/datasets/espnet/yodas3), ESPnet, CC BY 3.0. See its dataset card for per-source attribution. [Silero VAD](https://github.com/snakers4/silero-vad) is provided under the MIT license in LICENSE-SILERO.

Data used to adapt or evaluate this local model

- [FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd), Google, Conneau et al., English (US) and Persian subsets, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Converted to mono PCM, sampled and normalized for this experiment. Persian spacing rules are also derived from distinct Persian training texts after excluding local validation prompts.
- [ASR Code-Switching Benchmark](https://huggingface.co/datasets/Perle-ai/ASR_Code_Switch/tree/1cc5950241e02500c43e39e8f37cce93c2dca5fb), Perle AI, [Abdoli et al.](https://arxiv.org/abs/2605.19069), Persian-English subset, MIT per its dataset card. Repartitioned for this local experiment. Results are not scores on the original full benchmark.

- [Tarjoman Podcast 2023 ASR](https://huggingface.co/datasets/PerSets/tarjoman-persian-asr/tree/66eed4c67f6447b300b6418182ebe61cbec72df5), PerSets, CC0 per the dataset card. Four public readings were automatically segmented and matched to the supplied article texts for the podcast and refinement runs. One other article was held out for an approximate alignment check.
- [Colloquial Persian read speech](https://huggingface.co/datasets/shenasa/persian-colloquial-read-speech/tree/166e1491c49d7703d34e8e6ae6da8646069bee2b) and [Spontaneous speech](https://huggingface.co/datasets/shenasa/persian-colloquial-spontaneous-test/tree/434379cbe6c44e5cd5e66bd8a8704b0c580d41ba), Shenasa, Akhavanpour and Mahdi, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Converted to mono PCM and normalized. Unseen-prompt read recordings and spontaneous conversations were reserved for evaluation.

- [Persian-Media](https://huggingface.co/datasets/areffarhadi/persian-media-eval/tree/87e6a08541dc854b932297e9ef2b2948b29d109c), Aref Farhadipour, Taraneh-ASR. The dataset card specifies research and evaluation. A 120-recording subset of the test split was used for local evaluation only.

- [Hamtech Voice Dataset Slice 1](https://github.com/shenasa-ai/speech2text/tree/5fb3c8af968e2007263c50e9e2a03a84c074f5e7/Dataset) and [Persian radio speech with consensus-verified labels](https://huggingface.co/datasets/shenasa/persian-radio-verified-asr/tree/54796a19ac2f01467a76045b6295da0d2de59a0a), Shenasa, Akhavanpour and Mahdi. The source project and verification metadata list MIT. See LICENSE-HAMTECH. Broadcasters retain rights in the broadcasts according to the dataset card. The local radio experiment uses confirmed original transcripts and reserves all human-reviewed labels and their source episodes for evaluation. It does not use replacement transcripts from commercial models as training labels.

The distribution contains no source recordings. The command-line client uses a local installation of FFmpeg.

## Optional scoring experiments

- The [FrequencyWords lists by Hermit Dave](https://github.com/hermitdave/FrequencyWords/tree/525f9b560de45753a5ea01069454e72e9aa541c6/content/2018) use OpenSubtitles 2018. The Persian and English counts were normalized, filtered by alphabet and merged. The adapted data in `lexical.json` are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The original lists and the code that generated them are not bundled.
- The pronunciation experiment used [CMUdict](https://github.com/cmusphinx/cmudict/tree/74790861f652b15e4ac49015a90074ad62a27690) on development speech only. Copyright 1993–2015 Carnegie Mellon University. The dictionary and generated spellings are not distributed. The [license and acknowledgments](https://github.com/cmusphinx/cmudict/blob/74790861f652b15e4ac49015a90074ad62a27690/LICENSE) accompany the upstream files.
