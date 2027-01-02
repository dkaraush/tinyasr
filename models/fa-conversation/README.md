# Conversational Persian

This optional checkpoint targets informal Persian speech without vocabulary hints. It made 56 fewer word errors on a small telephone benchmark and 119 more on read FLEURS speech. The standard Persian model remains the default.

## Build from a source checkout

Run from the repository root with Python 3. No downloads or extra Python packages are needed.

```sh
python3 models/fa-conversation/build.py fa-conversation.tzf
```

Pass the uncompressed file to `tinyasr_load_file` with the usual decompressed Silero VAD. Use language `fa` and leave context unset. The script refuses to overwrite an existing file. It checks both the base and the reconstructed model against their SHA-256 digests.

## Weights

The base is [fa.tzf.gz at c2e03f2](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/models/fa.tzf.gz). The [Apache 2.0 license](../../LICENSE) covers this modified projection. The 266 KiB file contains only the two replacement payloads for `joiner.encoder_proj`, in order.

- The 512 × 512 INT8 matrix is followed by 4,096 little-endian FP16 scales, one per 64 weights.
- The bias contains 512 little-endian FP32 values.

All other bytes stay unchanged. The result is a regular 40,114,515-byte TZF7 file. The runtime has no dependency on the builder or the original model.

## Training

The [Mozilla Common Voice 17 Persian training split](https://huggingface.co/datasets/MohammadGholizadeh/common-voice-17-farsi/tree/2ed0b499964fb405b241d406de7b20b1e7e24145) supplied 17,872 distinct recordings after filtering. Training excluded validation and test speakers, clip paths and normalized prompts. Speed, echo, noise and bandwidth augmentation brought the total to 19,786 examples (21.96 hours). The references lacked Persian half-spaces. The base recognizer supplied their placement only for unambiguous training words with identical letters.

Four AdamW epochs updated only the acoustic projection using fixed TDT alignments, simulated INT8 quantization and a KL penalty on token and duration predictions against the base model. The acoustic encoder, vocabulary, predictor and output heads stayed fixed.

A second stage used 815 additional clips (74 minutes) and 1,340 training views including 16 kbit/s Opus variants. We kept both views of each recording in the same update. We optimized the projection and bias with a token-and-duration sequence objective and quantized forward passes. Development scoring selected a quarter of the first epoch's weight change, applied to the previous floating-point projection before repacking. The exported model needs no inference changes.

### Additional data and credits

- Mozilla Common Voice contributors, [Common Voice 25 Persian](https://huggingface.co/datasets/Reza2kn/Common-Voice-25-Persian-Raw/tree/9ad9562f1409b5c59764d0cf0501773db46432be), [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The 571 read clips included 155 targeted clips from just four speaker IDs.
- Neda Mousavi, [Pertsch](https://sadar.uni-halle.de/handle/1914118/25), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We segmented spontaneous descriptions of how to prepare a dish and converted romanized transcripts to Persian script with language model assistance. The split used 18 speakers for training (175 clips), six for development and six for testing. These are elicited monologues. Script conversion has not had an independent human audit.
- The interviews below supplied 69 clips. We extracted and resampled audio, removed introductions and endings, segmented around pauses and generated provisional transcripts with [Shenava Koochik](https://huggingface.co/blackorbs/shenava-koochik-sherpa-onnx-int8/tree/2d0936ec41bb776fe1f0e551c7cc1207d87bd3ef). Agreement filtering against the previous model may favor easier speech. The excerpts lack verified accent labels.

| Interview and author | License | Clips |
| --- | --- | ---: |
| Anass (WMF), [Wikimedia Strategy 2030 - Advocacy - Interview Mohsen Salek (FA)](https://commons.wikimedia.org/wiki/File:Wikimedia_Strategy_2030_-_Advocacy_-_Interview_Mohsen_Salek_(FA).webm), [original](https://www.youtube.com/watch?v=ZMjP1F4_4n0) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 19 |
| Fars Media Corporation, [Fars News Agency Interview with Kazem Darabi](https://commons.wikimedia.org/wiki/File:Fars_News_Agency_Interview_with_Kazem_Darabi.webm), [original](https://www.farsnews.ir/news/14010221000190/%D8%B4%D8%A8%D8%A7%D9%87%D8%AA%E2%80%8C%D9%87%D8%A7%DB%8C-%D8%AF%D8%A7%D8%AF%DA%AF%D8%A7%D9%87-%D9%85%DB%8C%DA%A9%D9%88%D9%86%D9%88%D8%B3-%D8%A8%D8%A7-%D9%85%D8%AD%D8%A7%DA%A9%D9%85%D9%87-%D8%AD%D9%85%DB%8C%D8%AF-%D9%86%D9%88%D8%B1%DB%8C-%DA%86%DA%AF%D9%88%D9%86%D9%87-%D8%A7%D9%BE%D9%88%D8%B2%DB%8C%D8%B3%DB%8C%D9%88%D9%86-%DB%8C%DA%A9) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 20 |
| Fars Media Corporation, [Fars News Agency - Interview with General Yousef Ghorbani](https://commons.wikimedia.org/wiki/File:Fars_News_Agency_-_Interview_with_General_Yousef_Ghorbani.webm), [original](https://www.farsnews.ir/media/13990214000826/%D9%81%D8%B1%D9%85%D8%A7%D9%86%D8%AF%D9%87-%D9%87%D9%88%D8%A7%D9%86%DB%8C%D8%B1%D9%88%D8%B2-%D8%A7%D8%B1%D8%AA%D8%B4-%D8%A7%DB%8C%D8%B1%D8%A7%D9%86-%D8%A8%D8%B1%D8%AA%D8%B1%DB%8C%D9%86-%D9%82%D8%AF%D8%B1%D8%AA-%D9%86%D8%A7%D9%88%DA%AF%D8%A7%D9%86-%D8%A8%D8%A7%D9%84%DA%AF%D8%B1%D8%AF%DB%8C-%D9%85%D9%86%D8%B7%D9%82%D9%87-%D9%88-%D9%BE%D9%86%D8%AC%D9%85%DB%8C%D9%86) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 30 |

## Local evaluation

File recognition used `fa`, beam 4 and no hints. Word error rate (WER) and character error rate (CER) are percentages. Both models used the same scoring rules. Scoring normalizes Arabic letter variants and digits, removes punctuation, treats half-spaces as word boundaries for WER and ignores spaces for CER. These scores use different sampling and normalization from the project's published table.

| Speech | Clips | Base WER | Adapted WER | Base CER | Adapted CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Spontaneous phone conversations](https://huggingface.co/datasets/shenasa/persian-colloquial-spontaneous-test/tree/434379cbe6c44e5cd5e66bd8a8704b0c580d41ba) | 40 | 14.630 | 13.817 | 5.558 | 5.014 |
| Pertsch free responses | 73 | 12.168 | 11.926 | 4.469 | 4.230 |
| Same responses, Opus 16 kbit/s | 73 | 13.215 | 12.490 | 5.043 | 4.732 |
| [PSRB](https://huggingface.co/datasets/PartAI/PSRB), informal subset | 159 | 19.862 | 19.352 | 8.414 | 8.105 |
| PSRB, regional subset | 80 | 35.026 | 34.787 | 15.892 | 15.865 |
| [Persian Accents](https://huggingface.co/datasets/MR3z4/persian-accents-benchmark), distinct recordings | 276 | 38.492 | 38.157 | 20.897 | 20.309 |
| [FLEURS fa_ir](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/fa_ir) | 871 | 7.055 | 7.609 | 2.315 | 2.621 |

The phone set from Akhavanpour and Mahdi ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) covers 37 speakers and a narrow range of topics. There were 951 word edits versus 1,007 over 6,883 reference words. PSRB subsets may overlap. The accent evaluation keeps the first label per distinct encoded recording. Development used separate Pertsch, Common Voice and FLEURS samples. Repeated evaluation on these benchmarks limits conclusions about new speakers.

Compared with the first-stage model, the second stage saved four phone edits and four free-response edits. It added 11 informal PSRB, 14 regional PSRB and 25 FLEURS edits. The paired 95% interval for the phone WER improvement over the first stage spans −0.10 to +0.24 percentage points. The model size is unchanged. Equal latency has not been established.
