# Third-party notices

VoxBridge is licensed under Apache-2.0. It builds on the work below.

## Native libraries linked into the core

- **whisper.cpp** — MIT License, Copyright (c) 2023-2024 The ggml authors. Linked through the `whisper-rs` crate (Unlicense).
- **ONNX Runtime** — MIT License, Copyright (c) Microsoft Corporation. Linked through the `ort` crate (MIT OR Apache-2.0).

Licenses of the other Rust crates are recorded in each crate's metadata; `cargo metadata` lists them.

## Python packages used by workers

- **mlx-audio** — MIT License.
- **parler-tts** — Apache License 2.0, Copyright The HuggingFace Team (github.com/huggingface/parler-tts, commit `d108732cd57788ec86bc857d99a6cabd66663d68`).
- **Transformers** — Apache License 2.0, Copyright The HuggingFace Team.
- **PyTorch** — BSD-3-Clause, with bundled components under the licenses its package metadata lists (Apache-2.0, BSD-2-Clause, BSL-1.0, ISC, MIT, Zlib).
- **descript-audio-codec** and **descript-audiotools** — MIT License, Copyright (c) 2023-present, Descript. parler-tts imports them; the codec that decodes Indic Parler-TTS's audio is Transformers' implementation.

## Models

VoxBridge downloads model weights from their publishers at run time and does not redistribute them. Each model's code license and weight license are recorded in its manifest. Components bundled inside a model that carry their own terms are listed here as models are added.

### Maya 2 Native (`maya2-native`)

Maya 2 Native by Maya Research, Apache-2.0 (code and weights). To speak, it decodes audio with Kyutai's Mimi codec:

- **Mimi codec weights** — CC-BY-4.0, by Kyutai (https://huggingface.co/kyutai/mimi). The worker loads the file `tokenizer-e351c8d8-checkpoint125.safetensors` from `kyutai/moshiko-pytorch-bf16` at revision `2bfc9ae6e89079a5cc7ed2a68436010d91a3d289`, unmodified. License: https://creativecommons.org/licenses/by/4.0/
- **SpeechBrain ECAPA-TDNN speaker encoder** — Apache License 2.0: an MLX export (`aufklarer/SpeechBrain-ECAPA-VoxCeleb-20M-MLX`, revision `e749e6e08557f4a3ceb6ce3bf6f0b79efe592a77`, its LICENSE file) of SpeechBrain's `speechbrain/spkrec-ecapa-voxceleb`. The worker loads its `model.safetensors`, unmodified, to speak in a stored voice.

### IndicConformer 600M multilingual (`indic-conformer-600m`)

IndicConformer 600M multilingual by AI4Bharat, MIT (code and weights; the Hugging Face card's text and metadata, as the repository has no LICENSE file), gated on Hugging Face. VoxBridge loads the encoder and CTC decoder graphs, the encoder's external weight files, `vocab.json` and `language_masks.json` from `ai4bharat/indic-conformer-600m-multilingual` at revision `2a77d305038dfc502fd9464e7d028b90381976cb`, unmodified. Its audio front end is a Rust reimplementation of the repository's `assets/preprocessor.ts`. No file it loads carries terms of its own; the card points to AI4Bharat's IndicVoices repository for the tokenizers behind `vocab.json`.

### Indic Parler-TTS (`indic-parler-tts`)

Indic Parler-TTS by AI4Bharat and Hugging Face, Apache-2.0 (weights: the Hugging Face card's text and metadata; code: the parler-tts library above), gated on Hugging Face. VoxBridge loads its checkpoint and prompt tokenizer from `ai4bharat/indic-parler-tts` at revision `660bc53c64ae83150613264111708a0465211237`, unmodified. Two components carry terms of their own:

- **DAC 44 kHz codec weights** — MIT License, Copyright (c) 2023-present, Descript (github.com/descriptinc/descript-audio-codec: "Weights are released as part of this repo under MIT license"). They are inside the checkpoint above, which decodes its audio with them.
- **Flan-T5 tokenizer** — Apache License 2.0, by Google (card metadata of `google/flan-t5-large`). The worker loads only its tokenizer files from `google/flan-t5-large` at revision `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a`, unmodified, to read voice descriptions; the text encoder's weights are in the checkpoint.

### Silero VAD (`silero-vad`)

Silero VAD by the Silero Team, MIT License, Copyright (c) 2020-present Silero Team (the LICENSE file of github.com/snakers4/silero-vad; a badge in its README says CC BY-NC, and the LICENSE file governs). Live sessions load `onnx/model.onnx` from `onnx-community/silero-vad` at revision `e71cae966052b992a7eca6b17738916ce0eca4ec`, unmodified: ONNX Community's copy of the Silero VAD v5 graph, under the same LICENSE file.
