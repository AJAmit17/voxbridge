# Third-party notices

VoxBridge is licensed under Apache-2.0. It builds on the work below.

## Native libraries linked into the core

- **whisper.cpp** — MIT License, Copyright (c) 2023-2024 The ggml authors. Linked through the `whisper-rs` crate (Unlicense).
- **ONNX Runtime** — MIT License, Copyright (c) Microsoft Corporation. Linked through the `ort` crate (MIT OR Apache-2.0).

Licenses of the other Rust crates are recorded in each crate's metadata; `cargo metadata` lists them.

## Python packages used by workers

- **mlx-audio** — MIT License.

## Models

VoxBridge downloads model weights from their publishers at run time and does not redistribute them. Each model's code license and weight license are recorded in its manifest. Components bundled inside a model that carry their own terms are listed here as models are added.
