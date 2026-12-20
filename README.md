# VoxBridge

A voice runtime: open-weight speech models behind one OpenAI-compatible API.

VoxBridge runs existing speech-to-text, text-to-speech, and voice-activity-detection models locally and lets you switch between them by changing a model name. What Ollama is for language models, VoxBridge is for voice models. Its focus is Indian languages and speech that mixes them with English.

It is a Rust core that runs some models natively and supervises one process per model for the rest, on Apple Silicon and on Linux with NVIDIA GPUs.

**Status: early development. There is no usable release yet.**

## Development

```sh
git config core.hooksPath .githooks   # once per clone: format and lint on commit
cargo test
```

Python code (model workers and the benchmark tool) lives in `python/` and runs through `uv`.

The architecture diagram is `docs/architecture.excalidraw`; open it at [excalidraw.com](https://excalidraw.com).

## License

Apache-2.0. The models VoxBridge runs belong to their authors and carry their own licenses.
