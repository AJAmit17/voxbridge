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

### Linux

The core builds and passes its tests on Linux on 64-bit ARM, CPU only. This is checked in a Debian 13 container (`Dockerfile`, stage `dev`) on Docker Desktop on an Apple Silicon Mac:

```sh
tools/linux-check.sh   # format, clippy, cargo test, ruff, pytest
VOXBRIDGE_STT_MODELS=whisper-tiny,whisper-large-v3-turbo tools/linux-check.sh
```

x86-64 and NVIDIA GPUs have not been checked yet.

The server image runs `voxbridge serve` with the repository's manifests, listening on port 8000. The server has no authentication, so these commands publish it on this machine's loopback only; publishing it more widely is the operator's deliberate choice. Weights download into the `/data` volume at first use:

```sh
docker build -t voxbridge .
docker run --rm -p 127.0.0.1:8000:8000 -v voxbridge-data:/data voxbridge
curl -F model=whisper-tiny -F file=@python/tests/fixtures/jfk.wav \
  http://localhost:8000/v1/audio/transcriptions
```

On Linux the server serves `whisper-tiny`, `whisper-large-v3-turbo` and, opted in, `indic-conformer-600m`. That last model is gated: accept its terms on Hugging Face, then pass your token with `-e HF_TOKEN`. Docker copies the token from your environment, so it never appears on the command line:

```sh
docker run --rm -p 127.0.0.1:8000:8000 -v voxbridge-data:/data -e HF_TOKEN voxbridge \
  serve --bind 0.0.0.0:8000 --models /opt/voxbridge/models --experimental indic-conformer-600m
```

The image starts the server under `tini`. If you run the binary as process 1 yourself, use `docker run --init`. Otherwise no process reaps the processes a worker leaves behind: they pile up as zombies, and each model unload waits its full five-second grace period for them.

The architecture diagram is `docs/architecture.excalidraw`; open it at [excalidraw.com](https://excalidraw.com).

## License

Apache-2.0. The models VoxBridge runs belong to their authors and carry their own licenses.
