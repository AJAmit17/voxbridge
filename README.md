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

## Stored voices

A model whose manifest declares `voice_cloning` (Maya 2 Native) can speak in a stored voice, and only in one: there is no way to hand it audio in a speech request. A voice is made from a sample of a speaker under a consent: a recording of that speaker reading a consent statement. The endpoints are OpenAI's, so the official client's `audio.voice_consents` and `audio.voices` work as they are:

```python
consent = client.audio.voice_consents.create(name="Asha", language="hi", recording=open("consent.wav", "rb"))
voice = client.audio.voices.create(name="Asha", consent=consent.id, audio_sample=open("sample.wav", "rb"),
                                   extra_body={"transcript": "What the sample says.", "language": "en"})
client.audio.speech.create(model="maya2-native", voice={"id": voice.id}, input="नमस्ते", extra_body={"language": "hi"})
```

VoxBridge keeps the consent recording as evidence; it does not check what it says or that it is the sample's speaker. Recordings live under `--data-dir` (by default `~/Library/Application Support/VoxBridge` on macOS, `~/.local/share/voxbridge` elsewhere), readable by your user only, with `audit.log` beside them: one line per consent and voice made or deleted and per synthesis in a stored voice, holding ids, model and time. Deleting a consent deletes every voice made under it, and refuses every request in those voices from then on, including one already waiting for the model; a synthesis already streaming finishes.

## The Lab

`lab/` is a small web dashboard for trying the models a running server serves, comparing them side by side, reading the registry, and viewing a benchmark report. It talks only to the public API, through its own server, so VoxBridge needs no cross-origin settings.

```sh
cargo run --release --features metal -- serve        # VoxBridge on 127.0.0.1:8000
cd lab && npm install && npm run build && npm start  # the Lab on http://localhost:3000
```

The Lab listens on loopback only, and its forwarding route answers only its own pages (a request from another site, or for a hostname other than the loopback one, is refused), so a web page open in the same browser cannot drive your models through it. To reach it from another machine on purpose, start it on that interface and name the address people will use: `LAB_ALLOWED_ORIGIN=http://lab.example.lan:3000 npx next start --hostname 0.0.0.0 --port 3000`.

`VOXBRIDGE_URL` points the Lab at another server. The Benchmark screen shows the newest `report.json` under `bench-runs/`, falling back to `python/bench/sample_report.json`; `LAB_REPORT` names a report instead. Checks: `npm run typecheck`, `npm run lint`, `npm test`, and `npm run test:e2e` (against a built-in fake server; set `LAB_REAL_VOXBRIDGE` to a running server's URL to test against it instead).

The architecture diagram is `docs/architecture.excalidraw`; open it at [excalidraw.com](https://excalidraw.com).

## License

Apache-2.0. The models VoxBridge runs belong to their authors and carry their own licenses.
