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
