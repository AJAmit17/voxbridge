#!/bin/sh
# Build and test VoxBridge on Linux, in a container of the Dockerfile's `dev` stage, the same
# checks as on macOS: format, clippy with warnings denied, cargo test, and from python/ ruff
# and pytest (the contract test included).
#
# The container gets the repository's tracked and untracked-but-not-ignored files, as a clean
# checkout plus your changes would have them; it never sees target/ or python/.venv, and writes
# nothing back. Build caches live in named volumes, so a second run is fast:
#   voxbridge-linux-cargo  the cargo registry
#   voxbridge-linux-target the build directory, kept small: no incremental state, line tables
#                          only for debug information
#   voxbridge-linux-cache  uv's cache and Python, ONNX Runtime's download, Hugging Face's cache
#
# Environment:
#   VOXBRIDGE_STT_MODELS  models the contract test transcribes with (default whisper-tiny)
#   VOXBRIDGE_LIVE_TIMEOUT_SCALE
#                         how many times longer than on a Mac a live session may take before
#                         the contract test gives up on it (default 4: the container's CPUs
#                         alone run whisper-large-v3-turbo several times slower than Metal)
#   VOXBRIDGE_HF_CACHE    a Hugging Face hub cache directory on this machine to read weights
#                         from, mounted read-only, instead of downloading into the volume
#   HF_TOKEN              passed through for gated models; never printed
set -eu
cd "$(dirname "$0")/.."

docker build --target dev --tag voxbridge-dev .

set -- --rm --interactive --init \
    --volume voxbridge-linux-cargo:/usr/local/cargo/registry \
    --volume voxbridge-linux-target:/work/target \
    --volume voxbridge-linux-cache:/root/.cache \
    --env UV_PYTHON_INSTALL_DIR=/root/.cache/uv-python \
    --env UV_LINK_MODE=copy \
    --env CARGO_INCREMENTAL=0 \
    --env CARGO_PROFILE_DEV_DEBUG=line-tables-only \
    --env VOXBRIDGE_STT_MODELS="${VOXBRIDGE_STT_MODELS:-whisper-tiny}" \
    --env VOXBRIDGE_LIVE_TIMEOUT_SCALE="${VOXBRIDGE_LIVE_TIMEOUT_SCALE:-4}"
if [ -n "${VOXBRIDGE_HF_CACHE:-}" ]; then
    set -- "$@" --volume "$VOXBRIDGE_HF_CACHE:/root/.cache/huggingface/hub:ro"
fi
if [ -n "${HF_TOKEN:-}" ]; then
    set -- "$@" --env HF_TOKEN # the value comes from this environment, not the command line
fi

git ls-files -z --cached --others --exclude-standard \
    | COPYFILE_DISABLE=1 tar --null --files-from - --create --file - \
    | docker run "$@" voxbridge-dev sh -euc '
        mkdir -p /work && tar --extract --touch --warning=no-unknown-keyword --file - --directory /work && cd /work
        cargo fmt --check
        cargo clippy --all-targets -- -D warnings
        cargo test
        cd python
        uv run ruff check .
        uv run ruff format --check .
        uv run pytest -rs
    '
