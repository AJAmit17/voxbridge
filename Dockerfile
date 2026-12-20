# VoxBridge on Linux, CPU only.
#
#   dev:    the toolchain to build and test the core and run the Python checks
#           (tools/linux-check.sh runs them in it).
#   server: `voxbridge serve` and the model manifests, nothing else.
#
#   docker build -t voxbridge .
#   docker run --rm -p 127.0.0.1:8000:8000 -v voxbridge-data:/data voxbridge
#
# The server has no authentication: publish it on loopback, as above; publishing it more widely
# is the operator's deliberate choice. It binds 0.0.0.0 inside the container so the port can be
# published at all.

FROM rust:1.100.1-trixie@sha256:d8efef4176c256ac3b3a94cb964ce570e37906df5a818b4e8a0993a886b5932f AS dev
# cmake and a C++ compiler build whisper.cpp; clang's library is what bindgen parses its header
# with; ffmpeg decodes uploads and encodes speech; ps and python3 are what the tests call.
RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake clang libclang-dev ffmpeg procps python3 \
    && rm -rf /var/lib/apt/lists/* \
    && rustup component add rustfmt clippy
COPY --from=ghcr.io/astral-sh/uv:0.11.23@sha256:d0a0a753ab981624b49c97abc98821c1c09f4ca69d1ef5cee69c501be3d88479 /uv /uvx /usr/local/bin/

FROM dev AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src src
# ponytail: whisper.cpp is built for the build machine's CPU (GGML_NATIVE, its default); an image
# meant to run on other machines needs GGML_NATIVE=OFF in this step's environment.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked --bin voxbridge \
    && cp target/release/voxbridge /usr/local/bin/voxbridge

FROM debian:trixie-slim@sha256:353279db7fe205451ab3aaf24621c31ce51c344b72fc8a1e9e8003dc03833747 AS server
# tini is process 1: it reaps worker processes whose parent has gone, which the server does not.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates ffmpeg tini \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --create-home --home-dir /data voxbridge
COPY --from=build /usr/local/bin/voxbridge /usr/local/bin/voxbridge
COPY models /opt/voxbridge/models
USER voxbridge
# Weights download here at first use, at the revision each manifest pins.
ENV HF_HOME=/data/huggingface
VOLUME /data
EXPOSE 8000
ENTRYPOINT ["tini", "--", "voxbridge"]
CMD ["serve", "--bind", "0.0.0.0:8000", "--models", "/opt/voxbridge/models"]
