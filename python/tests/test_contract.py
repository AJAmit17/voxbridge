"""Contract test: the official `openai` client against a running VoxBridge.

Starts the built `voxbridge serve` on a free loopback port and talks to it with only
`base_url` changed. Speech-to-text models to exercise come from `VOXBRIDGE_STT_MODELS`
(comma-separated, default `whisper-tiny`); cargo features for the build from
`VOXBRIDGE_FEATURES`, for example `metal`.

Fixture `fixtures/jfk.wav`: John F. Kennedy's 1961 inaugural address (public domain),
the `samples/jfk.wav` clip shipped by github.com/ggml-org/whisper.cpp.
"""

import io
import json
import os
import socket
import subprocess
import time
import tomllib
import urllib.error
import urllib.request
import wave
from collections.abc import Iterator
from pathlib import Path

import openai
import pytest

REPO = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures" / "jfk.wav"
EXPECTED_WORDS = ["ask not", "country"]
STT_MODELS = os.environ.get("VOXBRIDGE_STT_MODELS", "whisper-tiny").split(",")
STARTUP_TIMEOUT_S = 30


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.load(response)


@pytest.fixture(scope="session")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Base URL of a running server; the server is stopped even when tests fail."""
    features = os.environ.get("VOXBRIDGE_FEATURES", "")
    build = ["cargo", "build", "--bin", "voxbridge"]
    if features:
        build += ["--features", features]
    subprocess.run(build, cwd=REPO, check=True)

    port = free_port()
    log = tmp_path_factory.mktemp("server") / "voxbridge.log"
    with log.open("w") as log_file:
        process = subprocess.Popen(
            [REPO / "target/debug/voxbridge", "serve", "--bind", f"127.0.0.1:{port}"],
            cwd=REPO,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while True:
            if process.poll() is not None:
                pytest.fail(f"server exited at startup:\n{log.read_text()}")
            try:
                get_json(f"{base}/health")
                break
            except (urllib.error.URLError, ConnectionError):
                if time.monotonic() > deadline:
                    pytest.fail(
                        f"server not healthy after {STARTUP_TIMEOUT_S}s:\n{log.read_text()}"
                    )
                time.sleep(0.1)
        yield base
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@pytest.fixture(scope="session")
def client(server: str) -> openai.OpenAI:
    # The server takes no key; the client insists on one.
    return openai.OpenAI(base_url=f"{server}/v1", api_key="unused")


def contains_expected_words(text: str) -> bool:
    lowered = text.lower()
    return all(word in lowered for word in EXPECTED_WORDS)


@pytest.mark.parametrize("model", STT_MODELS)
def test_transcribe_json(client: openai.OpenAI, model: str) -> None:
    with FIXTURE.open("rb") as f:
        result = client.audio.transcriptions.create(model=model, file=f)
    assert contains_expected_words(result.text), result.text


@pytest.mark.parametrize("model", STT_MODELS)
def test_transcribe_text(client: openai.OpenAI, model: str) -> None:
    with FIXTURE.open("rb") as f:
        result = client.audio.transcriptions.create(
            model=model, file=f, response_format="text"
        )
    assert isinstance(result, str)
    assert contains_expected_words(result), result


@pytest.mark.parametrize("model", STT_MODELS)
def test_transcribe_verbose_json(client: openai.OpenAI, model: str) -> None:
    with FIXTURE.open("rb") as f:
        result = client.audio.transcriptions.create(
            model=model, file=f, response_format="verbose_json", language="en"
        )
    assert result.task == "transcribe"
    assert result.language == "en"
    assert result.duration == pytest.approx(11.0, abs=0.1)
    assert contains_expected_words(result.text), result.text
    assert result.segments
    for segment in result.segments:
        assert 0 <= segment.start <= segment.end <= result.duration + 0.5
    assert " ".join(s.text for s in result.segments).split() == result.text.split()


def test_unknown_model_is_404(client: openai.OpenAI) -> None:
    with FIXTURE.open("rb") as f, pytest.raises(openai.NotFoundError):
        client.audio.transcriptions.create(model="no-such-model", file=f)


def wav_16k_mono(n_samples: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes(b"\0\0" * n_samples)
    return buffer.getvalue()


@pytest.mark.parametrize("n_samples", [0, 1])
def test_too_short_audio_is_400(client: openai.OpenAI, n_samples: int) -> None:
    # A 500 would make the client retry; too-short audio is the client's mistake.
    with pytest.raises(openai.BadRequestError):
        client.audio.transcriptions.create(
            model=STT_MODELS[0], file=("short.wav", wav_16k_mono(n_samples))
        )


def test_models_lists_every_manifest(server: str) -> None:
    manifests = {
        tomllib.loads(p.read_text())["id"] for p in (REPO / "models").glob("*.toml")
    }
    listed = get_json(f"{server}/v1/audio/models")["data"]
    assert {m["id"] for m in listed} == manifests
    assert all(m["available"] for m in listed if m["id"] in STT_MODELS)
    for model in listed:
        assert set(model) >= {
            "id",
            "tasks",
            "languages",
            "capabilities",
            "license",
            "class",
            "limits",
            "backends",
            "available",
            "loaded",
        }
