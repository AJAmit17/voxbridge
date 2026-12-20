"""Contract test: the official `openai` client against a running VoxBridge.

Starts the built `voxbridge serve` on a free loopback port and talks to it with only
`base_url` changed. Speech-to-text models to exercise come from `VOXBRIDGE_STT_MODELS`
(comma-separated, default `whisper-tiny`); text-to-speech models from `VOXBRIDGE_TTS_MODELS`
(comma-separated, default none: each starts a worker and loads the model); cargo features for
the build from `VOXBRIDGE_FEATURES`, for example `metal`. Speech is always also exercised
against `standin`, a second server whose only model is the stand-in worker
(`workers/standin.py`, a tone with no model behind it).

Experimental models among them are opted in with `--experimental`; the others stay unavailable.

Fixture `fixtures/jfk.wav`: John F. Kennedy's 1961 inaugural address (public domain),
the `samples/jfk.wav` clip shipped by github.com/ggml-org/whisper.cpp. Fixture
`fixtures/hindi.wav`, for models without English: synthetic speech made with Maya 2 Native
(maya-research/maya2-native, Apache-2.0) from "नमस्ते, आज मौसम बहुत अच्छा है। मैं सोच रहा था
कि शाम को पार्क में टहलने चलें और उसके बाद साथ में चाय पिएँ।", resampled to 16 kHz mono.
Fixtures `fixtures/thoma_sample.wav` and `fixtures/thoma_consent.wav`, the sample and consent
statement a stored voice is made from: synthetic speech made with Indic Parler-TTS
(ai4bharat/indic-parler-tts, Apache-2.0) in its preset voice "Thoma", from `THOMA_SAMPLE_TEXT`
and `THOMA_CONSENT_TEXT` below, resampled to 16 kHz mono; `mary_sample.wav` and
`mary_consent.wav` likewise, in the preset voice "Mary", from `MARY_SAMPLE_TEXT` and
`THOMA_CONSENT_TEXT`. No person's voice is cloned.
"""

import array
import base64
import http.client
import io
import json
import math
import os
import platform
import random
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import wave
from collections.abc import Iterator
from pathlib import Path

import openai
import pytest

REPO = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
# Per language: the clip, words its transcript must contain, and its length in seconds.
CLIPS = {
    "en": (FIXTURES / "jfk.wav", ["ask not", "country"], 11.0),
    "hi": (FIXTURES / "hindi.wav", ["नमस्ते", "मौसम"], 8.0),
}
STT_MODELS = os.environ.get("VOXBRIDGE_STT_MODELS", "whisper-tiny").split(",")
TTS_MODELS = [m for m in os.environ.get("VOXBRIDGE_TTS_MODELS", "").split(",") if m]
SPEECH_SAMPLE_RATE = 24_000
# A text-to-speech model the validation tests name; none of them gets far enough to start it.
TTS_MODEL = "maya2-native"
STARTUP_TIMEOUT_S = 30


def manifest(model: str) -> dict:
    return tomllib.loads((REPO / "models" / f"{model}.toml").read_text())


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.load(response)


@pytest.fixture(scope="session")
def binary() -> Path:
    features = os.environ.get("VOXBRIDGE_FEATURES", "")
    build = ["cargo", "build", "--bin", "voxbridge"]
    if features:
        build += ["--features", features]
    subprocess.run(build, cwd=REPO, check=True)
    return REPO / "target/debug/voxbridge"


@pytest.fixture(scope="session")
def server(binary: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Base URL of a running server for the repository's models."""
    yield from serve(binary, REPO / "models", tmp_path_factory)


STANDIN = "standin"


@pytest.fixture(scope="session")
def standin_server(
    binary: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[str]:
    """Base URL of a running server whose one model is the stand-in worker, speaking for 2 s."""
    yield from serve(binary, standin_models(tmp_path_factory), tmp_path_factory)


def standin_models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A models directory whose one speech model is the stand-in worker, which writes its process
    ids and its child's to `standin.pids` beside the directory; and Silero, which the voice store
    checks recordings with."""
    models = tmp_path_factory.mktemp("standin") / "models"
    models.mkdir()
    (models / "silero-vad.toml").write_bytes(
        (REPO / "models/silero-vad.toml").read_bytes()
    )
    here = {
        ("darwin", "arm64"): "macos-arm64",
        ("linux", "x86_64"): "linux-x86_64",
        ("linux", "aarch64"): "linux-arm64",
    }[(sys.platform, platform.machine())]
    command = [
        "python3",
        str(REPO / "python/workers/standin.py"),
        "--pid-file",
        str(models.parent / "standin.pids"),
        "--seconds",
        "2",
    ]
    (models / f"{STANDIN}.toml").write_text(
        f"""
        id = "{STANDIN}"
        repository = "test/standin"
        revision = "0000000000000000000000000000000000000000"
        class = "default"
        tasks = ["tts"]
        languages = ["en"]
        voices = ["Tone", "fail", "reject"]
        license = {{ code = "MIT", weights = "MIT", gated = false }}
        capabilities = {{ voice_cloning = "native" }}

        [[backends]]
        platform = "{here}"
        runtime = "worker"
        command = {json.dumps(command)}
        measured = {{ footprint_mb = 10 }}
        """
    )
    return models


def serve(
    binary: Path, models: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[str]:
    """Run `binary` on `models`, with a data directory of its own, until the session ends, even
    when tests fail."""
    port = free_port()
    log = tmp_path_factory.mktemp("server") / "voxbridge.log"
    data = tmp_path_factory.mktemp("data")
    opt_in = [
        arg
        for model in STT_MODELS + TTS_MODELS
        if (models / f"{model}.toml").exists()
        and manifest(model)["class"] == "experimental"
        for arg in ("--experimental", model)
    ]
    with log.open("w") as log_file:
        process = subprocess.Popen(
            [binary, "serve", "--bind", f"127.0.0.1:{port}", "--models", models]
            + ["--data-dir", data]
            + opt_in,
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


@pytest.fixture(scope="session")
def standin_client(standin_server: str) -> openai.OpenAI:
    return openai.OpenAI(base_url=f"{standin_server}/v1", api_key="unused")


def speech_client(request: pytest.FixtureRequest, model: str) -> openai.OpenAI:
    return request.getfixturevalue("standin_client" if model == STANDIN else "client")


def clip_language(model: str) -> str:
    """The language of the clip to send `model`: English if it lists it, else Hindi."""
    return next(lang for lang in CLIPS if lang in manifest(model)["languages"])


def detects_language(model: str) -> bool:
    return "language_detection" in manifest(model).get("capabilities", {})


def language_argument(model: str) -> dict:
    """`language`, for a model that cannot detect it; nothing for one that can."""
    return {} if detects_language(model) else {"language": clip_language(model)}


def contains_expected_words(model: str, text: str) -> bool:
    lowered = text.lower()
    return all(word in lowered for word in CLIPS[clip_language(model)][1])


@pytest.mark.parametrize("model", STT_MODELS)
def test_transcribe_json(client: openai.OpenAI, model: str) -> None:
    with CLIPS[clip_language(model)][0].open("rb") as f:
        result = client.audio.transcriptions.create(
            model=model, file=f, **language_argument(model)
        )
    assert contains_expected_words(model, result.text), result.text


@pytest.mark.parametrize("model", STT_MODELS)
def test_transcribe_text(client: openai.OpenAI, model: str) -> None:
    with CLIPS[clip_language(model)][0].open("rb") as f:
        result = client.audio.transcriptions.create(
            model=model, file=f, response_format="text", **language_argument(model)
        )
    assert isinstance(result, str)
    assert contains_expected_words(model, result), result


@pytest.mark.parametrize("model", STT_MODELS)
def test_transcribe_verbose_json(client: openai.OpenAI, model: str) -> None:
    language = clip_language(model)
    path, _, seconds = CLIPS[language]
    with path.open("rb") as f:
        result = client.audio.transcriptions.create(
            model=model, file=f, response_format="verbose_json", language=language
        )
    assert result.task == "transcribe"
    assert result.language == language
    assert result.duration == pytest.approx(seconds, abs=0.1)
    assert contains_expected_words(model, result.text), result.text
    if "segment_timestamps" not in manifest(model).get("capabilities", {}):
        assert not result.segments
        return
    assert result.segments
    for segment in result.segments:
        assert 0 <= segment.start <= segment.end <= result.duration + 0.5
    assert " ".join(s.text for s in result.segments).split() == result.text.split()


@pytest.mark.parametrize(
    "model", [m for m in STT_MODELS if not detects_language(m)] or [None]
)
def test_missing_language_is_400_when_the_model_cannot_detect_it(
    client: openai.OpenAI, model: str | None
) -> None:
    if model is None:
        pytest.skip("every model under test detects the language")
    with (
        CLIPS[clip_language(model)][0].open("rb") as f,
        pytest.raises(openai.BadRequestError, match="language"),
    ):
        client.audio.transcriptions.create(model=model, file=f)


@pytest.mark.parametrize(
    "model",
    [m for m in STT_MODELS if manifest(m).get("max_audio_seconds")] or [None],
)
def test_audio_over_the_models_limit_is_transcribed_in_pieces(
    client: openai.OpenAI, model: str | None
) -> None:
    # Until long audio was cut at pauses, this was refused with 400.
    if model is None:
        pytest.skip("no model under test has an audio limit")
    language = clip_language(model)
    path, words, clip_seconds = CLIPS[language]
    copies = math.ceil(manifest(model)["max_audio_seconds"] / clip_seconds) + 2
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16_000, 1, 2)
        clip = w.readframes(w.getnframes())
    # The clip again and again with a second of silence after each.
    pcm = (clip + b"\0\0" * 16_000) * copies
    raw = client.audio.transcriptions.with_raw_response.create(
        model=model,
        file=("long.wav", wav_16k_mono(pcm=pcm)),
        response_format="verbose_json",
        language=language,
    )
    # Cutting it needs a voice activity detector, loaded for this request: loading, not work.
    assert int(raw.headers["voxbridge-load-ms"]) >= 1
    result = raw.parse()
    assert result.duration == pytest.approx(len(pcm) / 32_000, abs=0.1)
    assert result.duration > manifest(model)["max_audio_seconds"]
    with path.open("rb") as f:
        once = client.audio.transcriptions.create(
            model=model, file=f, language=language
        )
    for word in words:
        expected = once.text.lower().count(word) * copies
        assert result.text.lower().count(word) == expected, result.text
    # Each piece is a segment, in order, within the audio; the text is theirs joined.
    assert len(result.segments) >= copies
    for before, after in zip(result.segments, result.segments[1:], strict=False):
        assert before.end <= after.start
    assert 0 <= result.segments[0].start
    assert result.segments[-1].end <= result.duration
    assert " ".join(s.text for s in result.segments) == result.text

    # Silence over the limit has nothing to transcribe.
    seconds = manifest(model)["max_audio_seconds"] + 1
    silent = client.audio.transcriptions.create(
        model=model,
        file=("silent.wav", wav_16k_mono(int(seconds * 16_000))),
        language=language,
    )
    assert silent.text == ""


def test_experimental_models_not_opted_in_are_unavailable_and_400(
    client: openai.OpenAI, server: str
) -> None:
    listed = {m["id"]: m for m in get_json(f"{server}/v1/audio/models")["data"]}
    left_out = [
        m
        for m, entry in listed.items()
        if entry["class"] == "experimental" and m not in STT_MODELS + TTS_MODELS
    ]
    for model in left_out:
        assert not listed[model]["available"]
        assert f"--experimental {model}" in listed[model]["unavailable_reason"]
    for model in [m for m in left_out if "stt" in listed[m]["tasks"]]:
        with (
            CLIPS["en"][0].open("rb") as f,
            pytest.raises(openai.BadRequestError, match="--experimental"),
        ):
            client.audio.transcriptions.create(
                model=model, file=f, language=listed[model]["languages"][0]
            )
        assert not listed[model]["loaded"]


def test_unknown_model_is_404(client: openai.OpenAI) -> None:
    with CLIPS["en"][0].open("rb") as f, pytest.raises(openai.NotFoundError):
        client.audio.transcriptions.create(model="no-such-model", file=f)


def wav_16k_mono(n_samples: int = 0, pcm: bytes | None = None) -> bytes:
    """A WAV file of `pcm`, 16-bit samples, or else of `n_samples` of silence."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes(b"\0\0" * n_samples if pcm is None else pcm)
    return buffer.getvalue()


@pytest.mark.parametrize("n_samples", [0, 1])
def test_too_short_audio_is_400(client: openai.OpenAI, n_samples: int) -> None:
    # A 500 would make the client retry; too-short audio is the client's mistake.
    with pytest.raises(openai.BadRequestError, match="shorter"):
        client.audio.transcriptions.create(
            model=STT_MODELS[0],
            file=("short.wav", wav_16k_mono(n_samples)),
            **language_argument(STT_MODELS[0]),
        )


def test_voices_lists_each_models_voices(server: str) -> None:
    voices = get_json(f"{server}/v1/audio/voices?model={TTS_MODEL}")["data"]
    assert [v["id"] for v in voices] == manifest(TTS_MODEL)["voices"]
    assert {v["model"] for v in voices} == {TTS_MODEL}
    every = get_json(f"{server}/v1/audio/voices")["data"]
    assert len(every) >= len(voices)
    with pytest.raises(urllib.error.HTTPError) as e:
        get_json(f"{server}/v1/audio/voices?model=no-such-model")
    assert e.value.code == 404


@pytest.mark.parametrize(
    "change",
    [
        {"input": ""},
        {"input": "x" * 4097},
        {"voice": "alloy"},
        {"model": STT_MODELS[0]},
        {"speed": 1.5},
        {"response_format": "ogg"},
        {"stream_format": "chunks"},
        {"extra_body": {"language": "fr"}},
        {"instructions": "speak slowly"},
    ],
    ids=lambda change: next(iter(change)),
)
def test_bad_speech_request_is_400_and_starts_nothing(
    client: openai.OpenAI, server: str, change: dict
) -> None:
    request = {
        "model": TTS_MODEL,
        "voice": manifest(TTS_MODEL)["voices"][0],
        "input": "Hello.",
    }
    with pytest.raises(openai.BadRequestError):
        client.audio.speech.create(**(request | change))
    if TTS_MODEL not in TTS_MODELS:
        listed = get_json(f"{server}/v1/audio/models")["data"]
        assert not next(m for m in listed if m["id"] == TTS_MODEL)["loaded"]


def test_unknown_speech_model_is_404(client: openai.OpenAI) -> None:
    with pytest.raises(openai.NotFoundError):
        client.audio.speech.create(model="no-such-model", voice="Ahana", input="Hi.")


SENTENCES = {
    "hi": "नमस्ते, आज मौसम बहुत अच्छा है। चलिए बाहर घूमने चलते हैं।",
    "en": "The weather is lovely today, so let us go for a walk.",
}


def speech_request(model: str) -> dict:
    """The model's first voice, speaking Hindi if it can, else English."""
    m = (
        manifest(model)
        if model != STANDIN
        else {"languages": ["en"], "voices": ["Tone"]}
    )
    language = next(lang for lang in SENTENCES if lang in m["languages"])
    return {
        "model": model,
        "voice": m["voices"][0],
        "input": SENTENCES[language],
        "extra_body": {"language": language},
    }


def decode(audio: bytes) -> bytes:
    """Any encoded audio as 24 kHz 16-bit mono PCM, through ffmpeg."""
    return subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", "pipe:0"]
        + ["-f", "s16le", "-ac", "1", "-ar", str(SPEECH_SAMPLE_RATE), "pipe:1"],
        input=audio,
        capture_output=True,
        check=True,
    ).stdout


SPEAKERS = [STANDIN, *TTS_MODELS]


def check_speech(pcm: bytes, rate: int = SPEECH_SAMPLE_RATE) -> float:
    """Seconds of 16-bit mono audio at `rate` in `pcm`, which must be speech-like, not silence."""
    samples = array.array("h", pcm[: len(pcm) // 2 * 2])
    seconds = len(samples) / rate
    # Each sentence takes a few seconds to say.
    assert 1.5 < seconds < 15, seconds
    rms = math.sqrt(sum(s * s for s in samples) / len(samples)) / 32768
    assert rms > 0.01, f"near silence: rms {rms}"
    return seconds


@pytest.mark.parametrize("model", SPEAKERS)
def test_speech_is_mp3_by_default(request: pytest.FixtureRequest, model: str) -> None:
    response = speech_client(request, model).audio.speech.create(
        **speech_request(model)
    )
    assert response.response.headers["content-type"] == "audio/mpeg"
    audio = response.content
    # An ID3 tag or an MPEG audio frame.
    assert audio[:3] == b"ID3" or (audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0)
    check_speech(decode(audio))


@pytest.mark.parametrize(
    "response_format, content_type, magic",
    [
        ("opus", "audio/opus", b"OggS"),
        ("aac", "audio/aac", b"\xff"),
        ("flac", "audio/flac", b"fLaC"),
    ],
)
def test_speech_encoded_formats(
    standin_client: openai.OpenAI, response_format: str, content_type: str, magic: bytes
) -> None:
    response = standin_client.audio.speech.create(
        **speech_request(STANDIN), response_format=response_format
    )
    assert response.response.headers["content-type"] == content_type
    assert response.content.startswith(magic)
    check_speech(decode(response.content))


@pytest.mark.parametrize("model", SPEAKERS)
def test_speech_server_sent_events(request: pytest.FixtureRequest, model: str) -> None:
    """The form LiveKit asks for: `speech.audio.delta` events of base64 audio, then
    `speech.audio.done` (shapes from OpenAI's published OpenAPI description)."""
    client = speech_client(request, model)
    events = []
    with client.audio.speech.with_streaming_response.create(
        **speech_request(model), response_format="pcm", stream_format="sse"
    ) as response:
        assert response.headers["content-type"] == "text/event-stream"
        for line in response.iter_lines():
            if line:
                assert line.startswith("data: "), line
                events.append(json.loads(line.removeprefix("data: ")))
    *deltas, done = events
    assert done["type"] == "speech.audio.done"
    assert set(done["usage"]) == {"input_tokens", "output_tokens", "total_tokens"}
    assert deltas and all(d["type"] == "speech.audio.delta" for d in deltas)
    check_speech(b"".join(base64.b64decode(d["audio"]) for d in deltas))


def test_a_worker_rejection_is_400_with_a_fixed_message(
    standin_client: openai.OpenAI,
) -> None:
    # The stand-in refuses voice `reject` with a message naming a path.
    with pytest.raises(openai.BadRequestError) as e:
        standin_client.audio.speech.create(
            **(speech_request(STANDIN) | {"voice": "reject"})
        )
    assert e.value.body["message"] == "the model could not read `input`"
    assert "secret" not in str(e.value)


def model_rate(model: str) -> int:
    """The rate a model speaks at, which `wav` declares; `pcm` is always 24 kHz."""
    if model == STANDIN:
        return SPEECH_SAMPLE_RATE
    return manifest(model).get("sample_rate", SPEECH_SAMPLE_RATE)


@pytest.mark.parametrize("model", STT_MODELS)
def test_transcription_says_how_long_loading_took(
    client: openai.OpenAI, model: str
) -> None:
    loads = []
    for _ in range(2):
        with CLIPS[clip_language(model)][0].open("rb") as f:
            raw = client.audio.transcriptions.with_raw_response.create(
                model=model, file=f, **language_argument(model)
            )
        loads.append(int(raw.headers["voxbridge-load-ms"]))
        assert contains_expected_words(model, raw.parse().text)
    # The first may have loaded the model; the second found it in memory.
    assert loads[0] >= 0 and loads[1] < 50, loads


@pytest.mark.parametrize("stream_format", ["audio", "sse"])
def test_pcm_speech_states_its_rate_and_channels(
    standin_client: openai.OpenAI, stream_format: str
) -> None:
    with standin_client.audio.speech.with_streaming_response.create(
        **speech_request(STANDIN), response_format="pcm", stream_format=stream_format
    ) as response:
        assert response.headers["voxbridge-sample-rate"] == str(SPEECH_SAMPLE_RATE)
        assert response.headers["voxbridge-channels"] == "1"
        assert int(response.headers["voxbridge-load-ms"]) >= 0
        response.read()
    # Formats that describe themselves carry no such headers.
    with standin_client.audio.speech.with_streaming_response.create(
        **speech_request(STANDIN), response_format="wav"
    ) as response:
        assert "voxbridge-sample-rate" not in response.headers
        response.read()


@pytest.mark.parametrize("model", SPEAKERS)
def test_speech_wav(request: pytest.FixtureRequest, model: str) -> None:
    client = speech_client(request, model)
    audio = client.audio.speech.create(
        **speech_request(model), response_format="wav"
    ).content
    assert audio[:4] == b"RIFF" and audio[8:12] == b"WAVE"
    channels, rate = (
        int.from_bytes(audio[22:24], "little"),
        int.from_bytes(audio[24:28], "little"),
    )
    assert (channels, rate) == (1, model_rate(model))
    check_speech(audio[44:], rate)


INSTRUCTED = [
    m for m in TTS_MODELS if "instructions" in manifest(m).get("capabilities", {})
]


@pytest.mark.parametrize("model", INSTRUCTED or [None])
def test_instructions_change_the_delivery(
    client: openai.OpenAI, model: str | None
) -> None:
    """Asked to speak slowly, the model takes longer than asked to speak fast. Speech is sampled,
    so each is said twice and the totals compared."""
    if model is None:
        pytest.skip("no model under test takes instructions")
    pace = {
        "slow": "Speaks extremely slowly, pausing for a long time after every word, with very "
        "clear audio.",
        "fast": "Speaks extremely fast, rushing through the words, with very clear audio.",
    }
    seconds = {}
    for name, instructions in pace.items():
        seconds[name] = 0.0
        for _ in range(2):
            audio = client.audio.speech.create(
                **speech_request(model),
                instructions=instructions,
                response_format="wav",
            ).content
            seconds[name] += check_speech(audio[44:], model_rate(model))
    assert seconds["slow"] > seconds["fast"], seconds


@pytest.mark.parametrize("model", INSTRUCTED or [None])
def test_instructions_over_the_limit_are_400(
    client: openai.OpenAI, model: str | None
) -> None:
    if model is None:
        pytest.skip("no model under test takes instructions")
    with pytest.raises(openai.BadRequestError, match="instructions"):
        client.audio.speech.create(**speech_request(model), instructions="x" * 1001)


@pytest.mark.parametrize("model", SPEAKERS)
def test_speech_streams_pcm_as_it_is_generated(
    request: pytest.FixtureRequest, model: str
) -> None:
    client = speech_client(request, model)
    started = time.monotonic()
    arrivals, pcm = [], b""
    with client.audio.speech.with_streaming_response.create(
        **speech_request(model), response_format="pcm"
    ) as response:
        for chunk in response.iter_bytes():
            arrivals.append(time.monotonic() - started)
            pcm += chunk
    seconds = check_speech(pcm)
    # Audio arrived in pieces, the first well before the last: streamed, not buffered.
    assert len(arrivals) > 2, arrivals
    assert arrivals[0] < arrivals[-1] / 2, (arrivals[0], arrivals[-1], seconds)


@pytest.mark.parametrize("model", TTS_MODELS)
def test_worker_exits_when_the_core_dies(model: str) -> None:
    """However the core ends, even by SIGKILL, the worker's pipes to it close; it must exit."""
    m = manifest(model)
    backend = next(b for b in m["backends"] if b["runtime"] == "worker")
    fields = {"repository": m["repository"], "revision": m["revision"]}
    for r in m.get("requires", []):
        fields |= {
            f"{r['name']}.repository": r["repository"],
            f"{r['name']}.revision": r["revision"],
        }
    command = []
    for arg in backend["command"]:
        for name, value in fields.items():
            arg = arg.replace("{" + name + "}", value)
        command.append(arg)
    worker = subprocess.Popen(
        command,
        cwd=REPO,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        # The launch protocol: a secret in, then the port out once the model is loaded.
        secret = secrets.token_hex(32)
        worker.stdin.write(f"{secret}\n".encode())
        worker.stdin.flush()
        line = b""
        while not line.startswith(b"voxbridge-worker-port "):
            line = worker.stdout.readline()
            assert line, "worker exited while starting"
        port = int(line.split()[1])
        health = urllib.request.Request(
            f"http://127.0.0.1:{port}/health",
            headers={"Authorization": f"Bearer {secret}"},
        )
        with urllib.request.urlopen(health, timeout=5) as response:
            assert response.status == 200
        for pipe in (worker.stdin, worker.stdout):
            pipe.close()
        worker.wait(timeout=10)
        # Its whole process group, including what `uv run` started, is gone too.
        deadline = time.monotonic() + 5
        while True:
            try:
                os.killpg(worker.pid, 0)
            except ProcessLookupError:
                break
            assert time.monotonic() < deadline, "a process of the worker outlived it"
            time.sleep(0.1)
    finally:
        try:
            os.killpg(worker.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_a_worker_exits_when_the_server_is_killed(
    binary: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """The guarantee above for the stand-in, started by a real server that is then killed with
    SIGKILL, so it cannot end the worker itself."""
    models = standin_models(tmp_path_factory)
    server = serve(binary, models, tmp_path_factory)
    base = next(server)
    try:
        openai.OpenAI(base_url=f"{base}/v1", api_key="unused").audio.speech.create(
            **speech_request(STANDIN), response_format="pcm"
        )
        worker, child = map(int, (models.parent / "standin.pids").read_text().split())
        ps = ["ps", "-o", "ppid=", "-p", str(worker)]
        core = int(subprocess.run(ps, capture_output=True, check=True).stdout)
        assert core not in (1, os.getpid())
        os.kill(core, signal.SIGKILL)
        deadline = time.monotonic() + 5
        while any(exists(pid) for pid in (worker, child)):
            assert time.monotonic() < deadline, "the worker outlived the server"
            time.sleep(0.1)
    finally:
        server.close()


def exists(pid: int) -> bool:
    """Whether `pid` is running or not yet reaped."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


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
            "voices",
            "requires",
            "backends",
            "max_audio_seconds",
            "available",
            "unavailable_reason",
            "loaded",
            "repository",
            "revision",
            "requires_language",
        }
    # Weights a model needs from other repositories are listed with their own license.
    maya = next(m for m in listed if m["id"] == TTS_MODEL)
    assert maya["requires"] == manifest(TTS_MODEL)["requires"]


def test_models_state_pins_measurements_and_what_a_request_needs(server: str) -> None:
    """What a client would otherwise read from manifest files: the pinned weights, each
    backend's measured numbers, whether `language` is required, the longest audio taken."""
    for model in get_json(f"{server}/v1/audio/models")["data"]:
        m = manifest(model["id"])
        assert (model["repository"], model["revision"]) == (
            m["repository"],
            m["revision"],
        )
        assert [b["measured"] for b in model["backends"]] == [
            b.get("measured") for b in m["backends"]
        ]
        stt = "stt" in m["tasks"]
        detects = "language_detection" in m.get("capabilities", {})
        assert model["requires_language"] == (stt and not detects)
        if stt:
            assert model["max_audio_seconds"] == min(
                m.get("max_audio_seconds", 1800), 1800
            )
        else:
            assert model["max_audio_seconds"] is None


def test_models_state_the_server_limits(
    standin_client: openai.OpenAI, standin_server: str
) -> None:
    limits = get_json(f"{standin_server}/v1/audio/models")["server_limits"]
    assert limits == {
        "max_upload_bytes": 25 * 1024 * 1024,
        "min_audio_seconds": 0.1,
        "max_audio_seconds": 1800,
        "max_speech_input_chars": 4096,
        "max_speech_body_bytes": 64 * 1024,
        "max_instructions_chars": 1000,
        "max_recording_bytes": 10 * 1024 * 1024,
        "min_consent_seconds": 1.0,
        "max_consent_seconds": 60.0,
        "min_voice_sample_seconds": 3.0,
        "max_voice_sample_seconds": 30.0,
        "max_consents": 100,
        "max_voices": 100,
        "max_voice_name_chars": 256,
        "max_voice_transcript_chars": 1000,
    }
    # The stated limit is the one held to, on a model this platform serves (the upload limit is
    # held in test_a_refused_upload_is_answered_readably).
    with pytest.raises(openai.BadRequestError, match="4096"):
        too_long = "x" * (limits["max_speech_input_chars"] + 1)
        standin_client.audio.speech.create(
            **(speech_request(STANDIN) | {"input": too_long})
        )
    with pytest.raises(openai.BadRequestError, match="recording"):
        standin_client.audio.voice_consents.create(
            name="x",
            language="en",
            recording=("c.wav", no_one("tone", limits["min_consent_seconds"] / 2)),
        )


def raw_post(base: str, path: str, body: bytes, headers: dict) -> tuple[int, dict]:
    """POST `body` as Python's `http.client` does: all of it before reading the answer."""
    url = urllib.parse.urlsplit(base)
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=60)
    try:
        conn.request("POST", path, body, headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


@pytest.mark.parametrize(
    "origin, size, status",
    [("http://evil.test", 20 * 1024 * 1024, 403), (None, 30 * 1024 * 1024, 413)],
    ids=["refused-page", "oversized"],
)
def test_a_refused_upload_is_answered_readably(
    server: str, origin: str | None, size: int, status: int
) -> None:
    """Refused before or while the upload is read, the client still reads the answer rather
    than a broken pipe."""
    boundary = "x"
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n'
        f"{STT_MODELS[0]}\r\n--{boundary}\r\nContent-Disposition: form-data; "
        'name="file"; filename="big.wav"\r\n\r\n'
    ).encode() + bytes(size)
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if origin:
        headers["Origin"] = origin
    got, answer = raw_post(server, "/v1/audio/transcriptions", body, headers)
    assert got == status, answer
    assert "message" in answer["error"]


@pytest.mark.parametrize(
    "path, field",
    [
        ("/v1/audio/voice_consents", "recording"),
        ("/v1/audio/voices", "audio_sample"),
    ],
)
@pytest.mark.parametrize(
    "origin, size, status",
    [("http://evil.test", 5 * 1024 * 1024, 403), (None, 15 * 1024 * 1024, 413)],
    ids=["refused-page", "oversized"],
)
def test_a_refused_recording_is_answered_readably_and_not_kept(
    standin_server: str,
    path: str,
    field: str,
    origin: str | None,
    size: int,
    status: int,
) -> None:
    """The consent and voice uploads behind the same guard and drain as transcription."""
    consents = get_json(f"{standin_server}/v1/audio/voice_consents?limit=100")["data"]
    voices = get_json(f"{standin_server}/v1/audio/voices")["data"]
    boundary = "x"
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="name"\r\n\r\nx\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\nen\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; '
        'filename="big.wav"\r\n\r\n'
    ).encode() + bytes(size)
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if origin:
        headers["Origin"] = origin
    got, answer = raw_post(standin_server, path, body, headers)
    assert got == status, answer
    assert "message" in answer["error"]
    assert (
        get_json(f"{standin_server}/v1/audio/voice_consents?limit=100")["data"]
        == consents
    )
    assert get_json(f"{standin_server}/v1/audio/voices")["data"] == voices


# Live sessions: WS /v1/realtime, through the official client's realtime support, which speaks the
# transcription form of the protocol when connected with `intent=transcription`.

# Scaled by VOXBRIDGE_LIVE_TIMEOUT_SCALE where the machine is slower: tools/linux-check.sh sets it
# for its container, whose four virtual CPUs run whisper-large-v3-turbo well under real time.
LIVE_TIMEOUT_S = 120 * float(os.environ.get("VOXBRIDGE_LIVE_TIMEOUT_SCALE", "1"))
# 50 ms of 24 kHz 16-bit audio: what LiveKit sends in each append.
LIVE_CHUNK_BYTES = 2400
# Words each live transcript must contain. Turn detection cuts the JFK clip at its pauses, and
# whisper-tiny hears the one-second utterance "ask not" alone as "as not", so the English check
# uses words from longer utterances.
LIVE_WORDS = {"en": ["fellow americans", "your country"], "hi": CLIPS["hi"][1]}


def pcm_24k(path: Path) -> bytes:
    """A 16 kHz 16-bit mono WAV as the protocol's input: 24 kHz 16-bit mono PCM."""
    with wave.open(str(path)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16_000, 1, 2)
        samples = array.array("h", w.readframes(w.getnframes()))
    out = array.array("h")
    last = len(samples) - 1
    for i in range(len(samples) * 3 // 2):
        j, frac = divmod(i * 2, 3)
        a, b = samples[j], samples[min(j + 1, last)]
        out.append(round(a + (b - a) * frac / 3))
    return out.tobytes()


def live_session(
    client: openai.OpenAI, transcription: dict, audio: bytes
) -> list[dict]:
    """Every event of a session that streams `audio` with server turn detection, then ends as
    LiveKit ends a stream: a commit with an id, then a clear, then the outstanding results."""
    events = []
    with client.realtime.connect(extra_query={"intent": "transcription"}) as connection:
        # A hung server fails the test instead of hanging it.
        watchdog = threading.Timer(LIVE_TIMEOUT_S, connection.close)
        watchdog.start()
        try:
            events.append(connection.recv().to_dict())
            session = {
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24_000},
                        "transcription": transcription,
                        "turn_detection": {"type": "server_vad"},
                    }
                },
            }
            connection.session.update(session=session)
            for start in range(0, len(audio), LIVE_CHUNK_BYTES):
                chunk = audio[start : start + LIVE_CHUNK_BYTES]
                connection.input_audio_buffer.append(
                    audio=base64.b64encode(chunk).decode()
                )
            connection.input_audio_buffer.commit(event_id="final")
            connection.input_audio_buffer.clear()
            committed, finished, cleared = 0, 0, False
            for event in connection:
                event = event.to_dict()
                events.append(event)
                kind = event["type"]
                committed += kind == "input_audio_buffer.committed"
                finished += kind.startswith(
                    "conversation.item.input_audio_transcription."
                ) and kind.endswith((".completed", ".failed"))
                cleared |= kind == "input_audio_buffer.cleared"
                if cleared and finished == committed:
                    break
        finally:
            watchdog.cancel()
    return events


@pytest.mark.parametrize("model", STT_MODELS)
def test_live_transcription(client: openai.OpenAI, model: str) -> None:
    language = clip_language(model)
    # A second of silence after the clip ends its last utterance.
    audio = pcm_24k(CLIPS[language][0]) + bytes(2 * 24_000)
    events = live_session(client, {"model": model, "language": language}, audio)
    kinds = [e["type"] for e in events]
    assert kinds[:2] == ["session.created", "session.updated"], kinds
    updated = events[1]["session"]["audio"]["input"]
    assert updated["transcription"]["model"] == model
    assert updated["turn_detection"]["type"] == "server_vad"

    # Each utterance: started, stopped, committed, then its transcript, in that order.
    items = [
        e["item_id"] for e in events if e["type"] == "input_audio_buffer.committed"
    ]
    assert items, kinds
    for item in items:
        order = [
            e["type"].rsplit(".", 1)[-1] for e in events if e.get("item_id") == item
        ]
        assert order == [
            "speech_started",
            "speech_stopped",
            "committed",
            "delta",
            "completed",
        ], (item, order)
    completed = {
        e["item_id"]: e
        for e in events
        if e["type"] == "conversation.item.input_audio_transcription.completed"
    }
    for e in completed.values():
        assert e["usage"]["type"] == "duration" and e["usage"]["seconds"] > 0
    text = " ".join(completed[item]["transcript"] for item in items).lower()
    assert all(word in text for word in LIVE_WORDS[language]), text

    # The final commit found nothing left: server turn detection had committed it all.
    errors = [e["error"] for e in events if e["type"] == "error"]
    assert [(e["code"], e["event_id"]) for e in errors] == [
        ("input_audio_buffer_commit_empty", "final")
    ], errors
    assert "input_audio_buffer.cleared" in kinds


def test_live_session_refusals(client: openai.OpenAI) -> None:
    with client.realtime.connect(extra_query={"intent": "transcription"}) as connection:
        watchdog = threading.Timer(LIVE_TIMEOUT_S, connection.close)
        watchdog.start()
        try:
            assert connection.recv().type == "session.created"
            connection.session.update(
                session={
                    "type": "transcription",
                    "audio": {"input": {"transcription": {"model": "no-such-model"}}},
                },
                event_id="bad-model",
            )
            error = connection.recv()
            assert error.type == "error"
            assert (error.error.code, error.error.event_id) == (
                "model_not_found",
                "bad-model",
            )
            # VoxBridge has no language model to answer with.
            connection.response.create(event_id="respond")
            error = connection.recv()
            assert error.type == "error"
            assert error.error.event_id == "respond"
            assert "language model" in error.error.message
            # The session is still open.
            connection.input_audio_buffer.clear()
            assert connection.recv().type == "input_audio_buffer.cleared"
        finally:
            watchdog.cancel()


# Stored voices: consents and voices through the client's own `voice_consents` and `voices`.

THOMA_SAMPLE_TEXT = (
    "Every morning I walk to the market near the river, buy fresh vegetables, and talk with the "
    "old man who sells mangoes."
)
THOMA_CONSENT_TEXT = "I am the owner of this voice, and I consent to it being used to create a synthetic voice."


MARY_SAMPLE_TEXT = (
    "The library opens at nine, so I usually arrive a little early and read the newspaper on "
    "the steps outside."
)
THOMA_CONSENT = ("consent.wav", (FIXTURES / "thoma_consent.wav").read_bytes())
THOMA_SAMPLE = ("sample.wav", (FIXTURES / "thoma_sample.wav").read_bytes())


def wav16k(samples: list[float]) -> bytes:
    """`samples` (-1 to 1) as 16 kHz 16-bit mono WAV."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes(array.array("h", (int(32767 * s) for s in samples)).tobytes())
    return buffer.getvalue()


def no_one(kind: str, seconds: float) -> bytes:
    """`seconds` of a recording with no one speaking in it."""
    n = int(seconds * 16_000)
    noise = random.Random(7)
    return wav16k(
        {
            "tone": [0.25 * math.sin(2 * math.pi * 220 * i / 16_000) for i in range(n)],
            "chord": [
                0.12
                * sum(math.sin(2 * math.pi * f * i / 16_000) for f in (220, 277, 330))
                for i in range(n)
            ],
            "noise": [noise.uniform(-0.3, 0.3) for _ in range(n)],
            "hiss": [noise.uniform(-0.005, 0.005) for _ in range(n)],
            "silence": [0.0] * n,
        }[kind]
    )


@pytest.mark.parametrize("kind", ["tone", "chord", "noise", "hiss", "silence"])
def test_a_recording_with_no_one_speaking_is_never_kept(
    standin_client: openai.OpenAI, standin_server: str, kind: str
) -> None:
    """Silero, as live sessions load it, must find speech in a consent and in a sample."""
    consents = standin_client.audio.voice_consents
    before = {c.id for c in consents.list()}
    refusal = "is silent" if kind == "silence" else "seconds of speech"
    with pytest.raises(openai.BadRequestError, match=refusal):
        consents.create(name="x", language="en", recording=("c.wav", no_one(kind, 6)))
    consent = consents.create(name="x", language="en", recording=THOMA_CONSENT)
    try:
        with pytest.raises(openai.BadRequestError, match=refusal):
            standin_client.audio.voices.create(
                name="x", consent=consent.id, audio_sample=("s.wav", no_one(kind, 6))
            )
        voices = get_json(f"{standin_server}/v1/audio/voices?model={STANDIN}")["data"]
        assert not [v for v in voices if v["object"] == "audio.voice"]
    finally:
        consents.delete(consent.id)
    assert {c.id for c in consents.list()} == before


def test_voice_consents_through_the_client(standin_client: openai.OpenAI) -> None:
    consents = standin_client.audio.voice_consents
    made = [
        consents.create(name=f"Speaker {i}", language="en-IN", recording=THOMA_CONSENT)
        for i in range(3)
    ]
    first = made[0]
    assert first.object == "audio.voice_consent"
    assert first.id.startswith("cons_") and first.language == "en-IN"
    assert consents.retrieve(first.id) == first
    # The client follows the cursor through every page.
    listed = [c.id for c in consents.list(limit=1)]
    assert set(listed) >= {c.id for c in made}
    assert consents.update(first.id, name="Renamed").name == "Renamed"
    for consent in made:
        deleted = consents.delete(consent.id)
        assert (deleted.id, deleted.deleted) == (consent.id, True)
    with pytest.raises(openai.NotFoundError):
        consents.retrieve(first.id)
    with pytest.raises(openai.BadRequestError, match="decode"):
        consents.create(name="x", language="en", recording=("c.wav", b"not audio"))


def test_a_stored_voice_through_the_client(
    standin_client: openai.OpenAI, standin_server: str
) -> None:
    consent = standin_client.audio.voice_consents.create(
        name="Speaker", language="en", recording=THOMA_CONSENT
    )
    voice = standin_client.audio.voices.create(
        name="Speaker",
        consent=consent.id,
        audio_sample=THOMA_SAMPLE,
        extra_body={"transcript": THOMA_SAMPLE_TEXT, "language": "en"},
    )
    assert (voice.object, voice.type, voice.name) == (
        "audio.voice",
        "audio_sample",
        "Speaker",
    )
    assert voice.id.startswith("voice_")
    listed = get_json(f"{standin_server}/v1/audio/voices?model={STANDIN}")["data"]
    assert {"id": voice.id, "object": "audio.voice"}.items() <= listed[-1].items()

    pcm = standin_client.audio.speech.create(
        **(speech_request(STANDIN) | {"voice": {"id": voice.id}}), response_format="pcm"
    ).content
    check_speech(pcm)

    assert standin_client.audio.voices.delete(voice.id).deleted
    with pytest.raises(openai.NotFoundError):
        standin_client.audio.speech.create(
            **(speech_request(STANDIN) | {"voice": {"id": voice.id}})
        )
    standin_client.audio.voice_consents.delete(consent.id)


def test_cloning_needs_a_stored_voice_and_its_consent(
    standin_client: openai.OpenAI,
) -> None:
    with pytest.raises(openai.NotFoundError):
        standin_client.audio.speech.create(
            **(speech_request(STANDIN) | {"voice": {"id": "voice_" + "0" * 32}})
        )
    with pytest.raises(openai.BadRequestError, match="consent"):
        standin_client.audio.voices.create(
            name="x", consent="cons_" + "0" * 32, audio_sample=THOMA_SAMPLE
        )
    # Voices from a description are not something VoxBridge makes.
    with pytest.raises(openai.BadRequestError, match="type"):
        standin_client.audio.voices.create(
            name="x", type="prompt", prompt="A warm, calm narrator."
        )
    # Audio sent beside a speech request is not a voice: the stand-in speaks its tone.
    request = speech_request(STANDIN)
    reference = {"audio": base64.b64encode(bytes(4800)).decode()}
    request["extra_body"] |= {"reference": reference, "ref_audio": reference["audio"]}
    pcm = standin_client.audio.speech.create(**request, response_format="pcm").content
    check_speech(pcm)


CLONERS = [
    m for m in TTS_MODELS if "voice_cloning" in manifest(m).get("capabilities", {})
]


@pytest.mark.parametrize("model", CLONERS or [None])
def test_a_model_speaks_another_language_in_a_stored_voice(
    client: openai.OpenAI, model: str | None
) -> None:
    """The real model: a voice made from an English sample and its consent speaks Hindi."""
    if model is None:
        pytest.skip("no model under test clones voices")
    consent = client.audio.voice_consents.create(
        name="Thoma",
        language="en",
        recording=(FIXTURES / "thoma_consent.wav").open("rb"),
    )
    voice = client.audio.voices.create(
        name="Thoma",
        consent=consent.id,
        audio_sample=(FIXTURES / "thoma_sample.wav").open("rb"),
        extra_body={"transcript": THOMA_SAMPLE_TEXT, "language": "en"},
    )
    try:
        audio = client.audio.speech.create(
            model=model,
            voice={"id": voice.id},
            input=SENTENCES["hi"],
            response_format="wav",
            extra_body={"language": "hi"},
        ).content
        assert audio[:4] == b"RIFF"
        check_speech(audio[44:], model_rate(model))
    finally:
        client.audio.voice_consents.delete(consent.id)
    with pytest.raises(openai.NotFoundError):
        client.audio.speech.create(
            model=model, voice={"id": voice.id}, input=SENTENCES["hi"]
        )


def pitch(pcm: bytes) -> float:
    """Median fundamental frequency, in Hz, of the voiced parts of 24 kHz 16-bit mono `pcm`: by
    autocorrelation over 40 ms frames, 60 to 400 Hz."""
    import numpy as np

    x = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float64) / 32768
    rate = SPEECH_SAMPLE_RATE
    n, lo, hi = int(0.04 * rate), rate // 400, rate // 60
    loud = 0.5 * np.sqrt(np.mean(x**2))
    found = []
    for i in range(0, len(x) - n, n // 2):
        frame = x[i : i + n] - x[i : i + n].mean()
        if np.sqrt(np.mean(frame**2)) < loud:
            continue
        ac = np.correlate(frame, frame, "full")[n - 1 :]
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] > 0.5 * ac[0]:
            found.append(rate / lag)
    assert len(found) > 20, "too little voiced speech to measure"
    return float(np.median(found))


@pytest.mark.parametrize("model", CLONERS or [None])
def test_a_stored_voice_is_its_speakers_own(
    client: openai.OpenAI, model: str | None
) -> None:
    """Fails if the model speaks in any voice but the sample's: a lower and a higher speaker
    (Thoma's sample about 157 Hz, Mary's about 235 Hz), each made with and without a
    transcript (without is what OpenAI's client sends), must stay apart in Hindi."""
    if model is None:
        pytest.skip("no model under test clones voices")
    heard = {}
    for speaker, text in [("thoma", THOMA_SAMPLE_TEXT), ("mary", MARY_SAMPLE_TEXT)]:
        consent = client.audio.voice_consents.create(
            name=speaker,
            language="en",
            recording=(FIXTURES / f"{speaker}_consent.wav").open("rb"),
        )
        try:
            for transcript in (True, False):
                voice = client.audio.voices.create(
                    name=speaker,
                    consent=consent.id,
                    audio_sample=(FIXTURES / f"{speaker}_sample.wav").open("rb"),
                    extra_body={"transcript": text, "language": "en"}
                    if transcript
                    else None,
                )
                pcm = client.audio.speech.create(
                    model=model,
                    voice={"id": voice.id},
                    input=SENTENCES["hi"],
                    response_format="pcm",
                    extra_body={"language": "hi"},
                ).content
                check_speech(pcm)
                heard[speaker, transcript] = pitch(pcm)
        finally:
            client.audio.voice_consents.delete(consent.id)
    print(f"median pitch, Hz: {heard}")
    for transcript in (True, False):
        assert heard["mary", transcript] > 1.2 * heard["thoma", transcript], heard
