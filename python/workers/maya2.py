"""VoxBridge worker for Maya 2 on mlx-audio: one model, one process, loopback only.

The core starts it (see the command in models/maya2-native.toml) and talks to it over HTTP, as
protocol.py describes: a secret on standard input, the port reported on standard output, the
secret on every request.

- GET /health: 200 once the model is loaded and warmed up. The port opens only then.
- POST /v1/audio/speech: JSON `input`, `voice` or `reference`, `language` (default `en`),
  `response_format` (`pcm` only). Streams 24 kHz 16-bit mono PCM as it is generated; when the
  client goes away, generation stops before the next chunk. A stream that reaches the length
  limit below ends without its terminating chunk, so the core reports a failure rather than
  serving cut-off speech as complete.

  With `reference` (see protocol.py) it speaks in that voice instead of a named one: from the
  sample and its transcript when there is one (the port's `icl_spk` conditioning), otherwise from
  the sample's speaker embedding alone (`spk`). The sample is the request's own bytes, never a
  path: the port would open a string as a file.

It exits when its standard input reaches end of file (the core is gone) and on SIGTERM.

mlx-audio's own server is not used: it loads whatever model a request names, at no pinned
revision, has no health route that waits for the model, and does not exit with the core.
"""

import argparse
import os
import select
import socket
import sys
import time
from http.server import HTTPServer

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
import protocol
from huggingface_hub import hf_hub_download
from mlx_audio.codec.models.ecapa_tdnn.speaker import EcapaSpeakerEmbeddingExtractor
from mlx_audio.codec.models.mimi.mimi import Mimi, mimi_202407
from mlx_audio.tts.models.maya2.normalization import normalise_text
from mlx_audio.tts.utils import load

SAMPLE_RATE = 24_000
# Seconds of audio per streamed chunk; also how often a departed client is noticed.
STREAMING_INTERVAL = 0.32
# The longest speech one request may produce, in codec frames (12.5 a second), grows with the
# normalised text: mlx-audio's fixed default (1500 frames, 2 minutes) cut long input short.
# Hindi reads at about 1.8 frames a character (an 8-second sentence of 55 characters); 4 leaves
# room for slow voices and pauses, and the extra 10 s for very short input.
# Normalisation writes numbers and symbols out as words, so text can grow several times over (a
# run of digits sixfold). Normalised text longer than twice the gateway's 4096-character limit is
# refused, and no request gets more than the frames of 4096 normalised characters: 16,509 (22
# minutes). With a prompt of at most 8192 characters' tokens that stays inside the backbone's
# 32,768 positions.
# ponytail: memory grows by about 112 KB per frame of context (28 layers of 8 key-value heads of
# 128 bf16 values, twice), up to about 2 GB at that ceiling; the measured footprint is of a short
# sentence and the budget does not count the growth.
FRAMES_PER_CHARACTER = 4
EXTRA_FRAMES = 125
MAX_INPUT_CHARACTERS = 4096  # the gateway's limit
MAX_NORMALISED_CHARACTERS = 2 * MAX_INPUT_CHARACTERS
MAX_FRAMES = EXTRA_FRAMES + FRAMES_PER_CHARACTER * MAX_INPUT_CHARACTERS


class TooLong(ValueError):
    pass


def frame_budget(text: str, language: str) -> tuple[str, int]:
    """`text` normalised, and the most frames its speech may take. Raises `TooLong` if the
    normalised text is too long, and `ValueError` if it cannot be normalised."""
    text = normalise_text(text, language)
    if len(text) > MAX_NORMALISED_CHARACTERS:
        raise TooLong(
            f"normalised text has {len(text)} characters, over {MAX_NORMALISED_CHARACTERS}"
        )
    return text, min(MAX_FRAMES, EXTRA_FRAMES + FRAMES_PER_CHARACTER * len(text))


def log(message: str) -> None:
    try:
        print(message, file=sys.stderr, flush=True)
    except OSError:
        pass  # the core read our stderr, so it may be gone too


def load_model(args: argparse.Namespace):
    model = load(args.repository, revision=args.revision)
    if model.sample_rate != SAMPLE_RATE:
        raise SystemExit(f"model samples at {model.sample_rate} Hz, not {SAMPLE_RATE}")
    # The port downloads its codec from the latest revision on first use; load it pinned instead.
    path = hf_hub_download(
        args.codec, model.config.codec_filename, revision=args.codec_revision
    )
    codec = Mimi(mimi_202407(32))
    codec.load_pytorch_weights(path, strict=True)
    codec.eval()
    model._codec = codec
    # Likewise the speaker encoder cloning uses (39.7 MiB), which the port fetches unpinned.
    model._speaker_encoder = EcapaSpeakerEmbeddingExtractor.from_pretrained(
        args.speaker_encoder, revision=args.speaker_encoder_revision
    )
    # The first generation compiles kernels; do it before reporting ready, once with a named voice
    # and once in the voice it just produced, which runs the codec's encoder and the speaker
    # encoder.
    ready = [
        np.asarray(c.audio)
        for c in model.generate("Ready.", lang_code="en", stream=True)
    ]
    for _ in model.generate(
        "Ready.",
        lang_code="en",
        ref_audio=np.concatenate(ready),
        ref_text="Ready.",
        ref_lang="en",
        stream=True,
    ):
        pass
    return model


def client_gone(connection: socket.socket) -> bool:
    """True once the client has closed its side of the connection."""
    readable, _, _ = select.select([connection], [], [], 0)
    if not readable:
        return False
    try:
        return connection.recv(1, socket.MSG_PEEK) == b""
    except OSError:
        return True


class Handler(protocol.Handler):
    model = None  # set in main

    def get(self, path: str) -> None:
        if path == "/health":
            self.send_json(200, {"status": "ok"})
        else:
            self.error(404, "not found")

    def post(self, path: str, request: dict) -> None:
        if path != "/v1/audio/speech":
            return self.error(404, "not found")
        text, voice = request.get("input"), request.get("voice")
        language = request.get("language") or "en"
        if not isinstance(text, str):
            return self.error(400, "`input` must be text", code="invalid_input")
        if request.get("response_format", "pcm") != "pcm":
            return self.error(400, "only response_format pcm is supported")
        try:
            reference = protocol.reference(request)
        except ValueError as e:
            return self.error(400, str(e))
        if reference is None:
            speaker = {"voice": voice}
        elif voice is not None:
            return self.error(400, "`voice` and `reference` exclude each other")
        else:
            pcm, ref_text, ref_language = reference
            speaker = {
                "ref_audio": np.frombuffer(pcm, "<i2").astype(np.float32) / 32768,
                "ref_text": ref_text,
                "ref_lang": ref_language,
                "conditioning": "icl_spk" if ref_text else "spk",
            }
            voice = "a stored voice"

        started = time.monotonic()
        try:
            text, max_frames = frame_budget(text, language)
        except ValueError as e:
            log(f"refused input: {e}")
            code = "input_too_long" if isinstance(e, TooLong) else "invalid_input"
            return self.error(400, str(e), code=code)
        chunks = self.model.generate(
            text,
            **speaker,
            lang_code=language,
            stream=True,
            streaming_interval=STREAMING_INTERVAL,
            normalize=False,
            max_tokens=max_frames,
        )
        try:
            # Generation errors before the first chunk become a proper error response.
            try:
                first = next(chunks)
            except ValueError as e:
                log(f"refused input: {e}")
                code = (
                    "input_too_long" if "context length" in str(e) else "invalid_input"
                )
                return self.error(400, str(e), code=code)
            except StopIteration:
                return self.error(500, "no audio generated")
            self.start_stream("audio/pcm")
            sent = 0
            chunk = first
            while True:
                pcm = np.clip(np.asarray(chunk.audio) * 32768.0, -32768, 32767)
                data = pcm.astype("<i2").tobytes()
                self.write_chunk(data)
                sent += len(data) // 2
                if client_gone(self.connection):
                    log(
                        f"client went away after {sent / SAMPLE_RATE:.2f} s of audio; stopped"
                    )
                    return
                last, chunk = chunk, next(chunks, None)
                if chunk is None:
                    break
            if last.token_count >= max_frames:
                log(
                    f"stopped at the limit of {max_frames} frames ({sent / SAMPLE_RATE:.2f} s) "
                    f"for {len(text)} characters; ending the stream as failed"
                )
                return
            self.end_stream()
            elapsed = time.monotonic() - started
            log(
                f"spoke {len(text)} characters ({language}, {voice}): "
                f"{sent / SAMPLE_RATE:.2f} s of audio in {elapsed:.2f} s"
            )
        except OSError as e:
            # Gone, or stopped reading for longer than the write timeout.
            log(f"client went away ({e!r}); stopped")
        finally:
            chunks.close()

    def log_message(self, format: str, *args) -> None:
        log(format % args)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repository", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--codec", required=True, help="repository of the Mimi codec")
    p.add_argument("--codec-revision", required=True)
    p.add_argument(
        "--speaker-encoder",
        required=True,
        help="repository of the cloning speaker encoder",
    )
    p.add_argument("--speaker-encoder-revision", required=True)
    args = p.parse_args()

    secret = protocol.read_secret()
    protocol.exit_with_core(before_exit=lambda: log("core is gone; exiting"))
    started = time.monotonic()
    Handler.model = load_model(args)
    log(
        f"loaded {args.repository}@{args.revision} in {time.monotonic() - started:.1f} s"
    )
    # One request at a time, on the thread that loaded the model: MLX work stays on one thread.
    # ponytail: a local process that keeps opening idle connections can hold that thread for up
    # to the read timeout each time; it still gets nothing without the secret.
    protocol.serve(HTTPServer, Handler, secret)


if __name__ == "__main__":
    main()
