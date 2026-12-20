"""VoxBridge worker for Maya 2 on mlx-audio: one model, one process, loopback only.

The core starts it (see the command in models/maya2-native.toml) and talks to it over HTTP:

- GET /health: 200 once the model is loaded and warmed up. The port opens only then.
- POST /v1/audio/speech: JSON `input`, `voice`, `language` (default `en`),
  `response_format` (`pcm` only). Streams 24 kHz 16-bit mono PCM as it is generated; when the
  client goes away, generation stops before the next chunk.

It exits when its standard input reaches end of file (the core is gone) and on SIGTERM.

mlx-audio's own server is not used: it loads whatever model a request names, at no pinned
revision, has no health route that waits for the model, and does not exit with the core.
"""

import argparse
import json
import os
import select
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
from huggingface_hub import hf_hub_download
from mlx_audio.codec.models.mimi.mimi import Mimi, mimi_202407
from mlx_audio.tts.utils import load

SAMPLE_RATE = 24_000
# Seconds of audio per streamed chunk; also how often a departed client is noticed.
STREAMING_INTERVAL = 0.32
MAX_BODY_BYTES = 64 * 1024


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def exit_with_core() -> None:
    """Exit once the core closes our standard input, including when it was killed."""
    while sys.stdin.buffer.read(4096):
        pass
    try:
        log("core is gone; exiting")
    except OSError:
        pass  # the core read our stderr, so it may be closed too
    os._exit(0)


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
    # The first generation compiles kernels; do it before reporting healthy.
    for _ in model.generate("Ready.", lang_code="en", stream=True):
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


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    model = None  # set in main

    def send_json(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def error(self, status: int, message: str) -> None:
        self.send_json(status, {"error": {"message": message}})

    def do_GET(self) -> None:
        if self.path == "/health":
            self.send_json(200, {"status": "ok"})
        else:
            self.error(404, "not found")

    def do_POST(self) -> None:
        if self.path != "/v1/audio/speech":
            return self.error(404, "not found")
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            return self.error(413, "request body too large")
        try:
            request = json.loads(self.rfile.read(length))
            text = request["input"]
            voice = request.get("voice")
            language = request.get("language") or "en"
        except (ValueError, KeyError, TypeError) as e:
            return self.error(400, f"bad request: {e!r}")
        if request.get("response_format", "pcm") != "pcm":
            return self.error(400, "only response_format pcm is supported")

        started = time.monotonic()
        chunks = self.model.generate(
            text,
            voice=voice,
            lang_code=language,
            stream=True,
            streaming_interval=STREAMING_INTERVAL,
        )
        try:
            # Generation errors before the first chunk become a proper error response.
            try:
                first = next(chunks)
            except ValueError as e:
                return self.error(400, str(e))
            except StopIteration:
                return self.error(500, "no audio generated")
            self.send_response(200)
            self.send_header("Content-Type", "audio/pcm")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            sent = 0
            chunk = first
            while True:
                pcm = np.clip(np.asarray(chunk.audio) * 32768.0, -32768, 32767)
                data = pcm.astype("<i2").tobytes()
                self.wfile.write(b"%x\r\n%b\r\n" % (len(data), data))
                self.wfile.flush()
                sent += len(data) // 2
                if client_gone(self.connection):
                    log(
                        f"client went away after {sent / SAMPLE_RATE:.2f} s of audio; stopped"
                    )
                    return
                chunk = next(chunks, None)
                if chunk is None:
                    break
            # Without this terminator the client sees a truncated, failed response.
            self.wfile.write(b"0\r\n\r\n")
            elapsed = time.monotonic() - started
            log(
                f"spoke {len(text)} characters ({language}, {voice}): "
                f"{sent / SAMPLE_RATE:.2f} s of audio in {elapsed:.2f} s"
            )
        except (BrokenPipeError, ConnectionResetError):
            log("client went away; stopped")
        finally:
            chunks.close()

    def log_message(self, format: str, *args) -> None:
        log(format % args)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--repository", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--codec", required=True, help="repository of the Mimi codec")
    p.add_argument("--codec-revision", required=True)
    args = p.parse_args()

    threading.Thread(target=exit_with_core, daemon=True).start()
    started = time.monotonic()
    Handler.model = load_model(args)
    log(
        f"loaded {args.repository}@{args.revision} in {time.monotonic() - started:.1f} s"
    )
    # One request at a time, on the thread that loaded the model: MLX work stays on one thread.
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
