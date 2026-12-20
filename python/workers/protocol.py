"""The worker side of the core's launch protocol, standard library only.

- The core writes one line to the worker's standard input, a secret, and then nothing more:
  end of file means the core is gone, however it ended, and the worker exits.
- Once its model is ready, the worker listens on a loopback port the system chooses and
  reports it as one line on standard output: `voxbridge-worker-port <port>`. No port is ever
  named on a command line, so no other process can bind it first.
- Every request, the health check included, carries `Authorization: Bearer <secret>`; anything
  else gets 401. The secret never appears on a command line or in the environment.
- A request the worker refuses because of its input is a 400 whose `error.code` is one of
  `REJECTIONS`. The core relays that code's fixed message, never the worker's own text.
- A speech request may carry `reference`, a stored voice to speak in, sent only to a model whose
  manifest declares `voice_cloning`, and only after the core has checked the voice's consent:
  `{"audio": base64 of 16-bit mono PCM at 24 kHz, "text": ..., "language": ...}`. The audio is
  in the request itself; a worker never reads the core's store and never opens a path it is sent.
"""

import base64
import binascii
import hmac
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler

PORT_REPORT = "voxbridge-worker-port"

# Codes a worker may give a 400 that is the client's mistake. src/adapter.rs keeps the same list.
REJECTIONS = ("invalid_input", "input_too_long")

# An idle connection, or a peer that sends its request slowly, is dropped after this long, so it
# cannot hold a single-threaded worker.
READ_TIMEOUT_S = 10
# A peer that stops reading the audio is dropped after this long. The core gives up on a stalled
# client after 30 s and closes its connection, which ends a blocked write sooner.
WRITE_TIMEOUT_S = 60
# A speech request with a reference carries up to 30 s of 24 kHz 16-bit audio: 1.9 MB as base64.
MAX_BODY_BYTES = 4 * 1024 * 1024
REFERENCE_RATE = 24_000
REFERENCE_SECONDS = (0.1, 30.0)


class BadReference(ValueError):
    """A `reference` not of the shape the core sends."""


def reference(request: dict) -> tuple[bytes, str | None, str | None] | None:
    """The request's `reference`: its PCM, transcript and language; `None` without one. Raises
    `BadReference` for one that is not exactly the shape above."""
    given = request.get("reference")
    if given is None:
        return None
    if not isinstance(given, dict) or set(given) - {"audio", "text", "language"}:
        raise BadReference(
            "`reference` must be an object of `audio`, `text` and `language`"
        )
    audio, text, language = given.get("audio"), given.get("text"), given.get("language")
    if not isinstance(audio, str):
        raise BadReference("`reference.audio` must be base64 PCM")
    try:
        pcm = base64.b64decode(audio, validate=True)
    except binascii.Error as e:
        raise BadReference("`reference.audio` must be base64 PCM") from e
    seconds = len(pcm) / 2 / REFERENCE_RATE
    if len(pcm) % 2 or not REFERENCE_SECONDS[0] <= seconds <= REFERENCE_SECONDS[1]:
        raise BadReference(f"`reference.audio` is {seconds:.2f} s of 16-bit PCM")
    if not all(v is None or isinstance(v, str) for v in (text, language)):
        raise BadReference("`reference.text` and `reference.language` must be text")
    if (text is None) != (language is None):
        raise BadReference("`reference.text` and `reference.language` come together")
    return pcm, text, language


def read_secret() -> bytes:
    """The secret the core wrote on standard input. Call before anything else reads it."""
    secret = sys.stdin.buffer.readline().strip()
    if not secret:
        raise SystemExit("no secret on standard input: workers are started by the core")
    return secret


def exit_with_core(before_exit=None) -> None:
    """Exit once the core closes our standard input, including when it was killed."""

    def watch() -> None:
        while sys.stdin.buffer.read(4096):
            pass
        if before_exit is not None:
            before_exit()
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def serve(server_class, handler, secret: bytes) -> None:
    """Listen on a port of the system's choosing, report it to the core, and serve."""
    handler.secret = secret
    server = server_class(("127.0.0.1", 0), handler)
    print(f"{PORT_REPORT} {server.server_address[1]}", flush=True)
    server.serve_forever()


class Handler(BaseHTTPRequestHandler):
    """Authorization, bounded request bodies and socket timeouts for a worker's routes.

    Subclasses implement `get(path)` and `post(path, request)`.
    """

    protocol_version = "HTTP/1.1"
    timeout = READ_TIMEOUT_S  # set on the socket before the request is read
    secret = b""

    def send_json(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def error(self, status: int, message: str, code: str | None = None) -> None:
        assert code is None or code in REJECTIONS, code
        self.send_json(status, {"error": {"message": message, "code": code}})

    def authorized(self) -> bool:
        given = self.headers.get("Authorization", "").encode()
        if hmac.compare_digest(given, b"Bearer " + self.secret):
            return True
        self.error(401, "unauthorized")
        return False

    def do_GET(self) -> None:
        if self.authorized():
            self.get(self.path)

    def do_POST(self) -> None:
        if not self.authorized():
            return
        length = self.headers.get("Content-Length")
        if length is None:
            return self.error(411, "Content-Length is required")
        if not (length.isascii() and length.isdigit()):
            return self.error(400, "Content-Length must be a non-negative integer")
        if int(length) > MAX_BODY_BYTES:
            return self.error(413, "request body too large")
        body = self.rfile.read(int(length))
        try:
            request = json.loads(body)
        except ValueError:
            return self.error(400, "the body is not JSON")
        if not isinstance(request, dict):
            return self.error(400, "the body is not a JSON object")
        # Reading is done; from here on the socket only waits on the peer reading the reply.
        self.connection.settimeout(WRITE_TIMEOUT_S)
        self.post(self.path, request)

    def start_stream(self, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def write_chunk(self, data: bytes) -> None:
        self.wfile.write(b"%x\r\n%b\r\n" % (len(data), data))
        self.wfile.flush()

    def end_stream(self) -> None:
        """The terminating chunk. A stream that ends without it is a failed one."""
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
