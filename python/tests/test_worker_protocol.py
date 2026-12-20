"""The worker side of the launch protocol (workers/protocol.py), served in-process on one thread
as the Maya 2 worker serves: no model, no core."""

import base64
import http.client
import json
import socket
import sys
import threading
import time
from collections.abc import Iterator
from http.server import HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))

import protocol

SECRET = b"s3cret"


class Echo(protocol.Handler):
    timeout = 0.5  # the read timeout, short for the test

    def get(self, path: str) -> None:
        self.send_json(200, {"path": path})

    def post(self, path: str, request: dict) -> None:
        self.send_json(200, request)

    def log_message(self, format: str, *args) -> None:
        pass


@pytest.fixture
def port() -> Iterator[int]:
    Echo.secret = SECRET
    server = HTTPServer(("127.0.0.1", 0), Echo)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def status(port: int, request: bytes) -> int:
    """Send raw `request` bytes and return the status the worker answers with."""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(request)
        return int(s.makefile("rb").readline().split()[1])


def post(port: int, headers: str, body: bytes = b"") -> int:
    return status(port, b"POST /x HTTP/1.1\r\n" + headers.encode() + b"\r\n" + body)


AUTH = f"Authorization: Bearer {SECRET.decode()}\r\n"


@pytest.mark.parametrize(
    "header", ["", "Authorization: Bearer wrong\r\n", "Authorization: s3cret\r\n"]
)
def test_a_request_without_the_secret_is_refused(port: int, header: str) -> None:
    assert status(port, f"GET /health HTTP/1.1\r\n{header}\r\n".encode()) == 401
    assert post(port, header + "Content-Length: 2\r\n", b"{}") == 401
    assert status(port, f"GET /health HTTP/1.1\r\n{AUTH}\r\n".encode()) == 200


@pytest.mark.parametrize(
    "length, expected",
    [
        (None, 411),
        ("-5", 400),
        ("+2", 400),
        ("1e3", 400),
        ("", 400),
        (str(protocol.MAX_BODY_BYTES + 1), 413),
        ("2", 200),
    ],
)
def test_content_length_is_required_bounded_and_not_negative(
    port: int, length: str | None, expected: int
) -> None:
    header = "" if length is None else f"Content-Length: {length}\r\n"
    assert post(port, AUTH + header, b"{}") == expected


def test_a_body_that_is_not_a_json_object_is_400(port: int) -> None:
    assert post(port, AUTH + "Content-Length: 2\r\n", b"[]") == 400
    assert post(port, AUTH + "Content-Length: 3\r\n", b"{x}") == 400


def test_an_idle_connection_does_not_hold_a_single_threaded_worker(port: int) -> None:
    idle = socket.create_connection(("127.0.0.1", port))
    try:
        started = time.monotonic()
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request(
            "GET", "/health", headers={"Authorization": f"Bearer {SECRET.decode()}"}
        )
        assert connection.getresponse().status == 200
        # Served once the idle connection's read timeout ran out, not never.
        assert time.monotonic() - started < 3
        # The idle connection itself was closed.
        assert idle.recv(1) == b""
    finally:
        idle.close()


def test_a_reference_without_the_secret_is_refused(port: int) -> None:
    """A local process that knows the port cannot have a worker clone audio it sends."""
    pcm = base64.b64encode(bytes(2 * protocol.REFERENCE_RATE)).decode()
    body = json.dumps({"input": "hi", "reference": {"audio": pcm}}).encode()
    assert post(port, f"Content-Length: {len(body)}\r\n", body) == 401


def one_second() -> str:
    return base64.b64encode(bytes(2 * protocol.REFERENCE_RATE)).decode()


def test_a_reference_is_pcm_with_an_optional_transcript() -> None:
    assert protocol.reference({"input": "hi"}) is None
    pcm, text, language = protocol.reference(
        {"reference": {"audio": one_second(), "text": "hello", "language": "en"}}
    )
    assert (len(pcm), text, language) == (2 * protocol.REFERENCE_RATE, "hello", "en")
    assert protocol.reference({"reference": {"audio": one_second()}})[1:] == (
        None,
        None,
    )


@pytest.mark.parametrize(
    "reference",
    [
        # A path, which mlx-audio would open: never anything but base64 PCM.
        {"audio": "/etc/passwd"},
        {"audio": "../../voices/voice_x/sample.wav"},
        {"audio": ["a"]},
        {"audio": "not base64!"},
        {"audio": base64.b64encode(b"\0").decode()},
        {"audio": base64.b64encode(bytes(2 * 24_000 * 31)).decode()},
        {"audio": one_second(), "path": "/etc/passwd"},
        {"audio": one_second(), "text": "hello"},
        {"audio": one_second(), "text": 7, "language": "en"},
        "/etc/passwd",
    ],
)
def test_anything_else_is_refused(reference: object) -> None:
    with pytest.raises(ValueError):
        protocol.reference({"reference": reference})
