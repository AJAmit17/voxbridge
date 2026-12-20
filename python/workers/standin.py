"""A stand-in worker for the core's tests: the worker protocol with no model, standard library only.

Speech is a 440 Hz tone in chunks of 0.1 s, one second of it unless told otherwise, at 24 kHz
unless told otherwise.

    python3 workers/standin.py --pid-file /tmp/pids [--slow-start SECONDS] [--ignore-term]
        [--unhealthy] [--seconds SECONDS] [--chunk-delay SECONDS] [--gate FILE] [--die-after N]
        [--ignore-core-exit] [--sample-rate HZ]

The core gives it its secret on standard input (see protocol.py). Each start appends
"<own pid> <child pid>" to the pid file. Its child stands for the one `uv run` starts: a process
in the worker's group that must not outlive it. How each synthesis ended is appended to
`<pid file>.events`: `finished`, or `stopped` when the reader went away, after a line
`instructions <JSON>` with the request's `instructions` and a line `reference <JSON>`: `null`
without a reference, else its PCM's length in bytes, its text and its language. A malformed
reference is refused with 400, as the Maya 2 worker refuses it.

Voices: `fail` answers 500 with a message naming a path, `reject` answers 400 `invalid_input`
with one; any other voice speaks.
"""

import argparse
import json
import math
import os
import signal
import struct
import subprocess
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import protocol


class Handler(protocol.Handler):
    args: argparse.Namespace

    def event(self, line: str) -> None:
        with open(self.args.pid_file + ".events", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def get(self, path: str) -> None:
        status = 200 if path == "/health" and not self.args.unhealthy else 503
        self.send_json(status, {"status": status})

    def post(self, path: str, request: dict) -> None:
        if request.get("voice") == "fail":
            return self.error(500, "/secret/path exploded")
        if request.get("voice") == "reject":
            return self.error(400, "/secret/path unspeakable", code="invalid_input")
        try:
            reference = protocol.reference(request)
        except ValueError as e:
            return self.error(400, str(e))
        if reference is not None:
            pcm, text, language = reference
            reference = [len(pcm), text, language]
        self.event(
            f"instructions {json.dumps(request.get('instructions'), ensure_ascii=False)}"
        )
        self.event(f"reference {json.dumps(reference, ensure_ascii=False)}")
        self.start_stream("audio/pcm")
        rate = self.args.sample_rate
        chunk = rate // 10
        chunks = round(self.args.seconds * 10)
        try:
            for c in range(chunks):
                if c == self.args.die_after:
                    os._exit(1)
                samples = (
                    int(16383 * math.sin(2 * math.pi * 440 * (c * chunk + i) / rate))
                    for i in range(chunk)
                )
                self.write_chunk(struct.pack(f"<{chunk}h", *samples))
                if c == 0 and self.args.gate:
                    gate = Path(self.args.gate)
                    deadline = time.monotonic() + 10
                    while not gate.exists() and time.monotonic() < deadline:
                        time.sleep(0.01)
                time.sleep(self.args.chunk_delay)
            self.end_stream()
        except OSError:
            self.event("stopped")
            return
        self.event("finished")

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pid-file", required=True)
    p.add_argument("--slow-start", type=float, default=0.0)
    p.add_argument("--ignore-term", action="store_true")
    p.add_argument("--unhealthy", action="store_true")
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--chunk-delay", type=float, default=0.05)
    p.add_argument(
        "--gate", help="after the first chunk, wait (up to 10 s) for this file"
    )
    p.add_argument("--die-after", type=int, help="exit abruptly after this many chunks")
    p.add_argument(
        "--ignore-core-exit",
        action="store_true",
        help="keep running when standard input closes, as a hung worker would",
    )
    p.add_argument("--sample-rate", type=int, default=24_000)
    args = p.parse_args()

    secret = protocol.read_secret()
    if args.ignore_term:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # A child of its own, as `uv run` has: it must not outlive the worker either.
    child = subprocess.Popen(["sleep", "300"], stdin=subprocess.DEVNULL)
    with open(args.pid_file, "a") as f:
        f.write(f"{os.getpid()} {child.pid}\n")
    if not args.ignore_core_exit:
        protocol.exit_with_core(before_exit=child.kill)
    with open(args.pid_file + ".events", "a") as f:
        f.write(f"started HF_HUB_DISABLE_XET={os.environ.get('HF_HUB_DISABLE_XET')}\n")
    print("standin starting", flush=True)
    time.sleep(args.slow_start)
    Handler.args = args
    protocol.serve(ThreadingHTTPServer, Handler, secret)


if __name__ == "__main__":
    main()
