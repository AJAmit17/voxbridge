"""A stand-in worker for the core's tests: the worker protocol with no model, standard library only.

Speech is one second of a 440 Hz tone, sent in ten chunks over about half a second.

    python3 workers/standin.py --port 8123 --pid-file /tmp/pids \
        [--slow-start SECONDS] [--ignore-term] [--unhealthy]

Each start appends "<own pid> <child pid>" to the pid file. Its child stands for the one
`uv run` starts: a process in the worker's group that must not outlive it.
"""

import argparse
import json
import math
import os
import signal
import struct
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SAMPLE_RATE = 24_000


def exit_with_core(child: subprocess.Popen) -> None:
    while sys.stdin.buffer.read(4096):
        pass
    child.kill()
    os._exit(0)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    healthy = True

    def reply(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        status = 200 if self.path == "/health" and self.healthy else 503
        self.reply(status, json.dumps({"status": status}).encode(), "application/json")

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if request.get("voice") == "fail":
            self.reply(500, b"/secret/path exploded", "text/plain")
            return
        self.send_response(200)
        self.send_header("Content-Type", "audio/pcm")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        n = SAMPLE_RATE // 10
        for c in range(10):
            samples = (
                int(16383 * math.sin(2 * math.pi * 440 * (c * n + i) / SAMPLE_RATE))
                for i in range(n)
            )
            data = struct.pack(f"<{n}h", *samples)
            self.wfile.write(b"%x\r\n%b\r\n" % (len(data), data))
            self.wfile.flush()
            time.sleep(0.05)
        self.wfile.write(b"0\r\n\r\n")

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--pid-file", required=True)
    p.add_argument("--slow-start", type=float, default=0.0)
    p.add_argument("--ignore-term", action="store_true")
    p.add_argument("--unhealthy", action="store_true")
    args = p.parse_args()

    if args.ignore_term:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # A child of its own, as `uv run` has: it must not outlive the worker either.
    child = subprocess.Popen(["sleep", "300"], stdin=subprocess.DEVNULL)
    with open(args.pid_file, "a") as f:
        f.write(f"{os.getpid()} {child.pid}\n")
    threading.Thread(target=exit_with_core, args=(child,), daemon=True).start()
    print("standin starting", flush=True)
    time.sleep(args.slow_start)
    Handler.healthy = not args.unhealthy
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
