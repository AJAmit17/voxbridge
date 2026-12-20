"""VoxBridge as the benchmark sees it: an HTTP server, a process tree, and the machine under it.

Nothing here imports the server's code. Requests go over the public API; memory is read from
the operating system.
"""

import ctypes
import http.client
import json
import os
import platform
import secrets
import socket
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Self

# `pcm` from POST /v1/audio/speech is 24 kHz 16-bit mono for every model (the voice-api
# contract), so audio length follows from the byte count whichever model spoke.
PCM_RATE = 24_000
STARTUP_TIMEOUT_S = 60
REQUEST_TIMEOUT_S = 900
BUSY_RETRIES = 6


class RequestFailed(Exception):
    """A request the server answered with an error, or did not finish."""


class Server:
    """A VoxBridge reached over HTTP; `pid` is its process when memory can be read."""

    def __init__(self, base: str, pid: int | None = None) -> None:
        parsed = urllib.parse.urlsplit(base)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 80
        self.pid = pid
        self.process: subprocess.Popen | None = None

    def _connection(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(
            self.host, self.port, timeout=REQUEST_TIMEOUT_S
        )

    def get(self, path: str) -> dict:
        conn = self._connection()
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            body = response.read()
            if response.status != 200:
                raise RequestFailed(f"GET {path}: HTTP {response.status}")
            return json.loads(body)
        finally:
            conn.close()

    def models(self) -> list[dict]:
        return self.get("/v1/audio/models")["data"]

    def is_loaded(self, model: str) -> bool:
        return any(m["id"] == model and m["loaded"] for m in self.models())

    def _post(self, path: str, body: bytes, content_type: str):
        """Send and return the open response, waiting out 503s (busy or still starting)."""
        for attempt in range(BUSY_RETRIES + 1):
            conn = self._connection()
            started = time.perf_counter()
            try:
                conn.request("POST", path, body, {"Content-Type": content_type})
                response = conn.getresponse()
            except (OSError, http.client.HTTPException) as e:
                conn.close()
                raise RequestFailed(f"POST {path}: {type(e).__name__}: {e}") from e
            if response.status == 503 and attempt < BUSY_RETRIES:
                wait = float(response.getheader("Retry-After") or 10)
                response.read()
                conn.close()
                time.sleep(wait)
                continue
            if response.status != 200:
                detail = response.read()[:300].decode(errors="replace")
                conn.close()
                raise RequestFailed(f"HTTP {response.status}: {detail}")
            return conn, response, started
        raise AssertionError("unreachable")

    def transcribe(self, model: str, wav: Path, language: str) -> tuple[str, float]:
        """The transcript and the seconds from sending the request to its last byte."""
        boundary = secrets.token_hex(16)
        parts = []
        for name, value in (("model", model), ("language", language)):
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n".encode()
            )
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="{wav.name}"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
            + wav.read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        body = b"".join(parts)
        conn, response, started = self._post(
            "/v1/audio/transcriptions",
            body,
            f"multipart/form-data; boundary={boundary}",
        )
        try:
            payload = response.read()
            seconds = time.perf_counter() - started
        except (OSError, http.client.HTTPException) as e:
            raise RequestFailed(f"reading the transcript: {e}") from e
        finally:
            conn.close()
        return json.loads(payload)["text"], seconds

    def speak(
        self, model: str, text: str, voice: str, language: str
    ) -> tuple[bytes, float, float]:
        """16-bit 24 kHz PCM, seconds to its first byte, and seconds to its last."""
        body = json.dumps(
            {
                "model": model,
                "input": text,
                "voice": voice,
                "language": language,
                "response_format": "pcm",
            }
        ).encode()
        conn, response, started = self._post(
            "/v1/audio/speech", body, "application/json"
        )
        chunks = []
        first = None
        try:
            # A synthesis that cannot finish is cut off without its last chunk, which
            # http.client reports as IncompleteRead: never mistaken for a whole answer.
            while chunk := response.read1(65536):
                if first is None:
                    first = time.perf_counter() - started
                chunks.append(chunk)
            total = time.perf_counter() - started
        except (OSError, http.client.HTTPException) as e:
            raise RequestFailed(f"speech cut off: {type(e).__name__}: {e}") from e
        finally:
            conn.close()
        if first is None:
            raise RequestFailed("speech response had no audio")
        return b"".join(chunks), first, total

    def stop(self) -> None:
        if self.process is None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(
    binary: Path, models_dir: Path, experimental: list[str], log: Path
) -> Server:
    """Start `voxbridge serve` on a free loopback port and wait until it answers."""
    port = free_port()
    command = [
        str(binary),
        "serve",
        "--bind",
        f"127.0.0.1:{port}",
        "--models",
        str(models_dir),
    ]
    for model in experimental:
        command += ["--experimental", model]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as log_file:
        # Worker commands run from the directory above the manifests (the repository).
        process = subprocess.Popen(
            command, cwd=models_dir.parent, stdout=log_file, stderr=subprocess.STDOUT
        )
    server = Server(f"http://127.0.0.1:{port}", process.pid)
    server.process = process
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while True:
        if process.poll() is not None:
            raise RuntimeError(f"voxbridge exited at startup; see {log}")
        try:
            server.get("/health")
            return server
        except (OSError, RequestFailed):
            if time.monotonic() > deadline:
                server.stop()
                raise RuntimeError(
                    f"voxbridge not healthy after {STARTUP_TIMEOUT_S}s; see {log}"
                )
            time.sleep(0.2)


# --- memory, from the operating system --------------------------------------------------


def process_tree(pid: int) -> list[int]:
    """`pid` and every descendant (workers, and the `uv` that starts them)."""
    out = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True, check=True
    ).stdout
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        child, parent = map(int, line.split())
        children.setdefault(parent, []).append(child)
    tree, todo = [], [pid]
    while todo:
        p = todo.pop()
        tree.append(p)
        todo.extend(children.get(p, []))
    return tree


class _RusageV4(ctypes.Structure):
    # struct rusage_info_v4 from <sys/resource.h>: a 16-byte UUID, then 64-bit counters. Index
    # 7 is ri_phys_footprint, 28 is ri_lifetime_max_phys_footprint.
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("counters", ctypes.c_uint64 * 35)]


def footprint(pid: int) -> tuple[int, int] | None:
    """Bytes now and at the process's peak, or None if it is gone.

    macOS: physical footprint, which counts Metal buffers that resident size misses. Linux:
    resident size now and its high-water mark.
    """
    if sys.platform == "darwin":
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
        info = _RusageV4()
        if libproc.proc_pid_rusage(pid, 4, ctypes.byref(info)) != 0:
            return None
        return info.counters[7], info.counters[28]
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    # ponytail: on Linux, resident size misses GPU memory; CUDA models need nvidia-smi too.
    fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
    kb = lambda name: int(fields.get(name, "0 kB").split()[0]) * 1024
    return kb("VmRSS"), kb("VmHWM")


def tree_footprint(pid: int) -> tuple[float, float]:
    """MB now and at peak, summed over the server's process tree.

    ponytail: the peak is the sum of each process's own lifetime peak, an upper bound on
    their simultaneous peak; exact when one process holds the model, as here (the core for
    native adapters, the worker for worker models).
    """
    now = peak = 0
    for p in process_tree(pid):
        reading = footprint(p)
        if reading:
            now += reading[0]
            peak += reading[1]
    return now / 2**20, peak / 2**20


# --- provenance -------------------------------------------------------------------------


def _run(*command: str) -> str:
    try:
        return subprocess.run(
            command, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def hardware() -> dict:
    if sys.platform == "darwin":
        name = _run("sw_vers", "-productName")
        version = _run("sw_vers", "-productVersion")
        build = _run("sw_vers", "-buildVersion")
        return {
            "machine": _run("sysctl", "-n", "hw.model"),
            "chip": _run("sysctl", "-n", "machdep.cpu.brand_string"),
            "memory_gb": round(int(_run("sysctl", "-n", "hw.memsize") or 0) / 2**30),
            "os": f"{name} {version} ({build})",
        }
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.processor(),
    )
    gpu = _run("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
    mem_kb = int(
        next(
            line.split()[1]
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemTotal")
        )
    )
    return {
        "machine": platform.node() and platform.machine(),
        "chip": cpu + (f" + {gpu}" if gpu else ""),
        "memory_gb": round(mem_kb / 2**20),
        "os": platform.platform(),
    }


# Paths whose changes alter what the server does.
SERVER_PATHS = [
    "src",
    "models",
    "Cargo.toml",
    "Cargo.lock",
    "python/workers",
    "python/uv.lock",
]


def commit(repo: Path) -> tuple[str, str]:
    """HEAD, and the last commit that changed the server's own sources (the cache key), each
    with `-dirty` when tracked server sources have uncommitted changes."""
    git = ["git", "-C", str(repo)]
    head = _run(*git, "rev-parse", "HEAD") or "unknown"
    sources = _run(*git, "log", "-1", "--format=%H", "--", *SERVER_PATHS) or head
    dirty = _run(
        *git, "status", "--porcelain", "--untracked-files=no", "--", *SERVER_PATHS
    )
    suffix = "-dirty" if dirty else ""
    return head + suffix, sources + suffix


def build(repo: Path, features: list[str]) -> Path:
    """`cargo build --release` of the server; returns the binary."""
    command = ["cargo", "build", "--release", "--bin", "voxbridge"]
    if features:
        command += ["--features", ",".join(features)]
    subprocess.run(command, cwd=repo, check=True)
    return repo / "target" / "release" / "voxbridge"


def load_average() -> float:
    return round(os.getloadavg()[0], 2)
