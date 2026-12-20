#!/usr/bin/env python3
"""Generate docs/architecture.excalidraw: the VoxBridge architecture diagram.

The diagram is data. Each view below lists its groups, boxes, arrows and
free text; edit the data, run

    python3 tools/architecture_diagram.py

and open docs/architecture.excalidraw at excalidraw.com (File > Open).
The script also prints layout warnings (text that does not fit, labels that
collide, arrows that run through boxes); fix them before committing.

Coordinates are pixels relative to the view's frame (top-left is 0, 0).
Kinds pick the colour: client, core, worker, ext (disk / external).

    G(id, x, y, w, h, kind, title, align="left")
        dashed container: a process, machine or disk; title in its top corner
    B(id, x, y, w, h, kind, text, shape="rectangle")
        a component; shape can be "diamond"
    A(src, dst, label, s="b", e="t", ...)
        arrow from src to dst; every arrow must have a label.
        s / e      side of src / dst it leaves / enters: t, b, l, r
        sf / ef    position along that side as a fraction (0..1)
        sp / ep    position along that side as a frame coordinate
                   (overrides sf / ef; default: straight across when possible)
        via        corner points between start and end
        at         where the label sits; it is moved onto the path
        dash       dashed line (results travelling back)
    T(id, x, y, text, size=16)
        free text
    L(id, x1, y1, x2, y2)
        dashed line without arrowheads (lifelines)

Standard library only.
"""

import json
import math
import sys
import tomllib
import zlib
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "architecture.excalidraw"

FONT = 5            # Excalifont, Excalidraw's hand-drawn font
BOX_FS = 16         # text inside boxes
LABEL_FS = 15       # arrow labels
TITLE_FS = 18       # group titles
LINE_H = 1.25       # Excalidraw line height
CHAR_W = 0.62       # generous width of one character, as a share of font size
UPDATED = 1766200000000  # fixed timestamp so regenerating gives stable output

COLOURS = {  # kind: (stroke, box fill, group fill)
    "client": ("#1971c2", "#d0ebff", "#f1f8ff"),
    "core": ("#e8590c", "#ffe8cc", "#fff9f2"),
    "worker": ("#2f9e44", "#d3f9d8", "#f2fcf4"),
    "ext": ("#495057", "#e9ecef", "#f8f9fa"),
}


# --------------------------------------------------------------------------
# Data helpers: each returns a plain dict.

def G(id, x, y, w, h, kind, title, align="left"):
    return dict(t="group", id=id, x=x, y=y, w=w, h=h, kind=kind, text=title, align=align)


def B(id, x, y, w, h, kind, text, shape="rectangle"):
    return dict(t="box", id=id, x=x, y=y, w=w, h=h, kind=kind, text=text, shape=shape)


def A(src, dst, label, s="b", e="t", sf=0.5, ef=None, sp=None, ep=None,
      via=(), at=None, dash=False):
    return dict(t="arrow", src=src, dst=dst, label=label, s=s, e=e, sf=sf, ef=ef,
                sp=sp, ep=ep, via=list(via), at=at, dash=dash)


def T(id, x, y, text, size=16):
    return dict(t="text", id=id, x=x, y=y, text=text, size=size)


def L(id, x1, y1, x2, y2):
    return dict(t="line", id=id, x1=x1, y1=y1, x2=x2, y2=y2)


# --------------------------------------------------------------------------
# View 1: system map

SYSTEM_MAP = dict(
    key="map", name="1. System map", w=3480, h=2890,
    items=[
        T("h1", 40, 24, "System map: every component, grouped by the process it runs in", 28),
        T("h2", 40, 70, "Arrows point the way a request goes; for downloads and file reads or writes they point the way the data goes.", 18),

        G("disk_top", 1180, 130, 620, 160, "ext", "Local disk"),
        B("report", 1210, 180, 560, 90, "ext", "Benchmark report file"),

        G("clients", 40, 340, 1960, 250, "client", "Clients (separate processes, or a browser)"),
        B("sdk", 70, 400, 420, 150, "client", "Any OpenAI SDK client\n(HTTP)"),
        B("lab", 540, 400, 460, 150, "client", "Lab dashboard\n(Next.js, in a browser)\nscreens: Playground,\nModels, Benchmark"),
        B("agents", 1050, 400, 440, 150, "client", "Voice-agent frameworks\n(Pipecat, LiveKit):\nstock OpenAI services\npointed at VoxBridge"),
        B("peer", 1540, 400, 430, 150, "client", "Another VoxBridge\n(a laptop instance\nforwarding to this\nhosted one)"),

        G("devtool", 2060, 340, 560, 250, "client", "Developer tool"),
        B("bench", 2090, 400, 500, 150, "client", "Benchmark tool (Python)\nnever runs inside the server;\nWER / CER, real-time factor,\ntime to first audio, memory"),

        G("internet", 2760, 340, 560, 250, "ext", "Internet"),
        B("hf", 2790, 400, 500, 150, "ext", "Hugging Face Hub\nmodel weights and\nevaluation datasets"),

        G("core", 40, 700, 2700, 1080, "core", "Rust core: one binary, one process"),
        B("gateway", 80, 790, 2620, 180, "core",
          "Gateway (axum + tokio): HTTP, server-sent events (SSE), WebSocket; Origin and Host checks; API key check when hosted\n"
          "POST /v1/audio/transcriptions    multipart in; JSON, verbose JSON or SSE out\n"
          "POST /v1/audio/speech    JSON in; audio bytes or SSE out; a stored voice only under a stored consent\n"
          "GET /v1/audio/models    GET, POST /v1/audio/voices    /v1/audio/voice_consents (create, list, read, rename, delete)\n"
          "WS /v1/realtime    live transcription, a subset of OpenAI's Realtime protocol"),
        B("audio", 80, 1100, 360, 140, "core", "Audio\ndecode, resample to\n16 kHz mono, chunk,\nencode output formats"),
        B("session", 560, 1100, 360, 140, "core", "Session manager\nstate of each\nrealtime WebSocket\nsession"),
        B("router", 1160, 1100, 840, 140, "core", "Router\nchooses the adapter for a request from\nthe model's manifest + the detected hardware"),
        B("registry", 2240, 1080, 460, 230, "core",
          "Registry: TOML model manifests\nmodel id, repository, pinned revision,\ncode license + weight license,\n"
          "tasks, languages, capabilities\n(native / runtime-provided /\nexperimental), one backend entry\nper platform, memory need"),

        G("native", 80, 1400, 1000, 300, "core", "Native adapters (models inside the core, no Python)"),
        B("vad", 110, 1460, 290, 200, "core", "Silero VAD\n(voice activity\ndetection)\non ONNX Runtime"),
        B("whisper", 420, 1460, 310, 200, "core", "Whisper\nlarge-v3-turbo\non whisper.cpp\nMetal on Mac,\nCUDA on Linux"),
        B("indic", 750, 1460, 310, 200, "core", "IndicConformer 600M\non ONNX Runtime\nCPU on Mac (CoreML\nmeasured slower),\nCUDA on Linux"),
        B("wadapter", 1160, 1480, 380, 160, "core", "Worker adapter\nOpenAI audio API client:\nloopback HTTP to workers,\nHTTPS to remote servers"),
        B("supervisor", 1640, 1480, 400, 160, "core", "Worker supervisor\nstarts a worker on demand,\nhealth-checks it, enforces\nthe memory budget, unloads\nthe least-recently-used model\nby ending its process"),
        B("hardware", 2240, 1480, 460, 160, "core", "Hardware detector\nApple Silicon + Metal, or\nLinux + NVIDIA GPU, or CPU only;\ntotal memory"),

        B("remote", 560, 1920, 480, 150, "ext", "Remote upstream\na hosted VoxBridge, or any\nOpenAI-compatible speech server"),
        G("workers", 1160, 1900, 1570, 450, "worker", "Python worker processes (Python 3.12), one per heavy model", align="right"),
        B("w_maya", 1190, 1960, 490, 300, "worker", "Worker process: Maya 2\ntext-to-speech, Indic languages,\nspeaks in stored voices\n\nMac: a small worker of\nours on mlx-audio\n\nLinux: Maya 2's upstream\nGPU server"),
        B("w_qwen", 1700, 1960, 490, 300, "worker", "Worker process: Qwen3-TTS\ntext-to-speech, English,\nvoice design\n\nMac: a second mlx-audio\nserver running Qwen3-TTS\n\nLinux: Qwen3-TTS's upstream\nGPU server"),
        B("w_parler", 2210, 1960, 490, 300, "worker", "Worker process:\nIndic Parler-TTS\ntext-to-speech from a\nvoice description\n\nMac: small PyTorch worker\n\nLinux: PyTorch worker\non CUDA"),
        T("w_rule", 1190, 2280, "PyTorch and MLX never share a process. Unloading a model means ending its process:\nthe only reliable way its memory returns to the operating system.", 16),

        G("disk", 40, 2480, 2700, 350, "ext", "Local disk"),
        B("cache", 80, 2530, 2620, 110, "ext", "Local model cache\nweights pulled from Hugging Face at a pinned revision; never stored in the repository"),
        B("vstore", 1500, 2680, 1200, 110, "ext", "Voice store (--data-dir), private to the user, one server at a time:\nconsent recordings and voice samples (kept only if Silero finds speech), audit log"),

        # clients -> gateway
        A("sdk", "gateway", "HTTP + SSE:\nOpenAI audio\nAPI calls", sp=460, at=(0, 645)),
        A("lab", "gateway", "HTTP, SSE, WS:\nplayground calls,\nmodel list", sp=860, at=(0, 645)),
        A("agents", "gateway", "HTTP, SSE, WS:\nspeech-to-text,\ntext-to-speech,\nrealtime", at=(0, 645)),
        A("peer", "gateway", "HTTPS + API key:\nforwarded OpenAI\naudio API calls", at=(0, 645)),
        A("bench", "gateway", "HTTP: dataset\naudio + text in,\nresults, timings", sp=2340, at=(0, 645)),
        # benchmark files and downloads
        A("bench", "report", "file write:\nbenchmark report", s="t", e="r", sp=2300, via=[(2300, 225)]),
        A("report", "lab", "file read:\nbenchmark report", s="l", e="t", ep=770, via=[(770, 225)]),
        A("hf", "bench", "HTTPS download:\nevaluation datasets\n(audio + reference text)", s="t", e="t",
          sp=3040, ep=2500, via=[(3040, 300), (2500, 300)]),
        A("hf", "cache", "HTTPS download:\nweights at the\npinned revision", s="r", e="r",
          via=[(3380, 475), (3380, 2585)], at=(3050, 2585)),
        # gateway -> core modules
        A("gateway", "audio", "in-process:\nupload bytes in,\nPCM / audio out", sp=260),
        A("gateway", "session", "in-process:\nrealtime events\nin and out", sp=740),
        A("gateway", "vad", "in-process:\nnew consents and\nsamples, 16 kHz\nframes -> speech\nprobability", e="l", sp=500,
          via=[(500, 1370), (60, 1370), (60, 1560)], at=(500, 1300)),
        A("gateway", "router", "in-process call:\ntask, model id,\ninput -> results", sp=1580),
        A("session", "router", "in-process:\nPCM frames, turns\ntext to speak", s="r", e="l"),
        A("router", "registry", "in-process:\nmodel id ->\nmanifest", s="r", e="l", sf=0.5, ep=1170),
        A("router", "native", "in-process call:\n16 kHz PCM ->\nspeech events,\ntranscript", sp=1200, ep=1000),
        A("router", "wadapter", "in-process call:\nspeech request ->\nPCM chunk stream", sp=1350),
        A("router", "supervisor", "in-process call:\nensure the worker\nfor a model is up", sp=1840),
        A("router", "hardware", "in-process read:\nplatform, GPU,\ntotal memory", sp=1980, ep=2300),
        A("supervisor", "hardware", "in-process:\ntotal memory\n-> budget", s="r", e="l"),
        # core -> workers, remote, disk
        A("wadapter", "remote", "HTTPS: OpenAI audio API\n(+ API key)", sp=1200, ep=800,
          via=[(1200, 1840), (800, 1840)]),
        A("wadapter", "workers", "loopback HTTP,\nbearer secret:\nPOST /v1/audio/\nspeech (JSON) ->\nstreamed PCM", sp=1450, at=(0, 1840)),
        A("supervisor", "workers", "OS: start / end\nworker process;\nsecret on stdin,\nport on stdout;\nloopback HTTP\nhealth check", sp=1840, at=(0, 1840)),
        A("cache", "native", "file read:\nONNX and GGML\nweight files", s="t", e="b", sp=300, at=(0, 2100)),
        A("gateway", "vstore", "file read, write:\nconsents, voice\nsamples, audit\nlog", s="r", e="r",
          sp=930, via=[(2820, 930), (2820, 2735)], at=(2820, 2250)),
        A("cache", "workers", "file read:\nmodel weights", s="t", e="b", sp=1950),
    ],
)


# --------------------------------------------------------------------------
# View 2: life of a request

C = [40, 640, 1240, 1840, 2440, 3040]  # column x positions
BW = 280                                # box width

def _cx(i):
    return C[i] + BW // 2

S0 = 1000  # top of the speech band

LIFE_OF_A_REQUEST = dict(
    key="life", name="2. Life of a request", w=3400, h=2080,
    items=[
        T("h1", 40, 24, "Life of a request: numbered steps for one transcription and one speech request", 28),
        T("h2", 40, 70, "Solid arrows carry the request; dashed arrows carry the result back.", 18),

        # transcription band
        T("t_head", 40, 140, "Transcription: POST /v1/audio/transcriptions", 22),
        B("t_client", C[0], 620, BW, 200, "client", "Client\n(OpenAI SDK, Lab,\nvoice agent)"),
        B("t_gw", C[1], 620, BW, 200, "core", "Gateway\n(axum + tokio)"),
        B("t_audio", C[2], 620, BW, 200, "core", "Audio\ndecode and\nresample to\n16 kHz mono"),
        B("t_router", C[3], 620, BW, 200, "core", "Router\npicks the native\nadapter from the\nmanifest + the\nhardware"),
        B("t_vad", C[4], 620, BW, 200, "core", "Silero VAD\n(native, ONNX\nRuntime): cuts audio\nover the model's\nlimit at pauses"),
        B("t_whisper", C[5], 620, BW, 200, "core", "Speech-to-text\nadapter (Whisper on\nwhisper.cpp, or\nIndicConformer on\nONNX Runtime)"),
        B("t_registry", C[3], 330, BW, 140, "core", "Registry\nTOML manifests"),
        A("t_client", "t_gw", "1  HTTP POST\n/v1/audio/\ntranscriptions\nmultipart: audio\nfile + model id", s="r", e="l", sf=0.75),
        A("t_gw", "t_audio", "2  in-process:\nuploaded file bytes", s="r", e="l"),
        A("t_audio", "t_router", "3  in-process:\n16 kHz mono PCM\n+ model id", s="r", e="l"),
        A("t_router", "t_registry", "4  in-process:\nmodel id ->\nmanifest", s="t", e="b"),
        A("t_router", "t_vad", "5  in-process:\n16 kHz PCM", s="r", e="l"),
        A("t_vad", "t_whisper", "6  in-process: pieces\none after another\n(the whole audio\nwhen it fits)", s="r", e="l"),
        A("t_whisper", "t_gw", "7  in-process stream: transcript text\n(the whole text, or deltas as they come)",
          s="t", e="t", via=[(_cx(5), 260), (_cx(1), 260)], dash=True),
        A("t_gw", "t_client", "8  JSON, verbose JSON,\nor SSE events:\ntranscript.text.delta,\ntranscript.text.done",
          s="l", e="r", sf=0.25, dash=True),

        # speech band
        T("s_head", 40, S0, "Speech: POST /v1/audio/speech", 22),
        B("s_client", C[0], S0 + 490, BW, 200, "client", "Client\n(OpenAI SDK, Lab,\nvoice agent)"),
        B("s_gw", C[1], S0 + 490, BW, 200, "core", "Gateway\n(axum + tokio)"),
        B("s_router", C[2], S0 + 490, BW, 200, "core", "Router\npicks the worker\nadapter from the\nmanifest + the\nhardware"),
        B("s_wadapter", C[3], S0 + 490, BW, 200, "core", "Worker adapter\n(OpenAI audio\nAPI client)"),
        B("s_worker", C[4], S0 + 490, BW, 200, "worker", "Text-to-speech\nworker process\n(for example Maya 2\non mlx-audio)"),
        B("s_registry", C[2], S0 + 200, BW, 140, "core", "Registry\nTOML manifests"),
        B("s_audio", C[3], S0 + 200, BW, 140, "core", "Audio\nencode the output\nformat"),
        B("s_super", C[3], S0 + 850, BW, 140, "core", "Worker supervisor"),
        B("s_lru", C[4], S0 + 850, BW, 140, "worker", "Least-recently-used\nworker process"),
        B("s_voices", C[1], S0 + 850, BW, 140, "core", "Voice store\nstored voices, their\nconsents, audit log"),
        A("s_client", "s_gw", "1  HTTP POST\n/v1/audio/speech\nJSON: model, input,\nvoice, format", s="r", e="l", sf=0.75),
        A("s_gw", "s_voices", "1b  stored voice:\nconsent checked,\nsample read,\nuse audited", s="b", e="t"),
        A("s_gw", "s_router", "2  in-process call:\nspeech request", s="r", e="l"),
        A("s_router", "s_registry", "3  in-process:\nmodel id ->\nmanifest", s="t", e="b"),
        A("s_router", "s_super", "4  ensure the\nworker is running", s="b", e="t", sf=0.9, ef=0.1),
        A("s_super", "s_lru", "5a  over budget? end\nthe least-recently-\nused worker process\n(OS signal)", s="r", e="l"),
        A("s_super", "s_worker", "5b  start the process,\nsecret on its stdin;\nit reports its port\non stdout; health\ncheck until healthy", s="t", e="b", sf=0.9, ef=0.1),
        A("s_router", "s_wadapter", "6  in-process call:\nworker URL + request", s="r", e="l"),
        A("s_wadapter", "s_worker", "7  loopback HTTP POST\n/v1/audio/speech\n(JSON, bearer secret;\nany stored voice's\nsample inside)", s="r", e="l", sf=0.75),
        A("s_worker", "s_wadapter", "8  streamed PCM chunks\n(chunked HTTP body)", s="l", e="r", sf=0.25, dash=True),
        A("s_wadapter", "s_audio", "9  in-process:\nPCM chunk stream", s="t", e="b", dash=True),
        A("s_audio", "s_gw", "10  in-process: encoded audio chunks\nin the requested output format", s="t", e="t",
          via=[(_cx(3), S0 + 130), (_cx(1), S0 + 130)], dash=True),
        A("s_gw", "s_client", "11  HTTP chunked\naudio bytes, or SSE:\nspeech.audio.delta,\nspeech.audio.done",
          s="l", e="r", sf=0.25, dash=True),
    ],
)


# --------------------------------------------------------------------------
# View 3: live session, sequence of WS /v1/realtime events.
# Lanes and events are data; live_session() turns them into boxes and arrows.

LANES = [  # id, centre x, kind, header text
    ("client", 200, "client", "Client"),
    ("gw", 1000, "core", "Gateway +\nSession manager"),
    ("vad", 1700, "core", "Silero VAD\n(native, one\nper session)"),
    ("stt", 2400, "core", "Speech-to-text adapter\n(native Whisper or\nIndicConformer)"),
]

EVENTS = [  # from lane, to lane, label, label x (None: middle)
    ("client", "gw", "open the WebSocket:\nWS /v1/realtime?intent=transcription", None),
    ("gw", "client", "session.created", None),
    ("client", "gw", "session.update (JSON): model, language, turn detection", None),
    ("gw", "client", "session.updated", None),
    ("client", "gw", "input_audio_buffer.append: base64 24 kHz PCM (repeated)", None),
    ("gw", "vad", "in-process: resampled to 16 kHz,\n32 ms frames (repeated)", None),
    ("vad", "gw", "in-process: speech probability", None),
    ("gw", "client", "input_audio_buffer.speech_started", None),
    ("gw", "client", "input_audio_buffer.speech_stopped\n(after the silence, or at the utterance limit)", None),
    ("gw", "client", "input_audio_buffer.committed", None),
    ("gw", "stt", "in-process: the committed\nutterance (16 kHz PCM)", 1350),
    ("stt", "gw", "in-process: its whole transcript", 1350),
    ("gw", "client", "conversation.item.input_audio_transcription.delta\n(one, carrying the whole text)", None),
    ("gw", "client", "conversation.item.input_audio_transcription.completed", None),
]

DASHED_EVENTS = {"in-process: speech probability"}


def live_session():
    top, step, bar_w = 360, 95, 16
    items = [
        T("h1", 40, 24, "Live session: WS /v1/realtime, the transcription form of OpenAI's Realtime protocol", 28),
        T("h2", 40, 70, "Time runs downward. Speech in only: text-to-speech stays POST /v1/audio/speech. "
          "With turn detection off,\nthe client sends input_audio_buffer.commit instead of events 7 to 9.", 18),
    ]
    xs = {lid: x for lid, x, _, _ in LANES}
    ys = [top + i * step for i in range(len(EVENTS))]
    end = ys[-1] + 60
    for lid, x, kind, text in LANES:
        items.append(B("h_" + lid, x - 170, 160, 340, 110, kind, text))
        items.append(L("life_" + lid, x, 270, x, end + 20))
        touched = [y for (a, b, _, _), y in zip(EVENTS, ys) if lid in (a, b)]
        y0 = min(touched) - 30 if lid not in ("client", "gw") else 300
        y1 = max(touched) + 30 if lid not in ("client", "gw") else end
        items.append(B("bar_" + lid, x - bar_w // 2, y0, bar_w, y1 - y0, kind, ""))
    for n, ((a, b, label, lx), y) in enumerate(zip(EVENTS, ys), 1):
        right = xs[b] > xs[a]
        dash = label in DASHED_EVENTS or b == "client" or a == "stt"
        items.append(A("bar_" + a, "bar_" + b, f"{n}  {label}", s="r" if right else "l",
                       e="l" if right else "r", sp=y, ep=y,
                       at=(lx, y) if lx else None, dash=dash))
    return items


LIVE_SESSION = dict(key="live", name="3. Live session (WS /v1/realtime)", w=2800, h=1820, items=live_session())


# --------------------------------------------------------------------------
# View 4: processes and memory (Mac, 24 GB)

MODELS = Path(__file__).resolve().parent.parent / "models"


def footprint_gb(model):
    """The measured footprint of `model` on Apple Silicon, from its manifest, in GB."""
    manifest = tomllib.loads((MODELS / f"{model}.toml").read_text())
    backend = next(b for b in manifest["backends"] if b["platform"] == "macos-arm64")
    return backend["measured"]["footprint_mb"] / 1000


def size(model):
    gb = footprint_gb(model)
    return f"{gb * 1000:.0f} MB (measured)" if gb < 1 else f"{gb:.1f} GB (measured)"


# Qwen3-TTS has no manifest yet: its size is the one estimate left.
QWEN_GB = 3.9
CORE_GB = sum(footprint_gb(m) for m in ("silero-vad", "whisper-large-v3-turbo", "indic-conformer-600m"))
LOADED_GB = footprint_gb("whisper-large-v3-turbo") + footprint_gb("indic-conformer-600m") + footprint_gb("maya2-native") + QWEN_GB

PROCESSES_AND_MEMORY = dict(
    key="mem", name="4. Processes and memory", w=3080, h=1520,
    items=[
        T("h1", 40, 24, "Processes and memory: a Mac with 24 GB", 28),
        T("h2", 40, 70, "Sizes are measured footprints from the model manifests, unless marked estimate.", 18),

        G("core", 40, 160, 800, 820, "core", "Rust core process"),
        B("core_sw", 80, 220, 720, 100, "core", "Gateway, session manager, router, registry,\nhardware detector, audio, worker adapter"),
        B("super", 80, 350, 720, 110, "core", "Worker supervisor: starts and ends worker\nprocesses, adds up their memory, keeps them\nin least-recently-used order"),
        B("m_vad", 80, 520, 720, 80, "core", f"Silero VAD on ONNX Runtime: {size('silero-vad')}"),
        B("m_whisper", 80, 630, 720, 80, "core", f"Whisper large-v3-turbo: {size('whisper-large-v3-turbo')}"),
        B("m_indic", 80, 740, 720, 80, "core", f"IndicConformer 600M: {size('indic-conformer-600m')}"),
        T("core_note", 80, 860, f"Native models live inside this process:\n{CORE_GB:.1f} GB together (measured).", 16),

        G("w1", 1180, 160, 700, 220, "worker", "Worker process 1: mlx-audio server"),
        B("maya", 1210, 220, 640, 120, "worker", f"Maya 2 Native, bf16\n{size('maya2-native')}"),
        G("w2", 1180, 420, 700, 220, "worker", "Worker process 2: mlx-audio server"),
        B("qwen", 1210, 480, 640, 120, "worker", f"Qwen3-TTS, 6-bit\n~{QWEN_GB} GB (estimate)"),
        G("w3", 1180, 680, 700, 220, "worker", "Worker process 3: PyTorch worker"),
        B("parler", 1210, 740, 640, 120, "worker", f"Indic Parler-TTS, f32\n{size('indic-parler-tts')}"),

        A("super", "w1", "OS: start / end\nthis process", s="r", e="l", sf=0.2, ep=270),
        A("super", "w2", "OS: start / end\nthis process", s="r", e="l", sf=0.5, ep=530),
        A("super", "w3", "OS: start / end\nthis process", s="r", e="l", sf=0.8, ep=790),

        G("budget", 2000, 160, 1000, 330, "ext", "Memory budget: 24 GB machine"),
        B("b_models", 2030, 220, 540, 120, "ext", "Models: about 14 GB"),
        B("b_rest", 2590, 220, 380, 120, "ext", "The rest, ~10 GB:\nOS and other apps"),
        T("b_sum", 2030, 370, f"Loaded in this example: {footprint_gb('whisper-large-v3-turbo'):.1f} + {footprint_gb('indic-conformer-600m'):.1f} + {footprint_gb('maya2-native'):.1f} + {QWEN_GB}\n= {LOADED_GB:.1f} GB; Indic Parler-TTS ({footprint_gb('indic-parler-tts'):.1f} GB) does not fit\nbeside them, so a least-recently-used one is ended", 16),

        T("u_head", 2000, 540, "Unload path", 22),
        B("u1", 2200, 590, 600, 90, "core", "A request needs a model whose\nworker process is not running"),
        B("u2", 2300, 790, 400, 200, "core", "Loaded + new\nmodel > budget?", shape="diamond"),
        B("u3", 2200, 1070, 600, 80, "core", "Supervisor picks the least-recently-used worker"),
        B("u4", 2200, 1220, 600, 80, "core", "Supervisor ends that worker's process"),
        B("u5", 2200, 1370, 600, 80, "ext", "Memory returns to the operating system"),
        B("u6", 1880, 830, 320, 120, "core", "Start the new worker\nprocess; loopback HTTP\nhealth check until\nhealthy"),
        A("u1", "u2", "in-process:\nmemory need\nfrom manifest"),
        A("u2", "u3", "yes"),
        A("u2", "u6", "no", s="l", e="r"),
        A("u3", "u4", "in-process:\nits process id"),
        A("u4", "u5", "OS signal: the\nprocess exits"),
        A("u5", "u6", "then", s="l", e="b", sf=0.5, ep=2040, via=[(2040, 1410)]),
    ],
)


# --------------------------------------------------------------------------
# View 5: deployment

MX, LX = 40, 1960   # left edges of the two columns

DEPLOYMENT = dict(
    key="deploy", name="5. Deployment", w=3500, h=1680,
    items=[
        T("h1", 40, 24, "Deployment: the same core on a Mac and on a Linux GPU server", 28),
        T("h2", 40, 70, "A laptop instance can forward requests to a hosted one with its worker adapter.", 18),

        G("mac", MX, 140, 1500, 1490, "ext", "Mac (Apple Silicon)"),
        B("m_client", MX + 40, 190, 640, 100, "client", "Local clients: Lab dashboard,\nOpenAI SDK clients, voice agents"),
        G("m_core", MX + 40, 420, 1420, 700, "core", "Rust core process (native binary)"),
        B("m_gw", MX + 80, 490, 500, 110, "core", "Gateway (axum + tokio)\nHTTP, SSE, WebSocket"),
        B("m_wa", MX + 820, 490, 600, 110, "core", "Worker adapter +\nworker supervisor"),
        G("m_native", MX + 80, 710, 500, 390, "core", "Native adapters"),
        B("m_vad", MX + 110, 760, 440, 90, "core", "Silero VAD\nONNX Runtime"),
        B("m_wh", MX + 110, 870, 440, 90, "core", "Whisper large-v3-turbo\nwhisper.cpp + Metal"),
        B("m_ic", MX + 110, 980, 440, 90, "core", "IndicConformer 600M\nONNX Runtime + CoreML"),
        G("m_workers", MX + 40, 1240, 1420, 340, "worker", "Python worker processes (MLX and PyTorch)"),
        B("m_w1", MX + 70, 1300, 440, 160, "worker", "mlx-audio server\nMaya 2 Native\n(MLX)"),
        B("m_w2", MX + 530, 1300, 440, 160, "worker", "second mlx-audio\nserver: Qwen3-TTS\n(MLX)"),
        B("m_w3", MX + 990, 1300, 440, 160, "worker", "PyTorch worker\nIndic Parler-TTS"),
        T("m_rule", MX + 70, 1490, "One process per heavy model; PyTorch and MLX\nnever share a process.", 16),

        G("linux", LX, 140, 1500, 1490, "ext", "Linux + NVIDIA GPU (hosted)"),
        B("l_client", LX + 40, 190, 640, 100, "client", "Remote clients and laptop\nVoxBridge instances"),
        G("l_image", LX + 20, 370, 1460, 1240, "ext", "One Docker image", align="right"),
        G("l_core", LX + 40, 420, 1420, 700, "core", "Rust core process"),
        B("l_gw", LX + 80, 490, 500, 110, "core", "Gateway (axum + tokio)\n+ API key check"),
        B("l_wa", LX + 820, 490, 600, 110, "core", "Worker adapter +\nworker supervisor"),
        G("l_native", LX + 80, 710, 500, 390, "core", "Native adapters"),
        B("l_vad", LX + 110, 760, 440, 90, "core", "Silero VAD\nONNX Runtime"),
        B("l_wh", LX + 110, 870, 440, 90, "core", "Whisper large-v3-turbo\nwhisper.cpp + CUDA"),
        B("l_ic", LX + 110, 980, 440, 90, "core", "IndicConformer 600M\nONNX Runtime + CUDA"),
        G("l_workers", LX + 40, 1240, 1420, 340, "worker", "Python worker processes (PyTorch on CUDA)"),
        B("l_w1", LX + 70, 1300, 440, 160, "worker", "Maya 2\nupstream GPU server"),
        B("l_w2", LX + 530, 1300, 440, 160, "worker", "Qwen3-TTS\nupstream GPU server"),
        B("l_w3", LX + 990, 1300, 440, 160, "worker", "Indic Parler-TTS\nPyTorch worker\non CUDA"),
        T("l_rule", LX + 70, 1490, "One process per heavy model.", 16),

        A("m_client", "m_gw", "loopback HTTP,\nSSE, WS: OpenAI\naudio API", sp=MX + 500, at=(0, 330)),
        A("m_gw", "m_wa", "in-process call\n(via the router)", s="r", e="l"),
        A("m_gw", "m_native", "in-process call\n(via the router)"),
        A("m_wa", "m_workers", "loopback HTTP:\nOpenAI audio API;\nOS: start / end\nprocess", sp=MX + 1120),
        A("l_client", "l_gw", "HTTPS + API key:\nOpenAI audio API", sp=LX + 500, at=(0, 330)),
        A("l_gw", "l_wa", "in-process call\n(via the router)", s="r", e="l"),
        A("l_gw", "l_native", "in-process call\n(via the router)"),
        A("l_wa", "l_workers", "loopback HTTP:\nOpenAI audio API;\nOS: start / end\nprocess", sp=LX + 1120),
        A("m_wa", "l_gw", "HTTPS + API key:\nOpenAI audio API\n(laptop forwards\nto the hosted one)", s="r", e="l"),
    ],
)

VIEWS = [SYSTEM_MAP, LIFE_OF_A_REQUEST, LIVE_SESSION, PROCESSES_AND_MEMORY, DEPLOYMENT]

# Where each frame sits on the canvas.
LAYOUT = {"map": (0, 260), "life": (3700, 260), "live": (0, 3200), "mem": (3700, 3200), "deploy": (0, 5600)}

LEGEND = [("client", "Clients"), ("core", "Rust core process"), ("worker", "Python worker process"), ("ext", "Disk / external")]


# --------------------------------------------------------------------------
# Excalidraw element builders

def text_size(text, fs):
    lines = text.split("\n")
    return max(len(l) for l in lines) * fs * CHAR_W, len(lines) * fs * LINE_H


def seed_of(id):
    return zlib.crc32(id.encode()) & 0x7FFFFFFF


def base(id, type, x, y, w, h, stroke="#1e1e1e", bg="transparent", **kw):
    el = dict(
        id=id, type=type, x=round(x, 2), y=round(y, 2), width=round(w, 2), height=round(h, 2),
        angle=0, strokeColor=stroke, backgroundColor=bg, fillStyle="solid", strokeWidth=2,
        strokeStyle="solid", roughness=1, opacity=100, groupIds=[], frameId=None,
        roundness=None, seed=seed_of(id), version=1, versionNonce=seed_of(id + "#"),
        isDeleted=False, boundElements=[], updated=UPDATED, link=None, locked=False,
    )
    el.update(kw)
    return el


def text_el(id, x, y, text, fs, container=None, align="center", valign="middle", colour="#1e1e1e"):
    w, h = text_size(text, fs)
    return base(id, "text", x, y, w, h, stroke=colour, text=text, fontSize=fs, fontFamily=FONT,
                textAlign=align, verticalAlign=valign, containerId=container, originalText=text,
                autoResize=True, lineHeight=LINE_H, baseline=round(fs * 0.9))


def side_point(r, side, frac=None, pos=None, gap=0):
    x, y, w, h = r["x"], r["y"], r["w"], r["h"]
    if r.get("shape") == "diamond":  # attach at the vertices
        return {"t": (x + w / 2, y - gap), "b": (x + w / 2, y + h + gap),
                "l": (x - gap, y + h / 2), "r": (x + w + gap, y + h / 2)}[side]
    if side in "tb":
        px = pos if pos is not None else x + w * frac
        return px, (y - gap if side == "t" else y + h + gap)
    py = pos if pos is not None else y + h * frac
    return (x - gap if side == "l" else x + w + gap), py


def arrow_path(a, rects):
    src, dst = rects[a["src"]], rects[a["dst"]]
    p0 = side_point(src, a["s"], a["sf"], a["sp"], gap=4)
    ef, ep = a["ef"], a["ep"]
    if ef is None and ep is None:
        ef = 0.5
        last = a["via"][-1] if a["via"] else p0
        straight = {"t": "b", "b": "t", "l": "r", "r": "l"}
        if a["e"] in "tb" and dst["x"] < last[0] < dst["x"] + dst["w"] and (a["via"] or straight[a["s"]] == a["e"]):
            ep = last[0]
        if a["e"] in "lr" and dst["y"] < last[1] < dst["y"] + dst["h"] and (a["via"] or straight[a["s"]] == a["e"]):
            ep = last[1]
    p1 = side_point(dst, a["e"], ef, ep, gap=4)
    return [p0] + [tuple(v) for v in a["via"]] + [p1]


def project(path, at):
    best = None
    for i in range(len(path) - 1):
        (x1, y1), (x2, y2) = path[i], path[i + 1]
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy or 1
        ax = at[0] if at[0] else (x1 + x2) / 2
        t = max(0.05, min(0.95, ((ax - x1) * dx + (at[1] - y1) * dy) / L2))
        p = (x1 + t * dx, y1 + t * dy)
        d = math.hypot(p[0] - ax, p[1] - at[1])
        if best is None or d < best[0]:
            best = (d, i, p)
    return best[1], best[2]


def label_points(path, at):
    """Return points with the label point in the middle, as Excalidraw places
    an arrow's label at the middle point (odd count) or the middle segment's
    midpoint (even count)."""
    if at is None:
        if len(path) == 2:
            return path, ((path[0][0] + path[1][0]) / 2, (path[0][1] + path[1][1]) / 2)
        seg = max(range(len(path) - 1), key=lambda i: math.dist(path[i], path[i + 1]))
        lp = ((path[seg][0] + path[seg + 1][0]) / 2, (path[seg][1] + path[seg + 1][1]) / 2)
    else:
        seg, lp = project(path, at)
    before, after = list(path[:seg + 1]), list(path[seg + 1:])
    while len(before) < len(after):
        p = before[-1]
        before.append(((p[0] + lp[0]) / 2, (p[1] + lp[1]) / 2))
    while len(after) < len(before):
        p = after[0]
        after.insert(0, ((p[0] + lp[0]) / 2, (p[1] + lp[1]) / 2))
    return before + [lp] + after, lp


def build():
    elements, info = [], []   # info: geometry kept for the layout check
    title = text_el("title", 0, 0, "VoxBridge architecture", 40)
    elements.append(title)
    lx = 0
    for kind, name in LEGEND:
        stroke, fill, _ = COLOURS[kind]
        rid = f"legend.{kind}"
        r = base(rid, "rectangle", lx, 90, 300, 70, stroke=stroke, bg=fill, roundness={"type": 3})
        t = text_el(rid + ".text", lx, 90, name, 20, container=rid)
        r["boundElements"].append({"type": "text", "id": t["id"]})
        center_text(t, r)
        elements += [r, t]
        lx += 330
    note = text_el("legend.note", lx + 20, 100, "Dashed outline: a process, machine, disk or group.\nSolid box: a component inside it.", 18, align="left")
    elements.append(note)

    for v in VIEWS:
        ox, oy = LAYOUT[v["key"]]
        fid = f"{v['key']}.frame"
        children, rects, geo = [], {}, dict(view=v, boxes=[], groups=[], labels=[], texts=[], segs=[], lines=[])
        for it in v["items"]:
            if it["t"] in ("group", "box"):
                rects[it["id"]] = it
        for it in v["items"]:
            k = it["t"]
            if k in ("group", "box"):
                stroke, fill, gfill = COLOURS[it["kind"]]
                group = k == "group"
                rid = f"{v['key']}.{it['id']}"
                shape = it.get("shape", "rectangle")
                r = base(rid, shape, ox + it["x"], oy + it["y"], it["w"], it["h"], stroke=stroke,
                         bg=gfill if group else fill, strokeStyle="dashed" if group else "solid",
                         roundness={"type": 3} if not group and shape == "rectangle" and it["w"] > 30 else
                         ({"type": 2} if shape == "diamond" else None))
                children.append(r)
                if it["text"]:
                    fs = TITLE_FS if group else BOX_FS
                    t = text_el(rid + ".text", 0, 0, it["text"], fs, container=rid,
                                align=it.get("align", "left") if group else "center",
                                valign="top" if group else "middle", colour=stroke if group else "#1e1e1e")
                    r["boundElements"].append({"type": "text", "id": t["id"]})
                    center_text(t, r)
                    children.append(t)
                    (geo["groups"] if group else geo["boxes"]).append((it, t))
                else:
                    geo["boxes"].append((it, None))
            elif k == "text":
                t = text_el(f"{v['key']}.{it['id']}", ox + it["x"], oy + it["y"], it["text"], it["size"], align="left")
                children.append(t)
                geo["texts"].append((it["id"], t))
            elif k == "line":
                lid = f"{v['key']}.{it['id']}"
                ln = base(lid, "line", ox + it["x1"], oy + it["y1"], abs(it["x2"] - it["x1"]), abs(it["y2"] - it["y1"]),
                          stroke="#868e96", strokeStyle="dashed", strokeWidth=1,
                          points=[[0, 0], [it["x2"] - it["x1"], it["y2"] - it["y1"]]], lastCommittedPoint=None,
                          startBinding=None, endBinding=None, startArrowhead=None, endArrowhead=None, polygon=False)
                children.insert(0, ln)
                geo["lines"].append(((it["x1"], it["y1"]), (it["x2"], it["y2"])))
        for n, a in enumerate((i for i in v["items"] if i["t"] == "arrow"), 1):
            path = arrow_path(a, rects)
            pts, lp = label_points(path, a["at"])
            aid = f"{v['key']}.a{n}"
            sid, did = f"{v['key']}.{a['src']}", f"{v['key']}.{a['dst']}"
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            arr = base(aid, "arrow", ox + pts[0][0], oy + pts[0][1], max(xs) - min(xs), max(ys) - min(ys),
                       stroke="#1e1e1e", strokeStyle="dashed" if a["dash"] else "solid",
                       points=[[round(p[0] - pts[0][0], 2), round(p[1] - pts[0][1], 2)] for p in pts],
                       lastCommittedPoint=None, startArrowhead=None, endArrowhead="arrow", elbowed=False,
                       startBinding=binding(sid, rects[a["src"]], pts[0], ox, oy),
                       endBinding=binding(did, rects[a["dst"]], pts[-1], ox, oy))
            lab = text_el(aid + ".label", 0, 0, a["label"], LABEL_FS, container=aid)
            lab["x"], lab["y"] = round(ox + lp[0] - lab["width"] / 2, 2), round(oy + lp[1] - lab["height"] / 2, 2)
            arr["boundElements"].append({"type": "text", "id": lab["id"]})
            for el in children:
                if el["id"] in (sid, did):
                    el["boundElements"].append({"type": "arrow", "id": aid})
            children += [arr, lab]
            geo["labels"].append((a, lp, lab, arr))
            geo["segs"].append((a, path))
        frame = base(fid, "frame", ox, oy, v["w"], v["h"], stroke="#bbb", name=v["name"])
        for el in children:
            el["frameId"] = fid
        elements += children + [frame]
        info.append(geo)
    for i, el in enumerate(elements):
        el["index"] = frac_index(i)
    doc = dict(type="excalidraw", version=2, source="https://excalidraw.com", elements=elements,
               appState=dict(gridSize=20, gridStep=5, gridModeEnabled=False, viewBackgroundColor="#ffffff"),
               files={})
    return doc, info


def center_text(t, r):
    """Place bound text where Excalidraw would (it recomputes this on load)."""
    pad = 5
    if t["verticalAlign"] == "top":
        t["y"] = r["y"] + pad
        t["x"] = r["x"] + pad if t["textAlign"] == "left" else r["x"] + r["width"] - pad - t["width"]
    else:
        t["x"] = round(r["x"] + (r["width"] - t["width"]) / 2, 2)
        t["y"] = round(r["y"] + (r["height"] - t["height"]) / 2, 2)


def binding(eid, r, p, ox, oy):
    fx = (p[0] - r["x"]) / r["w"]
    fy = (p[1] - r["y"]) / r["h"]
    return {"elementId": eid, "focus": 0, "gap": 4, "fixedPoint": [round(fx, 4), round(fy, 4)]}


DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def frac_index(i):
    """Excalidraw fractional index keys in increasing order: a0..az, b00..bzz."""
    if i < 62:
        return "a" + DIGITS[i]
    i -= 62
    return "b" + DIGITS[i // 62] + DIGITS[i % 62]


# --------------------------------------------------------------------------
# Checks

def check(doc, info):
    warn = []
    ids = [e["id"] for e in doc["elements"]]
    idset = set(ids)
    if len(ids) != len(idset):
        warn.append("duplicate ids")
    for e in doc["elements"]:
        for ref in [e.get("containerId"), e.get("frameId")] + \
                [(e.get(b) or {}).get("elementId") for b in ("startBinding", "endBinding")] + \
                [b["id"] for b in e["boundElements"]]:
            if ref and ref not in idset:
                warn.append(f"{e['id']}: missing reference {ref}")
        if e["type"] == "arrow" and not any(b["type"] == "text" for b in e["boundElements"]):
            warn.append(f"{e['id']}: arrow without a label")

    def rect(x, y, w, h, m=0):
        return (x - m, y - m, x + w + m, y + h + m)

    def overlap(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    def inside(a, b):
        return a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]

    def seg_hits(p, q, r):
        # Liang-Barsky clipping of segment p-q against rectangle r
        t0, t1 = 0.0, 1.0
        dx, dy = q[0] - p[0], q[1] - p[1]
        for pp, qq in ((-dx, p[0] - r[0]), (dx, r[2] - p[0]), (-dy, p[1] - r[1]), (dy, r[3] - p[1])):
            if pp == 0:
                if qq < 0:
                    return False
            else:
                t = qq / pp
                if pp < 0:
                    t0 = max(t0, t)
                else:
                    t1 = min(t1, t)
        return t0 < t1

    for geo in info:
        v = geo["view"]
        name = v["key"]
        frame = (0, 0, v["w"], v["h"])
        boxes = {it["id"]: rect(it["x"], it["y"], it["w"], it["h"]) for it, _ in geo["boxes"]}
        groups = {it["id"]: rect(it["x"], it["y"], it["w"], it["h"]) for it, _ in geo["groups"]}
        obstacles = []  # (name, rect) of text that nothing may cross
        for it, t in geo["boxes"]:
            if t is None:
                continue
            tw, th = t["width"], t["height"]
            room = it["w"] / 2 - 10 if it["shape"] == "diamond" else it["w"] - 24
            vroom = it["h"] / 2 - 10 if it["shape"] == "diamond" else it["h"] - 12
            if tw > room or th > vroom:
                warn.append(f"{name}.{it['id']}: text {tw:.0f}x{th:.0f} does not fit {room:.0f}x{vroom:.0f}")
        for it, t in geo["groups"]:
            tw, th = t["width"], t["height"]
            if tw > it["w"] - 20:
                warn.append(f"{name}.{it['id']}: group title too wide")
            tx = it["x"] + 5 if it["align"] == "left" else it["x"] + it["w"] - 5 - tw
            obstacles.append((f"title {it['id']}", rect(tx, it["y"] + 5, tw, th, 4)))
        for tid, t in geo["texts"]:
            ox, oy = LAYOUT[name]
            obstacles.append((f"text {tid}", rect(t["x"] - ox, t["y"] - oy, t["width"], t["height"], 4)))
        allr = list(boxes.items()) + list(groups.items()) + [(n, r) for n, r in obstacles]
        for n, r in allr:
            if not inside(r, frame):
                warn.append(f"{name}.{n}: outside its frame")
        bl = list(boxes.items())
        for i in range(len(bl)):
            for j in range(i + 1, len(bl)):
                if overlap(bl[i][1], bl[j][1]):
                    warn.append(f"{name}: boxes {bl[i][0]} and {bl[j][0]} overlap")
            for n, r in obstacles:
                if overlap(bl[i][1], r):
                    warn.append(f"{name}: box {bl[i][0]} overlaps {n}")
        labels = []
        for a, lp, lab, arr in geo["labels"]:
            lw, lh = text_size(a["label"], LABEL_FS)
            lr = (lp[0] - lw / 2 - 4, lp[1] - lh / 2 - 2, lp[0] + lw / 2 + 4, lp[1] + lh / 2 + 2)
            limit = max(0.7 * arr["width"], 11 * LABEL_FS)
            if lw > limit:
                warn.append(f"{name}: label '{a['label'][:30]}' {lw:.0f}px is wider than Excalidraw's wrap width {limit:.0f}px")
            labels.append((a, lr))
            for n, r in list(boxes.items()) + obstacles:
                if overlap(lr, r):
                    warn.append(f"{name}: label '{a['label'][:30]}' overlaps {n}")
            for n, r in groups.items():
                if overlap(lr, r) and not inside(lr, r):
                    warn.append(f"{name}: label '{a['label'][:30]}' crosses the border of {n}")
            if not inside(lr, frame):
                warn.append(f"{name}: label '{a['label'][:30]}' outside its frame")
            for p, q in geo["lines"]:
                if seg_hits(p, q, lr):
                    warn.append(f"{name}: label '{a['label'][:30]}' sits on a lifeline")
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                if overlap(labels[i][1], labels[j][1]):
                    warn.append(f"{name}: labels '{labels[i][0]['label'][:20]}' and '{labels[j][0]['label'][:20]}' overlap")
        for a, path in geo["segs"]:
            for k in range(len(path) - 1):
                p, q = path[k], path[k + 1]
                for n, r in boxes.items():
                    if n in (a["src"], a["dst"]):
                        continue
                    if seg_hits(p, q, (r[0] + 2, r[1] + 2, r[2] - 2, r[3] - 2)):
                        warn.append(f"{name}: arrow {a['src']}->{a['dst']} runs through {n}")
                for n, r in obstacles:
                    if seg_hits(p, q, r):
                        warn.append(f"{name}: arrow {a['src']}->{a['dst']} runs through {n}")
                for b, lr in labels:
                    if b is not a and seg_hits(p, q, lr):
                        warn.append(f"{name}: arrow {a['src']}->{a['dst']} runs through label '{b['label'][:30]}'")
    return warn


def main():
    doc, info = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    warnings = check(doc, info)
    arrows = sum(1 for e in doc["elements"] if e["type"] == "arrow")
    print(f"wrote {OUT} ({len(doc['elements'])} elements, {arrows} arrows)")
    for w in warnings:
        print("warning:", w)
    return 1 if warnings and "--strict" in sys.argv else 0


if __name__ == "__main__":
    sys.exit(main())
