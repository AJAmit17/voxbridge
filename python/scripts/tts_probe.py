"""Measure a text-to-speech model through mlx-audio on this machine.

Prints one JSON line: load time, time to first audio, real-time factor, memory.

    uv run --extra mlx python scripts/tts_probe.py maya-research/maya2-native \
        --text "नमस्ते, आज मौसम बहुत अच्छा है।" --lang hi --voice Ahana --out /tmp/hi.wav
"""

import argparse
import ctypes
import json
import os
import time

import mlx.core as mx
import numpy as np
from mlx_audio.audio_io import write
from mlx_audio.tts.utils import load


def footprint_gb() -> float:
    """Process footprint as macOS accounts it. Unlike resident size, it includes Metal buffers."""
    buf = (ctypes.c_uint64 * 32)()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if libproc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(buf)) != 0:
        raise OSError("proc_pid_rusage failed")
    # rusage_info_v0: 16-byte uuid (2 words), then 8-byte fields; phys_footprint is the 8th.
    return buf[9] / 1e9


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("--text", required=True)
    p.add_argument("--lang")
    p.add_argument("--voice")
    p.add_argument("--out")
    p.add_argument(
        "--interval", type=float, default=0.32, help="streaming chunk length, seconds"
    )
    p.add_argument(
        "--warm",
        action="store_true",
        help="generate once before timing, so the numbers exclude first-call setup",
    )
    args = p.parse_args()

    t0 = time.perf_counter()
    model = load(args.model)
    load_s = time.perf_counter() - t0
    after_load_gb = footprint_gb()

    kwargs = {"stream": True, "streaming_interval": args.interval}
    if args.lang:
        kwargs["lang_code"] = args.lang
    if args.voice:
        kwargs["voice"] = args.voice

    if args.warm:
        for _ in model.generate(args.text, **kwargs):
            pass

    chunks, first_audio_s, sample_rate = [], None, None
    t0 = time.perf_counter()
    for chunk in model.generate(args.text, **kwargs):
        if first_audio_s is None:
            first_audio_s = time.perf_counter() - t0
        chunks.append(np.asarray(chunk.audio))
        sample_rate = chunk.sample_rate
    gen_s = time.perf_counter() - t0

    audio = np.concatenate(chunks)
    audio_s = len(audio) / sample_rate
    if args.out:
        write(args.out, audio, sample_rate)

    print(
        json.dumps(
            {
                "model": args.model,
                "lang": args.lang,
                "voice": args.voice,
                "warm": args.warm,
                "load_s": round(load_s, 2),
                "time_to_first_audio_s": round(first_audio_s, 3),
                "generate_s": round(gen_s, 2),
                "audio_s": round(audio_s, 2),
                # below 1.0 means faster than real time
                "real_time_factor": round(gen_s / audio_s, 3),
                "footprint_after_load_gb": round(after_load_gb, 2),
                "footprint_after_generate_gb": round(footprint_gb(), 2),
                "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 2),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
