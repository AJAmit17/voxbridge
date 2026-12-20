"""Measure Indic Parler-TTS on this machine through the worker's own loader and streaming.

Prints one JSON line per run: device, load time, time to first audio, real-time factor, memory.

    UV_PROJECT_ENVIRONMENT=.venv-parler uv run --extra parler python scripts/parler_probe.py \
        --text "नमस्ते, आज मौसम बहुत अच्छा है।" --voice Divya --warm --out /tmp/hi.wav
"""

import argparse
import ctypes
import json
import os
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))

import indic_parler

REPOSITORY = "ai4bharat/indic-parler-tts"
REVISION = "660bc53c64ae83150613264111708a0465211237"
DESCRIPTION_TOKENIZER = "google/flan-t5-large"
DESCRIPTION_TOKENIZER_REVISION = "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"


def footprint_mb() -> float:
    """Process footprint as macOS accounts it. Unlike resident size, it includes GPU buffers."""
    buf = (ctypes.c_uint64 * 32)()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if libproc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(buf)) != 0:
        raise OSError("proc_pid_rusage failed")
    # rusage_info_v0: 16-byte uuid (2 words), then 8-byte fields; phys_footprint is the 8th.
    return buf[9] / 1e6


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--text", action="append", required=True, help="repeat for more runs"
    )
    p.add_argument("--voice", required=True)
    p.add_argument("--instructions")
    p.add_argument("--out", help="WAV of the last run")
    p.add_argument(
        "--warm",
        action="store_true",
        help="generate once before timing, so the numbers exclude first-call setup",
    )
    args = p.parse_args()

    t0 = time.perf_counter()
    speaker = indic_parler.Speaker(
        argparse.Namespace(
            repository=REPOSITORY,
            revision=REVISION,
            description_tokenizer=DESCRIPTION_TOKENIZER,
            description_tokenizer_revision=DESCRIPTION_TOKENIZER_REVISION,
        )
    )
    load_s = time.perf_counter() - t0
    after_load_mb = footprint_mb()
    caption = indic_parler.description(args.voice, args.instructions)

    def run(text: str) -> tuple[float, float, bytes, int]:
        synthesis = speaker.speak(text, caption, indic_parler.step_budget(text))
        t0 = time.perf_counter()
        first, pcm = None, b""
        for chunk in synthesis:
            first = first or time.perf_counter() - t0
            pcm += chunk
        streamed_s = time.perf_counter() - t0
        synthesis.close()
        return first, streamed_s, pcm, synthesis.steps

    if args.warm:
        run(args.text[0])
    for text in args.text:
        first, streamed_s, pcm, steps = run(text)
        audio_s = len(pcm) / 2 / indic_parler.SAMPLE_RATE
        print(
            json.dumps(
                {
                    "device": speaker.device,
                    "voice": args.voice,
                    "characters": len(text),
                    "warm": args.warm,
                    "load_s": round(load_s, 2),
                    "time_to_first_audio_s": round(first, 3),
                    "stream_s": round(streamed_s, 2),
                    "audio_s": round(audio_s, 2),
                    "steps": steps,
                    # below 1.0 means faster than real time
                    "real_time_factor": round(streamed_s / audio_s, 3),
                    "footprint_after_load_mb": round(after_load_mb),
                    "footprint_now_mb": round(footprint_mb()),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if args.out:
        with wave.open(args.out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(indic_parler.SAMPLE_RATE)
            w.writeframes(pcm)


if __name__ == "__main__":
    main()
