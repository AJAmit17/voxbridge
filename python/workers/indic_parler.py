"""VoxBridge worker for Indic Parler-TTS on PyTorch: one model, one process, loopback only.

The core starts it (see the command in models/indic-parler-tts.toml) and talks to it over HTTP,
as protocol.py describes: a secret on standard input, the port reported on standard output, the
secret on every request.

- GET /health: 200 once the model is loaded and warmed up. The port opens only then.
- POST /v1/audio/speech: JSON `input`, `voice` (a speaker the model was trained on, by name),
  `instructions` (how to speak; optional), `response_format` (`pcm` only). `language` is
  ignored: the model reads the language from the script of `input`. Streams 44.1 kHz 16-bit mono
  PCM, the codec's own rate, as it is decoded; when the client goes away, generation stops at the
  next chunk. A stream that reaches the length limit below ends without its terminating chunk, so
  the core reports a failure rather than serving cut-off speech as complete.

The model is steered by a description of the voice in words. This worker writes it as
"<voice>'s voice. <instructions>", with a default delivery when there are no instructions.

It runs on CUDA if there is one, else Apple's GPU (MPS), else the CPU, chosen once at start.
It exits when its standard input reaches end of file (the core is gone) and on SIGTERM.
"""

import argparse
import os
import select
import socket
import sys
import threading
import time
from http.server import HTTPServer
from queue import Queue

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
import protocol
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer, StoppingCriteriaList
from transformers.generation.streamers import BaseStreamer

SAMPLE_RATE = 44_100
# The codec turns each frame of codes into 512 samples; one frame is generated per step.
HOP = 512
STEPS_PER_SECOND = SAMPLE_RATE / HOP
# Steps per streamed chunk: half a second of audio, and how often a departed client is noticed.
PLAY_STEPS = 43
# Frames of codes decoded on each side of a chunk's own. With 12, a chunk's audio equals that of
# decoding the whole utterance at once to 1e-6 (measured); with 4 it was off by 0.04.
CONTEXT_FRAMES = 12
# The longest speech one request may produce grows with the input: Hindi and Kannada read at
# about 0.09 s a character (56 characters in about 5 s); 0.2 s leaves room for slow delivery.
# No request gets more than the checkpoint's own generation limit (generation_config.max_length,
# 2610 steps, of which 9 are the start token and the codebooks' delay): 30 s.
SECONDS_PER_CHARACTER = 0.2
EXTRA_SECONDS = 3
MAX_STEPS = 2600
# Input that would take far longer than 30 s to say is refused before any generation, rather
# than failing at the limit after minutes of work.
MAX_INPUT_CHARACTERS = 300
DEFAULT_DELIVERY = "A moderate pace and pitch, close-sounding, with very clear audio and no background noise."


class Refused(ValueError):
    """Input the worker will not speak, with the protocol's rejection code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def step_budget(text: str) -> int:
    """The most generation steps `text` may take. Raises `Refused` for text that is too long."""
    if len(text) > MAX_INPUT_CHARACTERS:
        raise Refused(
            "input_too_long",
            f"input has {len(text)} characters, over {MAX_INPUT_CHARACTERS}",
        )
    seconds = EXTRA_SECONDS + SECONDS_PER_CHARACTER * len(text)
    return min(MAX_STEPS, round(seconds * STEPS_PER_SECOND))


def description(voice: object, instructions: object) -> str:
    """The text the model is steered by. Raises `Refused` for a voice that is not a name."""
    # The core sends only names from the manifest; anything else would be text in the
    # description that no client wrote as instructions.
    if not isinstance(voice, str) or not voice.isalpha():
        raise Refused("invalid_input", "`voice` must be a speaker's name")
    if instructions is not None and not isinstance(instructions, str):
        raise Refused("invalid_input", "`instructions` must be text")
    return (
        f"{voice}'s voice. {instructions.strip() if instructions else DEFAULT_DELIVERY}"
    )


def log(message: str) -> None:
    try:
        print(message, file=sys.stderr, flush=True)
    except OSError:
        pass  # the core read our stderr, so it may be gone too


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Speaker:
    """The model, its two tokenizers, and the device they run on."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.device = best_device()
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(
            args.repository, revision=args.revision
        ).to(self.device)
        self.model.eval()
        if self.model.config.sampling_rate != SAMPLE_RATE:
            raise SystemExit(
                f"model samples at {self.model.config.sampling_rate} Hz, not {SAMPLE_RATE}"
            )
        self.prompt_tokenizer = AutoTokenizer.from_pretrained(
            args.repository, revision=args.revision
        )
        # The card loads it from the text encoder's name, at whatever revision is newest.
        self.description_tokenizer = AutoTokenizer.from_pretrained(
            args.description_tokenizer, revision=args.description_tokenizer_revision
        )

    def speak(self, text: str, caption: str, max_steps: int) -> "Synthesis":
        return Synthesis(self, text, caption, max_steps)


class Finished(Exception):
    """Raised by `Streamer.end` once the last audio is out, to leave `generate` there."""


class Streamer(BaseStreamer):
    """Audio from the codes as they are generated, decoding only what is new.

    parler-tts's own streamer decodes all the audio so far at every chunk, and its `generate`
    decodes all of it again at the end. On Apple's GPU one decode of 30 s took 4.9 s and 5.5 GB,
    so both grew with the length of the speech. Here a chunk decodes its own frames with
    `CONTEXT_FRAMES` on each side, and the final decode is skipped: `end` raises `Finished`,
    which `transformers` 4.46.1's sampling loop lets out of `generate` just before it.
    """

    def __init__(self, model, device: str) -> None:
        self.decoder = model.decoder
        self.codec = model.audio_encoder
        self.config = model.generation_config
        self.device = device
        self.steps = None  # (codebooks, steps) of token ids, on the CPU
        self.sent = 0  # frames whose audio is out
        self.audio: Queue = Queue()  # float arrays, then None

    def put(self, value: torch.Tensor) -> None:
        if self.steps is None:
            self.steps = value  # the start tokens, (codebooks, 1)
        else:
            self.steps = torch.cat([self.steps, value[:, None]], dim=-1)
        if self.steps.shape[-1] % PLAY_STEPS == 0:
            self._decode(final=False)

    def end(self) -> None:
        if self.steps is not None:
            self._decode(final=True)
        raise Finished

    def _frames(self) -> torch.Tensor:
        """Codes of each frame so far, (1, codebooks, frames): the steps with the codebooks'
        delay undone, as parler-tts's streamer does it."""
        config, steps = self.config, self.steps
        _, pattern = self.decoder.build_delay_pattern_mask(
            steps[:, :1],
            bos_token_id=config.bos_token_id,
            pad_token_id=config.decoder_start_token_id,
            max_length=steps.shape[-1],
        )
        steps = self.decoder.apply_delay_pattern_mask(steps, pattern)
        keep = (pattern != config.bos_token_id) & (pattern != config.pad_token_id)
        return steps[keep].reshape(1, self.decoder.num_codebooks, -1)

    def _decode(self, final: bool) -> None:
        frames = self._frames()
        # Codes past the codebook (end of speech, padding) end the frames that can be decoded.
        whole = (frames[0] < self.codec.config.codebook_size).all(dim=0)
        ready = int(whole.long().cumprod(0).sum())
        # Until the end, the last frames wait for the context after them.
        upto = ready if final else ready - CONTEXT_FRAMES
        if upto <= self.sent:
            return
        start = max(0, self.sent - CONTEXT_FRAMES)
        window = frames[..., start : min(ready, upto + CONTEXT_FRAMES)].to(self.device)
        audio = self.codec.decode(audio_codes=window).audio_values.reshape(-1)
        audio = audio[(self.sent - start) * HOP : (upto - start) * HOP]
        self.audio.put(audio.float().cpu().numpy())
        self.sent = upto


class Synthesis:
    """One generation, on a thread of its own, as 16-bit PCM chunks while it is decoded.

    Iterate for the audio, which ends with `RuntimeError` if generation failed; `stop()` ends
    generation at the next step; `close()` stops it and waits for the thread. `reached_limit` tells, once iteration ends, whether generation was cut
    off by `max_steps` rather than finished by the model.
    """

    def __init__(
        self, speaker: Speaker, text: str, caption: str, max_steps: int
    ) -> None:
        self.max_steps = max_steps
        self.steps = 0
        self.failed = False
        self._stop = threading.Event()
        self._cut_short = False  # generation ended because of `stop()`
        device = speaker.device
        described = speaker.description_tokenizer(caption, return_tensors="pt").to(
            device
        )
        prompt = speaker.prompt_tokenizer(text, return_tensors="pt").to(device)
        self._streamer = Streamer(speaker.model, device)
        kwargs = {
            "input_ids": described.input_ids,
            "attention_mask": described.attention_mask,
            "prompt_input_ids": prompt.input_ids,
            "prompt_attention_mask": prompt.attention_mask,
            "streamer": self._streamer,
            "max_new_tokens": max_steps,
            "stopping_criteria": StoppingCriteriaList([self._count_or_stop]),
        }
        self._thread = threading.Thread(
            target=self._generate, args=(speaker.model, kwargs), daemon=True
        )
        self._thread.start()

    def _count_or_stop(self, input_ids: torch.Tensor, scores, **kwargs) -> torch.Tensor:
        # Called after every step; `input_ids` holds the start token and each step so far.
        self.steps = input_ids.shape[-1] - 1
        self._cut_short = self._stop.is_set()
        return torch.full(
            (input_ids.shape[0],),
            self._cut_short,
            dtype=torch.bool,
            device=input_ids.device,
        )

    def _generate(self, model, kwargs: dict) -> None:
        finished = False
        try:
            with torch.inference_mode():
                model.generate(**kwargs)
        except Finished:
            finished = True
        finally:
            # Any other exception goes on to the thread's hook, which logs it; the request,
            # waiting for audio, learns that generation failed.
            self.failed = not finished
            self._streamer.audio.put(None)

    def __iter__(self):
        while (audio := self._streamer.audio.get()) is not None:
            yield np.clip(audio * 32768.0, -32768, 32767).astype("<i2").tobytes()
        if self.failed:
            raise RuntimeError("generation failed")

    @property
    def reached_limit(self) -> bool:
        return not self._cut_short and self.steps >= self.max_steps

    def stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        self.stop()
        self._thread.join()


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
    speaker: Speaker  # set in main

    def get(self, path: str) -> None:
        if path == "/health":
            self.send_json(200, {"status": "ok"})
        else:
            self.error(404, "not found")

    def post(self, path: str, request: dict) -> None:
        if path != "/v1/audio/speech":
            return self.error(404, "not found")
        text = request.get("input")
        if not isinstance(text, str) or not text.strip():
            return self.error(400, "`input` must be text", code="invalid_input")
        if request.get("response_format", "pcm") != "pcm":
            return self.error(400, "only response_format pcm is supported")
        # The core sends a stored voice only to a model that declares cloning; this one cannot.
        if "reference" in request:
            return self.error(400, "this model does not speak in stored voices")
        try:
            max_steps = step_budget(text)
            caption = description(request.get("voice"), request.get("instructions"))
        except Refused as e:
            log(f"refused input: {e}")
            return self.error(400, str(e), code=e.code)

        started = time.monotonic()
        synthesis = self.speaker.speak(text, caption, max_steps)
        try:
            stream(self, synthesis)
        finally:
            synthesis.close()
        log(
            f"spoke {len(text)} characters ({request.get('voice')}) in "
            f"{time.monotonic() - started:.2f} s: {synthesis.steps} of {max_steps} steps"
        )

    def log_message(self, format: str, *args) -> None:
        log(format % args)


def stream(handler: protocol.Handler, synthesis) -> None:
    """Send `synthesis`'s chunks as they come. Stops it when the client goes away, and ends the
    stream as failed when it reached its length limit or broke off."""
    chunks = iter(synthesis)
    try:
        # Generation errors before the first chunk become a proper error response.
        chunk = next(chunks, None)
    except RuntimeError:
        return handler.error(500, "generation failed")
    if chunk is None:
        return handler.error(500, "no audio generated")
    sent = 0
    try:
        handler.start_stream("audio/pcm")
        while chunk is not None:
            handler.write_chunk(chunk)
            sent += len(chunk) // 2
            if client_gone(handler.connection):
                synthesis.stop()
                log(
                    f"client went away after {sent / SAMPLE_RATE:.2f} s of audio; stopped"
                )
                return
            chunk = next(chunks, None)
    except RuntimeError:
        log(f"generation failed after {sent / SAMPLE_RATE:.2f} s of audio")
        return
    except OSError as e:
        # Gone, or stopped reading for longer than the write timeout.
        synthesis.stop()
        log(f"client went away ({e!r}); stopped")
        return
    if synthesis.reached_limit:
        log(
            f"stopped at the limit of {synthesis.max_steps} steps ({sent / SAMPLE_RATE:.2f} s); "
            "ending the stream as failed"
        )
        return
    handler.end_stream()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repository", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument(
        "--description-tokenizer",
        required=True,
        help="repository of the text encoder's tokenizer, which reads the voice description",
    )
    p.add_argument("--description-tokenizer-revision", required=True)
    args = p.parse_args()

    secret = protocol.read_secret()
    protocol.exit_with_core(before_exit=lambda: log("core is gone; exiting"))
    started = time.monotonic()
    speaker = Speaker(args)
    log(
        f"loaded {args.repository}@{args.revision} on {speaker.device} "
        f"in {time.monotonic() - started:.1f} s"
    )
    # The first generation sets up the device's kernels; do it before reporting ready.
    warm_up = speaker.speak(
        "Ready.", description("Mary", None), round(STEPS_PER_SECOND)
    )
    for _ in warm_up:
        pass
    warm_up.close()
    log(f"ready after {time.monotonic() - started:.1f} s")
    Handler.speaker = speaker
    # One request at a time: the model generates one utterance at a time.
    # ponytail: a local process that keeps opening idle connections can hold the one thread for
    # up to the read timeout each time; it still gets nothing without the secret.
    protocol.serve(HTTPServer, Handler, secret)


if __name__ == "__main__":
    main()
