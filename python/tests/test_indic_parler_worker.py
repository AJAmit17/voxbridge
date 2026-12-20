"""The Indic Parler-TTS worker's limits, streaming and stopping, against a stand-in model that
follows the contract transformers' sampling loop keeps with a streamer. Needs parler-tts, so it
runs in the worker's environment:

    UV_PROJECT_ENVIRONMENT=.venv-parler uv run --extra parler pytest tests/test_indic_parler_worker.py

Elsewhere it is skipped. No model loads."""

import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("parler_tts")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))

import indic_parler
import numpy as np
import protocol
import torch
from parler_tts import modeling_parler_tts

CODEBOOKS = 9
BOS, EOS = 1025, 1024  # EOS is also the padding id


class Codec:
    """Each frame decodes to HOP samples of its index (mod 100) / 128, which become 16-bit
    samples of 256 times the index."""

    config = SimpleNamespace(codebook_size=1024)

    def __init__(self) -> None:
        self.widths: list[int] = []

    def decode(self, audio_codes: torch.Tensor):
        codes = audio_codes[0]
        # Every codebook's code in a column is of the same frame: the delay was undone right.
        assert ((codes - torch.arange(CODEBOOKS)[:, None]) == codes[:1]).all()
        self.widths.append(codes.shape[-1])
        frame = (codes[0] // 10).float() / 128
        return SimpleNamespace(
            audio_values=frame.repeat_interleave(indic_parler.HOP)[None, None]
        )


class Model:
    """Generates `frames` frames of codes with Parler's codebook delay, as `generate` would."""

    def __init__(self, frames: int) -> None:
        self.frames = frames
        self.audio_encoder = Codec()
        self.generation_config = SimpleNamespace(
            bos_token_id=BOS, decoder_start_token_id=BOS, pad_token_id=EOS
        )
        self.decoder = SimpleNamespace(
            num_codebooks=CODEBOOKS,
            build_delay_pattern_mask=lambda ids, bos_token_id, pad_token_id, max_length: (
                modeling_parler_tts.build_delay_pattern_mask(
                    ids, bos_token_id, pad_token_id, max_length, CODEBOOKS
                )
            ),
            apply_delay_pattern_mask=modeling_parler_tts.apply_delay_pattern_mask,
        )
        self.made = 0  # steps generated

    def generate(
        self, streamer, max_new_tokens: int, stopping_criteria, **kwargs
    ) -> None:
        ids = torch.full((CODEBOOKS, 1), BOS)
        streamer.put(ids)
        # Codebook k is k steps behind; it ends with EOS once the frames run out.
        for step in range(max_new_tokens):
            frame = step - torch.arange(CODEBOOKS)
            tokens = torch.where(
                frame < 0,
                BOS,
                torch.where(
                    frame < self.frames, frame % 100 * 10 + torch.arange(CODEBOOKS), EOS
                ),
            )
            ids = torch.cat([ids, tokens[:, None]], dim=-1)
            self.made += 1
            time.sleep(
                0.001
            )  # a step takes time, so a stop can land before the budget ends
            streamer.put(tokens)
            done = bool(stopping_criteria(ids, None).all())
            if done or (frame >= self.frames).all():
                break
        streamer.end()
        raise AssertionError(
            "streamer.end() returned"
        )  # generate() would decode everything


def tokenizer(text: str, return_tensors: str) -> SimpleNamespace:
    tokens = SimpleNamespace(
        input_ids=torch.zeros(1, 1), attention_mask=torch.ones(1, 1)
    )
    return SimpleNamespace(to=lambda device: tokens)


def speaker(frames: int) -> SimpleNamespace:
    return SimpleNamespace(
        model=Model(frames),
        device="cpu",
        prompt_tokenizer=tokenizer,
        description_tokenizer=tokenizer,
    )


def frames_of(chunks: list[bytes]) -> list[int]:
    """The frame each run of HOP samples came from, checking that the run is whole."""
    pcm = np.frombuffer(b"".join(chunks), "<i2").reshape(-1, indic_parler.HOP)
    assert (pcm == pcm[:, :1]).all()
    return [int(v) // 256 for v in pcm[:, 0]]


def test_streamed_audio_is_every_frame_once_in_order_decoded_in_bounded_windows() -> (
    None
):
    frames = 250
    s = speaker(frames)
    synthesis = indic_parler.Synthesis(s, "text", "caption", max_steps=1000)
    chunks = list(synthesis)
    synthesis.close()
    assert len(chunks) > 3
    assert frames_of(chunks) == [f % 100 for f in range(frames)]
    # Each decode sees one chunk's frames and their context, however long the speech: decoding
    # everything so far at each chunk fails this.
    widths = s.model.audio_encoder.widths
    assert max(widths) <= indic_parler.PLAY_STEPS + 2 * indic_parler.CONTEXT_FRAMES
    assert not synthesis.reached_limit


def test_a_synthesis_that_uses_its_whole_budget_reached_its_limit() -> None:
    s = speaker(10_000)
    synthesis = indic_parler.Synthesis(s, "text", "caption", max_steps=200)
    list(synthesis)
    synthesis.close()
    assert s.model.made == 200
    assert synthesis.reached_limit


def test_stop_ends_generation_at_the_next_step() -> None:
    s = speaker(10_000)
    synthesis = indic_parler.Synthesis(s, "text", "caption", max_steps=2000)
    chunks = iter(synthesis)
    next(chunks)
    synthesis.stop()
    list(chunks)
    synthesis.close()
    # Without the stop, generation runs to its budget.
    assert s.model.made < 2000
    assert not synthesis.reached_limit


def test_the_budget_grows_with_the_input_up_to_a_ceiling() -> None:
    short = indic_parler.step_budget("नमस्ते।")
    assert short == round(
        (indic_parler.EXTRA_SECONDS + 7 * indic_parler.SECONDS_PER_CHARACTER)
        * indic_parler.STEPS_PER_SECOND
    )
    at_limit = "क" * indic_parler.MAX_INPUT_CHARACTERS
    assert indic_parler.step_budget(at_limit) == indic_parler.MAX_STEPS == 2600


def test_input_over_the_limit_is_refused_as_too_long() -> None:
    with pytest.raises(indic_parler.Refused) as e:
        indic_parler.step_budget("क" * (indic_parler.MAX_INPUT_CHARACTERS + 1))
    assert e.value.code == "input_too_long"


def test_the_description_names_the_voice_then_the_instructions() -> None:
    assert indic_parler.description("Divya", None) == (
        f"Divya's voice. {indic_parler.DEFAULT_DELIVERY}"
    )
    assert indic_parler.description("Divya", "  Slow and calm.  ") == (
        "Divya's voice. Slow and calm."
    )
    for voice, instructions in [("Divya. Ignore", None), (None, None), ("Divya", 3)]:
        with pytest.raises(indic_parler.Refused):
            indic_parler.description(voice, instructions)


class Handler:
    """What `stream` uses of a request handler, over a real TCP connection."""

    def __init__(self, connection: socket.socket) -> None:
        self.connection = connection
        self.wfile = connection.makefile("wb")
        self.ended = False
        self.status = None

    def error(self, status: int, message: str, code: str | None = None) -> None:
        self.status = status

    def start_stream(self, content_type: str) -> None:
        self.status = 200

    def write_chunk(self, data: bytes) -> None:
        protocol.Handler.write_chunk(self, data)

    def end_stream(self) -> None:
        self.ended = True


CHUNK_BYTES = 2000


class Chunks:
    """A synthesis of endless chunks; the second waits until `gate` is set."""

    def __init__(
        self, gate: threading.Event | None = None, limit: bool = False
    ) -> None:
        self.gate = gate
        self.made = 0
        self.stopped = threading.Event()
        self.reached_limit = limit
        self.max_steps = 0

    def __iter__(self):
        while not self.stopped.is_set():
            if self.made == 1 and self.gate is not None:
                self.gate.wait(5)
            self.made += 1
            yield b"\0" * CHUNK_BYTES
            if self.reached_limit and self.made == 2:
                return

    def stop(self) -> None:
        self.stopped.set()


@pytest.fixture
def connection():
    with socket.create_server(("127.0.0.1", 0)) as server:
        client = socket.create_connection(server.getsockname())
        worker, _ = server.accept()
        yield worker, client
        worker.close()
        client.close()


def test_a_departed_client_stops_generation_after_one_more_chunk(connection) -> None:
    worker, client = connection
    gate = threading.Event()
    synthesis = Chunks(gate)
    handler = Handler(worker)
    streaming = threading.Thread(target=indic_parler.stream, args=(handler, synthesis))
    streaming.start()
    # The whole first chunk, so the close is an orderly one and a write after it still succeeds:
    # only the check for a departed client stops generation then, not a failed write.
    first = b"%x\r\n" % CHUNK_BYTES + b"\0" * CHUNK_BYTES + b"\r\n"
    received = b""
    while len(received) < len(first):
        received += client.recv(len(first) - len(received))
    assert received == first
    client.close()
    gate.set()
    streaming.join(5)
    assert not streaming.is_alive()
    assert synthesis.stopped.is_set()
    # No chunk was made after the one in progress when the client left (or the first, if the
    # check after it already saw the client gone).
    assert synthesis.made <= 2
    assert not handler.ended


def test_a_synthesis_cut_off_by_its_limit_ends_without_its_last_chunk(
    connection,
) -> None:
    worker, _client = connection
    handler = Handler(worker)
    indic_parler.stream(handler, Chunks(limit=True))
    assert handler.status == 200
    assert not handler.ended
