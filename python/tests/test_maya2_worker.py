"""The Maya 2 worker's length limits. Needs mlx-audio, so it runs in the worker's environment:
`uv run --extra mlx pytest tests/test_maya2_worker.py`; elsewhere it is skipped. No model loads."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("mlx_audio")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))

import maya2


def test_short_input_gets_a_budget_in_proportion() -> None:
    text, frames = maya2.frame_budget("Hello there.", "en")
    assert frames == maya2.EXTRA_FRAMES + maya2.FRAMES_PER_CHARACTER * len(text)


def test_input_that_expands_heavily_is_clamped_to_the_ceiling() -> None:
    # A thousand digits are read one by one: about six thousand characters of words.
    text, frames = maya2.frame_budget("9" * 1000, "en")
    assert len(text) > 5 * 1000
    assert frames == maya2.MAX_FRAMES == 16_509


def test_input_that_expands_past_the_limit_is_refused_as_too_long() -> None:
    with pytest.raises(maya2.TooLong):
        maya2.frame_budget("9" * 2000, "en")
