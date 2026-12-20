"""Error counts per utterance, corpus rates over many, and bootstrap intervals."""

import random
import statistics
from dataclasses import dataclass

import jiwer

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0


@dataclass(frozen=True)
class Counts:
    """Edits against one reference: words, and characters with spaces removed."""

    word_errors: int
    words: int
    char_errors: int
    chars: int


def counts(reference: str, hypothesis: str) -> Counts:
    """Edit counts of `hypothesis` against `reference`, both already normalised.

    Character error rate ignores spaces, so a word split or joined differently is not charged
    there; word error rate charges it.
    """
    if not reference.strip():
        raise ValueError("an empty reference cannot be scored")
    ref_chars = "".join(reference.split())
    hyp_chars = "".join(hypothesis.split())
    if hypothesis.strip():
        w = jiwer.process_words(reference, hypothesis)
        word_errors = w.substitutions + w.deletions + w.insertions
    else:
        word_errors = len(reference.split())
    if hyp_chars:
        c = jiwer.process_characters(ref_chars, hyp_chars)
        char_errors = c.substitutions + c.deletions + c.insertions
    else:
        char_errors = len(ref_chars)
    return Counts(word_errors, len(reference.split()), char_errors, len(ref_chars))


def ratio(numerators: list[float], denominators: list[float]) -> float | None:
    """Corpus-level rate: total over total, so long utterances weigh more."""
    total = sum(denominators)
    return sum(numerators) / total if total else None


def bootstrap(
    numerators: list[float], denominators: list[float]
) -> tuple[float, float] | None:
    """95% percentile interval of `ratio`, resampling utterances with replacement."""
    n = len(numerators)
    if n == 0:
        return None
    rng = random.Random(BOOTSTRAP_SEED)
    rates = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        picks = [rng.randrange(n) for _ in range(n)]
        den = sum(denominators[i] for i in picks)
        if den:
            rates.append(sum(numerators[i] for i in picks) / den)
    rates.sort()
    if not rates:
        return None
    return rates[int(0.025 * (len(rates) - 1))], rates[int(0.975 * (len(rates) - 1))]


def percentiles(values: list[float]) -> dict[str, float] | None:
    """Median and 95th percentile (linear interpolation between ranks)."""
    if not values:
        return None
    if len(values) == 1:
        return {"p50": values[0], "p95": values[0]}
    return {
        "p50": statistics.median(values),
        "p95": statistics.quantiles(values, n=20, method="inclusive")[18],
    }
