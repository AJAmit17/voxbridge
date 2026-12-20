"""Google FLEURS test split: download at a pinned revision, choose utterances, extract them.

Licence CC-BY-4.0 (the dataset card's `license: cc-by-4.0`; not gated), checked 2026-12-20.
Files are fetched over plain HTTPS from the Hugging Face `resolve` URLs, which needs no
Hugging Face library (its Xet downloads stall on some networks).
"""

import csv
import hashlib
import re
import struct
import sys
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DATASET = "google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LICENSE = "CC-BY-4.0"
SPLIT = "test"
LOCALES = {
    "hi": "hi_in",
    "kn": "kn_in",
    "ta": "ta_in",
    "te": "te_in",
    "ml": "ml_in",
    "en": "en_us",
}
SELECTION = (
    "One recording per sentence (the first row for each sentence id in the split's TSV), "
    "sentences whose raw transcription contains no digit, ordered by the SHA-256 of the "
    "sentence id; the first N in that order, carried on past N until N of the chosen are no longer than the shortest `max_audio_seconds` of the models in the run, so the subset every model can take still holds N. The same sentence ids are therefore chosen "
    "across languages where they pass the digit filter."
)
# ponytail: sentences with numbers are left out rather than verbalised per language, so the
# benchmark says nothing about how models handle numbers.
DIGIT = re.compile(r"\d")  # any Unicode decimal digit, any numeral system


@dataclass(frozen=True)
class Utterance:
    dataset: str
    revision: str
    language: str
    utterance: str  # the recording's file name without extension
    sentence: str  # FLEURS sentence id, shared by every recording of the sentence
    text: str  # raw_transcription: the reference, before normalisation
    path: Path
    seconds: float


@dataclass(frozen=True)
class Pool:
    """What selection saw in one language: the counts the report states."""

    sentences: int
    with_digits: int
    selected: list[Utterance]


def url(path: str) -> str:
    return f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{path}"


def download(source: str, dest: Path) -> Path:
    """Fetch `source` to `dest` once, resuming a partial download."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(source, headers={"User-Agent": "voxbridge-bench"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(request, timeout=60) as response:
        mode = "ab" if have and response.status == 206 else "wb"
        print(f"downloading {source}", file=sys.stderr)
        with part.open(mode) as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
    part.rename(dest)
    return dest


def rows(tsv: Path) -> list[list[str]]:
    with tsv.open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def choose(
    table: list[list[str]], n: int, max_seconds: float | None = None
) -> tuple[list[list[str]], int, int]:
    """The rows to use, the number of distinct sentences, and how many had digits.

    With `max_seconds`, rows are taken until `n` of them last no longer than that (lengths from
    the TSV's sample count at FLEURS' 16 kHz).
    """
    first: dict[str, list[str]] = {}
    for row in table:
        first.setdefault(row[0], row)
    clean = [row for row in first.values() if not DIGIT.search(row[2])]
    clean.sort(key=lambda row: hashlib.sha256(row[0].encode()).hexdigest())
    chosen, short = [], 0
    for row in clean:
        if short == n:
            break
        chosen.append(row)
        short += max_seconds is None or int(row[5]) / 16000 <= max_seconds
    return chosen, len(first), len(first) - len(clean)


def prepare(
    language: str, n: int, root: Path, max_seconds: float | None = None
) -> Pool:
    """Download what `language` needs and return its utterances (see `choose`)."""
    locale = LOCALES[language]
    base = root / "google-fleurs" / REVISION / locale
    table = rows(download(url(f"data/{locale}/{SPLIT}.tsv"), base / f"{SPLIT}.tsv"))
    chosen, sentences, with_digits = choose(table, n, max_seconds)
    audio = base / SPLIT
    missing = {row[1] for row in chosen if not (audio / row[1]).exists()}
    if missing:
        archive = download(
            url(f"data/{locale}/audio/{SPLIT}.tar.gz"), base / f"{SPLIT}.tar.gz"
        )
        audio.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if member.isfile() and name in missing:
                    data = tar.extractfile(member)
                    assert data is not None
                    (audio / name).write_bytes(data.read())
                    missing.discard(name)
        if missing:
            raise RuntimeError(f"{len(missing)} {locale} recordings not in the archive")
    selected = [
        Utterance(
            DATASET,
            REVISION,
            language,
            Path(row[1]).stem,
            row[0],
            row[2],
            audio / row[1],
            wav_seconds(audio / row[1]),
        )
        for row in chosen
    ]
    return Pool(sentences, with_digits, selected)


def wav_seconds(path: Path) -> float:
    """Length of a RIFF WAVE file of any sample format (FLEURS' are 32-bit float, which the
    standard library's `wave` refuses)."""
    with path.open("rb") as f:
        if f.read(12)[8:] != b"WAVE":
            raise ValueError(f"{path} is not a WAVE file")
        byte_rate = None
        while header := f.read(8):
            chunk, size = header[:4], struct.unpack("<I", header[4:])[0]
            if chunk == b"fmt ":
                byte_rate = struct.unpack("<I", f.read(size)[8:12])[0]
            elif chunk == b"data" and byte_rate:
                return size / byte_rate
            else:
                f.seek(size + (size & 1), 1)
    raise ValueError(f"{path} has no fmt and data chunks")
