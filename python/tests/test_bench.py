"""The benchmark's model-free parts: normalisation, error rates, the resume cache, report
assembly. Fast; no server, no dataset."""

import json
from pathlib import Path

import pytest

from bench import cache, report, run, scoring
from bench.fleurs import Utterance, choose, wav_seconds
from bench.normalize import RULES, foreign_script_rate, normalize

ZWJ, ZWNJ = "\u200d", "\u200c"


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        # Hindi: danda and comma go, matras and anusvara stay, Devanagari digits become ASCII.
        ("hi", "नमस्ते, दुनिया! यह हिंदी है।", "नमस्ते दुनिया यह हिंदी है"),
        ("hi", "सन् २०२१ में", "सन् 2021 में"),
        ("hi", f"क्{ZWJ}ष और क{ZWNJ}ख", "क्ष और कख"),
        # Nukta and candrabindu fold away: precomposed, decomposed, and kept-composed forms.
        ("hi", "\u0958 \u0915\u093c \u0929 जहाज़ों", "क क न जहाजों"),
        ("hi", "हालाँकि पहुँच", "हालांकि पहुंच"),
        ("hi", "(लंबी पैदल यात्रा)", "लंबी पैदल यात्रा"),
        # Kannada
        ("kn", "ಕನ್ನಡ ಭಾಷೆ.", "ಕನ್ನಡ ಭಾಷೆ"),
        ("kn", "೧೨ ಜನ", "12 ಜನ"),
        ("kn", f"ಕ{ZWNJ}ನ್ನಡ", "ಕನ್ನಡ"),
        # Tamil: Tamil digits are decimal (Nd); the number sign for ten is not (No).
        ("ta", "வணக்கம்! எப்படி இருக்கிறீர்கள்?", "வணக்கம் எப்படி இருக்கிறீர்கள்"),
        ("ta", "௧௨ பேர் ௰", "12 பேர்"),
        # Telugu
        ("te", "తెలుగు, భాష", "తెలుగు భాష"),
        ("te", "౩ రోజులు", "3 రోజులు"),
        # Malayalam: a chillu spelled with ZWJ becomes the atomic letter.
        ("ml", f"അവന്{ZWJ}", "അവൻ"),
        ("ml", "അവൻ.", "അവൻ"),
        ("ml", "൧ ദിവസം", "1 ദിവസം"),
        # English: case, apostrophes, dashes, combining accents.
        ("en", "Don't STOP—now!", "dont stop now"),
        ("en", "a well-known  “fact”", "a well known fact"),
        ("en", "cafe\u0301", "café"),
        ("en", "It’s 3 o’clock", "its 3 oclock"),
    ],
)
def test_normalize(language: str, text: str, expected: str) -> None:
    assert normalize(text, language) == expected


def test_nukta_is_hindi_only() -> None:
    assert normalize("ಜ಼", "kn") == "ಜ಼"


def test_malayalam_chillu_forms_agree() -> None:
    assert normalize(f"അവന്{ZWJ}", "ml") == normalize("അവൻ", "ml")


def test_every_language_has_a_written_rule() -> None:
    assert set(RULES) == {"hi", "kn", "ta", "te", "ml", "en"}
    assert all("NFC" in rule and "digit" in rule for rule in RULES.values())


def test_foreign_script_rate() -> None:
    assert foreign_script_rate("नमस्ते", "hi") == 0
    assert foreign_script_rate("ab नम", "hi") == pytest.approx(2 / 4)
    assert foreign_script_rate("hello", "en") == 0
    assert foreign_script_rate("", "hi") is None


def test_counts_words_and_characters() -> None:
    c = scoring.counts("a b c", "a x c")
    assert (c.word_errors, c.words, c.char_errors, c.chars) == (1, 3, 1, 3)


def test_character_errors_ignore_spaces() -> None:
    # A compound written as one word: two word errors, no character errors.
    c = scoring.counts("ab cd", "abcd")
    assert (c.word_errors, c.words, c.char_errors, c.chars) == (2, 2, 0, 4)


def test_counts_in_an_indic_script() -> None:
    c = scoring.counts("नमस्ते दुनिया", "नमस्ते दुनीया")
    assert (c.word_errors, c.words) == (1, 2)
    assert c.char_errors == 1  # one vowel sign substituted


def test_an_empty_hypothesis_misses_everything() -> None:
    c = scoring.counts("one two three", "")
    assert (c.word_errors, c.char_errors) == (3, 11)


def test_insertions_count() -> None:
    assert scoring.counts("a b", "a b c d").word_errors == 2


def test_an_empty_reference_is_refused() -> None:
    with pytest.raises(ValueError):
        scoring.counts(" ", "x")


def test_corpus_rate_weights_by_length() -> None:
    assert scoring.ratio([1, 0], [1, 9]) == pytest.approx(0.1, abs=1e-4)
    assert scoring.ratio([], []) is None


def test_bootstrap_is_deterministic_and_brackets_the_rate() -> None:
    errors, words = [0, 1, 2, 0, 3, 1] * 10, [5, 4, 6, 5, 7, 3] * 10
    lo, hi = scoring.bootstrap(errors, words)
    assert lo <= scoring.ratio(errors, words) <= hi
    assert (lo, hi) == scoring.bootstrap(errors, words)
    assert scoring.bootstrap([2, 2], [4, 4]) == (0.5, 0.5)


def test_percentiles() -> None:
    p = scoring.percentiles([float(x) for x in range(1, 101)])
    assert p["p50"] == pytest.approx(50.5)
    assert p["p95"] == pytest.approx(95.05)
    assert scoring.percentiles([7.0]) == {"p50": 7.0, "p95": 7.0}


def test_selection_is_one_recording_per_digit_free_sentence() -> None:
    table = [
        [sid, f"{name}.wav", text, "", "", str(seconds * 16000), "MALE"]
        for sid, name, text, seconds in [
            ("1", "a", "पहला वाक्य", 10),
            ("1", "b", "पहला वाक्य", 10),
            ("2", "c", "सन् 1999 में", 10),
            ("3", "d", "सन् १९९९ में", 10),
            ("4", "e", "चौथा", 10),
        ]
    ]
    chosen, sentences, with_digits = choose(table, 10)
    assert (sentences, with_digits) == (4, 2)
    assert sorted(row[1] for row in chosen) == ["a.wav", "e.wav"]
    assert choose(table, 1)[0] == choose(table, 1)[0]


def test_selection_carries_on_until_enough_fit_the_strictest_limit() -> None:
    table = [
        [str(i), f"{i}.wav", "वाक्य", "", "", str(s * 16000), "MALE"]
        for i, s in enumerate([10, 40, 12, 35, 8, 9])
    ]
    order = [row[0] for row in choose(table, 6)[0]]
    chosen = choose(table, 3, max_seconds=30)[0]
    assert sum(int(row[5]) <= 30 * 16000 for row in chosen) == 3
    assert [row[0] for row in chosen] == order[: len(chosen)]
    assert len(choose(table, 3)[0]) == 3


def test_wav_seconds_reads_float_wav(tmp_path: Path) -> None:
    import struct

    samples = 8000
    data = b"\0" * (samples * 4)
    fmt = struct.pack("<HHIIHH", 3, 1, 16000, 64000, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(data)) + data
    path = tmp_path / "f.wav"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    assert wav_seconds(path) == 0.5


# --- the resume cache -------------------------------------------------------------------


def test_cache_resumes_and_retries_failures(tmp_path: Path) -> None:
    store = cache.Store(tmp_path, "abc", "stt", "m")
    store.put({"key": "u1", "text": "x", "seconds": 1.0})
    store.put({"key": "u2", "error": "HTTP 500"})
    again = cache.Store(tmp_path, "abc", "stt", "m")
    assert again.done("u1") and not again.done("u2") and not again.done("u3")
    again.put({"key": "u2", "text": "y", "seconds": 2.0})
    assert cache.Store(tmp_path, "abc", "stt", "m").records["u2"]["text"] == "y"


def test_cache_skips_a_line_cut_short(tmp_path: Path) -> None:
    store = cache.Store(tmp_path, "abc", "stt", "m")
    store.put({"key": "u1", "text": "x"})
    with store.path.open("a") as f:
        f.write('{"key": "u2", "te')
    assert list(cache.Store(tmp_path, "abc", "stt", "m").records) == ["u1"]


def test_cache_is_separate_per_commit(tmp_path: Path) -> None:
    cache.Store(tmp_path, "abc", "stt", "m").put({"key": "u1", "text": "x"})
    assert not cache.Store(tmp_path, "def", "stt", "m").done("u1")


# --- report assembly --------------------------------------------------------------------

DS, REV = "google/fleurs", "rev1"


def utt(
    i: int, language: str = "hi", seconds: float = 10.0, text: str = "एक दो तीन"
) -> Utterance:
    return Utterance(DS, REV, language, f"u{i}", f"s{i}", text, Path("x.wav"), seconds)


MODELS = {
    "whisper": {"languages": ["hi", "en"], "max_audio_seconds": None, "revision": "w1"},
    "conformer": {"languages": ["hi"], "max_audio_seconds": 30, "revision": "c1"},
    "maya": {
        "languages": ["hi"],
        "max_audio_seconds": None,
        "revision": "m1",
        "voices": ["A"],
    },
}


def assemble(
    utterances: dict, stt: dict, tts: dict | None = None, trip: dict | None = None
):
    return report.assemble(
        created="2026-12-20T00:00:00+00:00",
        hardware={"machine": "Mac", "chip": "M", "memory_gb": 24, "os": "macOS"},
        voxbridge={"commit": "abc", "features": ["metal"]},
        datasets=[],
        models=MODELS,
        utterances=utterances,
        stt=stt,
        tts=tts or {},
        voices={"maya": ["A"]},
        round_trip_model="whisper" if tts else None,
        round_trip=trip or {},
        memory={
            "whisper": [
                {
                    "idle_mb": 10,
                    "loaded_mb": 200,
                    "peak_mb": 250,
                    "load_seconds": 1.5,
                    "processes": 1,
                }
            ]
        },
        conditions={"load_average_start": 1.0, "load_average_end": 1.0},
        skipped=[],
    )


def stt_record(u: Utterance, text: str, seconds: float = 1.0) -> dict:
    return {
        "key": report.stt_key(u),
        "text": text,
        "seconds": seconds,
        "load_average": 2.0,
    }


def test_common_subset_excludes_what_one_model_cannot_take() -> None:
    utts = [utt(0), utt(1), utt(2, seconds=35.0)]
    stt = {
        "whisper": {report.stt_key(u): stt_record(u, "एक दो तीन") for u in utts},
        "conformer": {report.stt_key(u): stt_record(u, "एक दो") for u in utts[:2]},
    }
    rows = {
        (r["model"], r["subset"]): r for r in assemble({(DS, "hi"): utts}, stt)["stt"]
    }
    assert rows[("conformer", "all")]["utterances"] == 2
    assert rows[("conformer", "all")]["excluded"] == 1
    assert rows[("whisper", "all")]["utterances"] == 3
    assert rows[("whisper", "all")]["excluded"] == 0
    assert rows[("whisper", "common")]["utterances"] == 2
    assert rows[("whisper", "common")]["excluded"] == 1
    assert rows[("whisper", "common")]["wer"] == 0
    assert rows[("conformer", "common")]["wer"] == pytest.approx(2 / 6, abs=1e-4)
    assert rows[("whisper", "all")]["real_time_factor"] == pytest.approx(
        3 / 55, abs=1e-4
    )


def test_a_language_one_model_alone_covers_has_no_common_rows() -> None:
    utts = [utt(0, "en", text="one two")]
    stt = {
        "whisper": {report.stt_key(utts[0]): stt_record(utts[0], "one two")},
        "conformer": {},
    }
    rows = assemble({(DS, "en"): utts}, stt)["stt"]
    assert [(r["model"], r["subset"]) for r in rows] == [("whisper", "all")]


def test_rows_under_200_are_flagged() -> None:
    small = [utt(i) for i in range(10)]
    big = [utt(i) for i in range(200)]
    for utts, flagged in ((small, True), (big, False)):
        stt = {"whisper": {report.stt_key(u): stt_record(u, u.text) for u in utts}}
        (row,) = assemble({(DS, "hi"): utts}, stt)["stt"]
        assert row["utterances"] == len(utts)
        assert row["too_small_to_rank"] is flagged


def test_failures_are_scored_empty_and_listed_and_missing_counted() -> None:
    utts = [utt(0), utt(1), utt(2)]
    stt = {
        "whisper": {
            report.stt_key(utts[0]): stt_record(utts[0], "एक दो तीन"),
            report.stt_key(utts[1]): {
                "key": report.stt_key(utts[1]),
                "error": "HTTP 500: x",
            },
        }
    }
    result = assemble({(DS, "hi"): utts}, stt)
    (row,) = result["stt"]
    assert (row["utterances"], row["failed"], row["missing"]) == (2, 1, 1)
    assert row["wer"] == pytest.approx(0.5, abs=1e-4)
    assert row["real_time_factor"] == pytest.approx(
        0.1, abs=1e-4
    )  # the failure has no timing
    assert result["failures"] == [
        {
            "task": "stt",
            "model": "whisper",
            "dataset": DS,
            "language": "hi",
            "voice": None,
            "utterance": "u1",
            "error": "HTTP 500: x",
        }
    ]


def test_tts_rows_carry_latency_speed_and_round_trip() -> None:
    utts = [utt(0), utt(1)]
    tts = {"maya": {}}
    trip = {}
    for i, u in enumerate(utts):
        tts["maya"][report.tts_key(u, "A")] = {
            "key": report.tts_key(u, "A"),
            "first_audio_seconds": 0.2 + i * 0.2,
            "seconds": 4.0,
            "audio_seconds": 5.0,
            "audio": "a.wav",
            "load_average": 3.0,
        }
        k = report.round_trip_key("maya", u, "A")
        trip[k] = {"key": k, "text": "एक दो तीन" if i == 0 else "एक"}
    result = assemble({(DS, "hi"): utts}, {}, tts, trip)
    (row,) = result["tts"]
    assert row["utterances"] == 2 and row["too_small_to_rank"]
    assert row["time_to_first_audio_ms"] == {"p50": 300, "p95": 390}
    assert row["real_time_factor"] == pytest.approx(0.8, abs=1e-4)
    assert row["round_trip_model"] == "whisper"
    assert row["round_trip_wer"] == pytest.approx(2 / 6, abs=1e-4)


def test_markdown_states_counts_and_flags_small_rows() -> None:
    utts = [utt(i) for i in range(10)]
    stt = {"whisper": {report.stt_key(u): stt_record(u, u.text) for u in utts}}
    text = report.markdown(assemble({(DS, "hi"): utts}, stt))
    assert "10 (under 200: too small to rank)" in text
    stt["whisper"].pop(report.stt_key(utts[0]))
    assert "9 (under 200: too small to rank); 1 not run yet" in report.markdown(
        assemble({(DS, "hi"): utts}, stt)
    )
    assert "better" not in text.lower()


def test_markdown_says_where_each_revision_came_from() -> None:
    models = {
        "whisper": MODELS["whisper"] | {"id": "whisper", "revision_source": "served"},
        "conformer": MODELS["conformer"]
        | {"id": "conformer", "revision_source": "manifest file"},
    }
    utts = [utt(i) for i in range(3)]
    stt = {m: {report.stt_key(u): stt_record(u, u.text) for u in utts} for m in models}
    result = assemble({(DS, "hi"): utts}, stt)
    result["models"] = [models["whisper"], models["conformer"]]
    text = report.markdown(result)
    assert "**whisper**: `None` at revision `w1`, as the server lists it." in text
    assert "**conformer**: `None` at revision `c1`, read from a manifest file" in text


def test_paths_are_resolved_before_the_server_starts_elsewhere(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    args = run.parse(["--binary", "target/release/voxbridge", "--models-dir", "m"])
    assert args.binary == tmp_path / "target/release/voxbridge"
    assert args.models_dir == tmp_path / "m"


SAMPLE = Path(__file__).resolve().parents[1] / "bench" / "sample_report.json"


def test_sample_report_has_the_assembled_shape() -> None:
    sample = json.loads(SAMPLE.read_text())
    utts = [utt(0)]
    stt = {
        "whisper": {report.stt_key(utts[0]): stt_record(utts[0], "एक")},
        "conformer": {},
    }
    tts = {
        "maya": {
            report.tts_key(utts[0], "A"): {
                "key": report.tts_key(utts[0], "A"),
                "first_audio_seconds": 0.3,
                "seconds": 4.0,
                "audio_seconds": 5.0,
                "audio": "a.wav",
            }
        }
    }
    real = assemble({(DS, "hi"): utts}, stt, tts)
    real["conditions"]["label"] = "x"
    assert sample["sample"]
    assert set(real) <= set(sample)
    for section in ("stt", "tts", "memory", "models", "datasets"):
        assert sample[section], section
        for row in sample[section]:
            assert set(row) >= set(real[section][0]) if real[section] else True, section
    for row in sample["stt"]:
        assert set(row) == set(real["stt"][0])
    for row in sample["tts"]:
        assert set(row) == set(real["tts"][0])
    report.markdown(sample)
