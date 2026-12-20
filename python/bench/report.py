"""Turn cached per-utterance results into report.json and report.md.

Scores are computed here, at report time, from the stored transcripts: a change to the
normalisation re-scores a finished run without sending anything to the server again.
"""

import statistics
from collections.abc import Iterable

from bench import cache, scoring
from bench.normalize import COMMON, RULES, foreign_script_rate, normalize, raw

RANKABLE = 200  # utterances per language before one model may be compared with another


def request_language(language: str) -> str:
    """The `language` sent to the server for a dataset language (`hi-en` speech is sent as `hi`)."""
    return language.split("-")[0]


def stt_key(u) -> str:
    return cache.key(u.dataset, u.revision, u.language, u.utterance)


def tts_key(u, voice: str) -> str:
    return cache.key(u.dataset, u.revision, u.language, voice, u.sentence)


def round_trip_key(tts_model: str, u, voice: str) -> str:
    return cache.key(tts_model, u.dataset, u.revision, u.language, voice, u.sentence)


def fits(u, model: dict) -> bool:
    limit = model.get("max_audio_seconds")
    return limit is None or u.seconds <= limit


class Tally:
    """Per-utterance numbers for one row, and the row's figures from them."""

    def __init__(self) -> None:
        self.n = self.failed = self.missing = 0
        self.counts: list[scoring.Counts] = []
        self.raw: list[scoring.Counts] = []
        self.foreign: list[float] = []
        self.busy: list[float] = []  # seconds of processing, for the real-time factor
        self.audio: list[float] = []  # seconds of audio those processed
        self.loads: list[float] = []

    def score(self, reference: str, hypothesis: str | None, language: str) -> None:
        """`hypothesis` None is a failure, scored as an empty transcript: every word missed."""
        self.n += 1
        if hypothesis is None:
            self.failed += 1
        hyp = hypothesis or ""
        self.counts.append(
            scoring.counts(normalize(reference, language), normalize(hyp, language))
        )
        self.raw.append(scoring.counts(raw(reference), raw(hyp)))
        rate = foreign_script_rate(normalize(hyp, language), language)
        if rate is not None:
            self.foreign.append(rate)

    def time(self, busy: float, audio: float, load: float | None) -> None:
        self.busy.append(busy)
        self.audio.append(audio)
        if load is not None:
            self.loads.append(load)

    def errors(self, prefix: str = "") -> dict:
        w = [c.word_errors for c in self.counts], [c.words for c in self.counts]
        c = [c.char_errors for c in self.counts], [c.chars for c in self.counts]
        rw = [c.word_errors for c in self.raw], [c.words for c in self.raw]
        rc = [c.char_errors for c in self.raw], [c.chars for c in self.raw]
        return {
            f"{prefix}wer": _round(scoring.ratio(*w)),
            f"{prefix}wer_ci": _round_all(scoring.bootstrap(*w)),
            f"{prefix}cer": _round(scoring.ratio(*c)),
            f"{prefix}cer_ci": _round_all(scoring.bootstrap(*c)),
            f"{prefix}wer_raw": _round(scoring.ratio(*rw)),
            f"{prefix}cer_raw": _round(scoring.ratio(*rc)),
        }

    def speed(self) -> dict:
        return {
            "real_time_factor": _round(scoring.ratio(self.busy, self.audio)),
            "real_time_factor_ci": _round_all(scoring.bootstrap(self.busy, self.audio)),
            "audio_seconds": round(sum(self.audio), 1),
            "load_average": _round(
                statistics.median(self.loads) if self.loads else None, 2
            ),
        }


def _round(x: float | None, digits: int = 4) -> float | None:
    return None if x is None else round(x, digits)


def _round_all(xs: Iterable[float] | None, digits: int = 4) -> list[float] | None:
    return None if xs is None else [round(x, digits) for x in xs]


def stt_rows(models: dict, utterances: dict, stt: dict, failures: list) -> list[dict]:
    rows = []
    for (dataset, language), utts in utterances.items():
        covering = [
            m for m in stt if request_language(language) in models[m]["languages"]
        ]
        takes = {m: {u.utterance for u in utts if fits(u, models[m])} for m in covering}
        subsets = {m: [("all", takes[m])] for m in covering}
        if len(covering) > 1:
            common = set.intersection(*takes.values())
            for m in covering:
                subsets[m].append(("common", common))
        for m in covering:
            for subset, ids in subsets[m]:
                tally = Tally()
                for u in utts:
                    if u.utterance not in ids:
                        continue
                    record = stt[m].get(stt_key(u))
                    if record is None:
                        tally.missing += 1
                        continue
                    if record.get("error"):
                        tally.score(u.text, None, language)
                        if subset == "all":
                            failures.append(_failure("stt", m, u, record))
                        continue
                    tally.score(u.text, record["text"], language)
                    tally.time(record["seconds"], u.seconds, record.get("load_average"))
                rows.append(
                    {
                        "model": m,
                        "model_revision": models[m].get("revision"),
                        "dataset": dataset,
                        "dataset_revision": utts[0].revision,
                        "split": "test",
                        "language": language,
                        "utterances": tally.n,
                        "excluded": len(utts) - len(ids),
                        "failed": tally.failed,
                        "missing": tally.missing,
                        "subset": subset,
                        **tally.errors(),
                        "foreign_script_rate": _round(
                            statistics.fmean(tally.foreign) if tally.foreign else None
                        ),
                        **tally.speed(),
                        "too_small_to_rank": tally.n < RANKABLE,
                    }
                )
    return rows


def tts_rows(
    models: dict,
    utterances: dict,
    tts: dict,
    voices: dict,
    round_trip_model: str | None,
    round_trip: dict,
    failures: list,
    languages: list[str] | None = None,
) -> list[dict]:
    rows = []
    for m, spoken in tts.items():
        for (dataset, language), utts in utterances.items():
            if language not in models[m]["languages"]:
                continue
            if languages is not None and language not in languages:
                continue
            for voice in voices[m]:
                tally, trip = Tally(), Tally()
                ttfa = []
                for u in utts:
                    record = spoken.get(tts_key(u, voice))
                    if record is None:
                        tally.missing += 1
                        continue
                    tally.n += 1
                    if record.get("error"):
                        tally.failed += 1
                        failures.append(_failure("tts", m, u, record, voice))
                        trip.score(u.text, None, language)
                        continue
                    ttfa.append(record["first_audio_seconds"] * 1000)
                    tally.time(
                        record["seconds"],
                        record["audio_seconds"],
                        record.get("load_average"),
                    )
                    heard = round_trip.get(round_trip_key(m, u, voice))
                    if heard is None:
                        trip.missing += 1
                    elif heard.get("error"):
                        failures.append(
                            _failure("round_trip", round_trip_model, u, heard, voice)
                        )
                        trip.score(u.text, None, language)
                    else:
                        trip.score(u.text, heard["text"], language)
                ms = scoring.percentiles(ttfa)
                rows.append(
                    {
                        "model": m,
                        "model_revision": models[m].get("revision"),
                        "language": language,
                        "voice": voice,
                        "utterances": tally.n,
                        "failed": tally.failed,
                        "missing": tally.missing,
                        "text_source": f"{dataset} test references",
                        "dataset_revision": utts[0].revision,
                        "time_to_first_audio_ms": ms
                        and {k: round(v) for k, v in ms.items()},
                        **tally.speed(),
                        "round_trip_model": round_trip_model,
                        "round_trip_model_revision": round_trip_model
                        and models[round_trip_model].get("revision"),
                        "round_trip_utterances": trip.n,
                        **tally_round_trip(trip),
                        "too_small_to_rank": tally.n < RANKABLE,
                    }
                )
    return rows


def tally_round_trip(trip: Tally) -> dict:
    e = trip.errors()
    return {
        "round_trip_wer": e["wer"],
        "round_trip_wer_ci": e["wer_ci"],
        "round_trip_cer": e["cer"],
        "round_trip_cer_ci": e["cer_ci"],
    }


def memory_rows(memory: dict) -> list[dict]:
    """The latest session's idle and loaded readings; the peak is the largest of any session."""
    rows = []
    for m, sessions in memory.items():
        if not sessions:
            continue
        last = sessions[-1]
        rows.append(
            {
                "model": m,
                "idle_mb": round(last["idle_mb"]),
                "loaded_mb": round(last["loaded_mb"]),
                "peak_mb": round(max(s["peak_mb"] for s in sessions)),
                "load_seconds": round(last["load_seconds"], 2),
                "processes": last["processes"],
                "sessions": len(sessions),
            }
        )
    return rows


def _failure(
    task: str, model: str | None, u, record: dict, voice: str | None = None
) -> dict:
    return {
        "task": task,
        "model": model,
        "dataset": u.dataset,
        "language": u.language,
        "voice": voice,
        "utterance": u.utterance if task == "stt" else u.sentence,
        "error": record["error"],
    }


MODEL_FIELDS = (
    "id",
    "class",
    "tasks",
    "repository",
    "revision",
    "revision_source",
    "backends",
    "max_audio_seconds",
    "license",
)
MEMORY_METHOD = (
    "Read from the operating system, outside the server: on macOS the physical footprint "
    "(proc_pid_rusage), which counts Metal buffers that resident size misses; on Linux "
    "resident size. Summed over the server process and its children (workers). idle: a "
    "freshly started server with nothing loaded; loaded: after the warm-up requests; peak: "
    "the sum of each process's lifetime peak at the end of the model's run."
)


def assemble(
    *,
    created: str,
    hardware: dict,
    voxbridge: dict,
    datasets: list[dict],
    models: dict,
    utterances: dict,
    stt: dict,
    tts: dict,
    voices: dict,
    round_trip_model: str | None,
    round_trip: dict,
    memory: dict,
    conditions: dict,
    skipped: list[dict],
    tts_languages: list[str] | None = None,
) -> dict:
    failures: list[dict] = []
    languages = sorted({language for _, language in utterances})
    report = {
        "schema": 1,
        "created": created,
        "hardware": hardware,
        "voxbridge": voxbridge,
        "normalization": {lang: RULES[lang] for lang in languages if lang in RULES},
        "datasets": datasets,
        "models": [
            {k: models[m].get(k) for k in MODEL_FIELDS}
            for m in dict.fromkeys(
                [*stt, *tts, *([round_trip_model] if round_trip_model else [])]
            )
        ],
        "stt": stt_rows(models, utterances, stt, failures),
        "tts": tts_rows(
            models,
            utterances,
            tts,
            voices,
            round_trip_model,
            round_trip,
            failures,
            tts_languages,
        ),
        "memory": memory_rows(memory),
        "memory_method": MEMORY_METHOD,
        "conditions": conditions,
        "failures": failures,
        "skipped": skipped,
    }
    return report


# --- markdown ---------------------------------------------------------------------------


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _ci(ci: list[float] | None, pct: bool = True) -> str:
    if ci is None:
        return ""
    lo, hi = ci
    return f" [{100 * lo:.1f}, {100 * hi:.1f}]" if pct else f" [{lo:.3f}, {hi:.3f}]"


def _num(x: float | None, fmt: str = ".3f") -> str:
    return "n/a" if x is None else format(x, fmt)


def _n(row: dict) -> str:
    text = str(row["utterances"])
    if row["too_small_to_rank"]:
        text += " (under 200: too small to rank)"
    if row["missing"]:
        text += f"; {row['missing']} not run yet"
    return text


def markdown(report: dict) -> str:
    hw, vb = report["hardware"], report["voxbridge"]
    lines = [
        "# VoxBridge benchmark",
        "",
        (
            f"Created {report['created']}. Hardware: {hw['machine']}, {hw['chip']}, "
            f"{hw['memory_gb']} GB, {hw['os']}. VoxBridge commit `{vb['commit']}`, features: "
            f"{', '.join(vb['features']) or 'none'}. Load average (1 min) when this "
            f"report's run started {report['conditions'].get('load_average_start')} and "
            f"ended {report['conditions'].get('load_average_end')}; each row's `load avg` "
            "is the median while its own requests were measured, possibly in earlier runs."
        ),
        "",
        (
            "Every figure stands beside its sample count. A row with fewer than 200 utterances is "
            "marked too small to rank, and no comparison should be drawn from it. Intervals are "
            "95% bootstrap intervals over utterances (1000 resamples). This report draws no "
            "conclusions; it states numbers."
        ),
    ]
    if report.get("sample"):
        lines += ["", f"**{report['sample']}**"]
    if report["conditions"].get("label"):
        lines += ["", f"**{report['conditions']['label']}**"]
    lines += ["", "## Datasets", ""]
    for d in report["datasets"]:
        lines.append(
            f"- **{d['name']}** revision `{d['revision']}`, split {d['split']}, licence "
            f"{d['license']}. {d['selection']}"
        )
        for language, counts in d.get("languages", {}).items():
            lines.append(
                f"  - {language}: {counts['selected']} chosen of {counts['pool']} eligible "
                f"sentences ({counts['with_digits']} left out for digits in the reference)."
            )
    lines += ["", "## Models", ""]
    for m in report["models"]:
        source = (
            "as the server lists it"
            if m.get("revision_source") == "served"
            else "read from a manifest file on disk, which the server may not have run: "
            "it did not list its revision"
        )
        lines.append(
            f"- **{m['id']}**: `{m.get('repository')}` at revision `{m.get('revision')}`, "
            f"{source}."
        )
    lines += [
        "",
        "## Speech-to-text",
        "",
        (
            "Word and character error rates after normalisation (raw: NFC and whitespace only). "
            "Character error rate ignores spaces. Real-time factor: request sent to response "
            "received, over audio length, with the model already loaded. `excluded`: utterances "
            "longer than the model's `max_audio_seconds`, or outside the common subset. `all` "
            "rows hold every utterance the model can take; `common` rows hold the utterances "
            "every model of that language can take. Failed requests are scored as empty "
            "transcripts. Foreign script: share of letters outside the language's own script."
        ),
        "",
        (
            "| model | dataset | lang | subset | n | excluded | failed | WER | CER | raw WER "
            "| raw CER | RTF | foreign script | load avg |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["stt"]:
        lines.append(
            f"| {r['model']} | {r['dataset']} | {r['language']} | {r['subset']} | {_n(r)} | "
            f"{r['excluded']} | {r['failed']} | {_pct(r['wer'])}{_ci(r['wer_ci'])} | "
            f"{_pct(r['cer'])}{_ci(r['cer_ci'])} | {_pct(r['wer_raw'])} | "
            f"{_pct(r['cer_raw'])} | {_num(r['real_time_factor'])}"
            f"{_ci(r['real_time_factor_ci'], pct=False)} | {_pct(r['foreign_script_rate'])} | "
            f"{_num(r['load_average'], '.1f')} |"
        )
    trip_models = {r["round_trip_model"] for r in report["tts"]} - {None}
    lines += [
        "",
        "## Text-to-speech",
        "",
        (
            "Time to first audio: request sent to first audio byte, model loaded. Real-time factor: "
            "request sent to last byte, over the length of the audio produced. Intelligibility: "
            f"the output transcribed back by {', '.join(sorted(trip_models)) or 'no model'} and "
            "scored against the input text with the same normalisation; it measures the pair, so "
            "the recogniser's own errors are included. Naturalness is not measured: it is judged "
            "by ear."
        ),
        "",
        (
            "| model | lang | voice | n | failed | TTFA p50 ms | TTFA p95 ms | RTF | round-trip "
            "WER | round-trip CER | load avg |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["tts"]:
        ms = r["time_to_first_audio_ms"] or {}
        lines.append(
            f"| {r['model']} | {r['language']} | {r['voice']} | {_n(r)} | {r['failed']} | "
            f"{ms.get('p50', 'n/a')} | {ms.get('p95', 'n/a')} | {_num(r['real_time_factor'])}"
            f"{_ci(r['real_time_factor_ci'], pct=False)} | "
            f"{_pct(r['round_trip_wer'])}{_ci(r['round_trip_wer_ci'])} | "
            f"{_pct(r['round_trip_cer'])}{_ci(r['round_trip_cer_ci'])} | "
            f"{_num(r['load_average'], '.1f')} |"
        )
    lines += [
        "",
        "## Memory",
        "",
        report["memory_method"],
        "",
        "| model | idle MB | loaded MB | peak MB | load s | processes | sessions |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in report["memory"]:
        lines.append(
            f"| {r['model']} | {r['idle_mb']} | {r['loaded_mb']} | {r['peak_mb']} | "
            f"{r['load_seconds']} | {r['processes']} | {r['sessions']} |"
        )
    lines += ["", "## Normalisation", "", f"Every language: {COMMON}", ""]
    for language, rule in report["normalization"].items():
        extra = rule.removeprefix(COMMON).strip()
        lines.append(f"- **{language}**: {extra or 'nothing further.'}")
    lines += ["", "## Failed and skipped", ""]
    if not report["failures"] and not report["skipped"]:
        lines.append("None.")
    for f in report["failures"]:
        lines.append(
            f"- {f['task']} {f['model']} {f['language']} {f['voice'] or ''} "
            f"{f['utterance']}: {f['error']}"
        )
    for s in report["skipped"]:
        lines.append(f"- skipped {s['model']}: {s['reason']}")
    return "\n".join(lines) + "\n"
