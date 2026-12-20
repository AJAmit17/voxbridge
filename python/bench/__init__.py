"""VoxBridge benchmark: measures the speech models a VoxBridge server serves, through its
public HTTP API only, and writes `report.json` and `report.md` into a run directory.

Run from `python/` (on Apple Silicon add `--extra mlx` so the Maya 2 worker's packages stay
installed beside the benchmark's):

    uv run --extra bench --extra mlx python -m bench            # the full run
    uv run --extra bench python -m bench --help

By default it builds `voxbridge` in release mode (with `metal` on Apple Silicon), starts a
fresh server for each model (so memory readings belong to that model alone), warms the model
up before timing anything, and sends requests one at a time. `--server URL` attaches to a
running server instead (`--server-pid` for memory, `--server-commit` for provenance).

Per-utterance results are cached under
`bench-runs/cache/<sources commit>/<task>/<model>.jsonl` (the last commit that changed the
server's sources, so a commit touching only the benchmark keeps the cache),
keyed by dataset, dataset revision, language, utterance (and voice): an interrupted run picks
up where it stopped, and a re-run only fills gaps. Scores are computed from the cached
transcripts each time the report is written.

report.json, schema 1. Fields marked + extend the shape the dashboard was first given.

    {
      "schema": 1,
      "created": "<ISO 8601, UTC>",
      "hardware": {"machine", "chip", "memory_gb", "os"},
      "voxbridge": {"commit": "<HEAD sha, '-dirty' if server sources changed>",
    +               "sources_commit": "<last commit touching the server's sources>",
                    "features": [...]},
      "normalization": {"<language>": "<the rule in words>"},
    + "datasets": [{"name", "revision", "license", "split", "selection",
    +               "languages": {"<lang>": {"pool", "with_digits", "selected"}}}],
    + "models": [{"id", "class", "tasks", "repository", "revision",
    +             "revision_source": "served" | "manifest file", "backends",
    +             "max_audio_seconds", "license"}],
      "stt": [{"model", "model_revision", "dataset", "dataset_revision", "split", "language",
               "utterances",          # scored, failures included
               "excluded",            # too long for the model, or outside the common subset
    +          "failed", "missing",   # failed: scored as empty; missing: not run yet
               "subset": "all" | "common",
               "wer", "cer", "real_time_factor",
    +          "wer_ci", "cer_ci", "real_time_factor_ci",   # [low, high], 95% bootstrap
    +          "wer_raw", "cer_raw",  # NFC and whitespace only
    +          "foreign_script_rate", "audio_seconds", "load_average",
    +          "too_small_to_rank"}], # fewer than 200 utterances
      "tts": [{"model", "model_revision", "language", "voice", "utterances", "text_source",
               "time_to_first_audio_ms": {"p50", "p95"}, "real_time_factor",
               "round_trip_model", "round_trip_wer", "round_trip_cer",
    +          "failed", "missing", "dataset_revision", "real_time_factor_ci",
    +          "audio_seconds", "load_average", "round_trip_model_revision",
    +          "round_trip_utterances", "round_trip_wer_ci", "round_trip_cer_ci",
    +          "too_small_to_rank"}],
      "memory": [{"model", "idle_mb", "loaded_mb", "peak_mb",
    +             "load_seconds", "processes", "sessions"}],
    + "memory_method": "<how memory was read>",
    + "conditions": {"load_average_start", "load_average_end", "attached", "label"?,
    +                "interrupted"?},
    + "failures": [{"task", "model", "dataset", "language", "voice", "utterance", "error"}],
    + "skipped": [{"model", "reason"}]
    }

Rates are fractions (0.123, not 12.3%). A null figure means nothing was scored.
`python/bench/sample_report.json` is an illustrative sample with invented numbers.
"""
