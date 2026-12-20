"""The `python -m bench` command: prepare data, drive each model through the API, report."""

import argparse
import contextlib
import json
import platform
import sys
import time
import tomllib
import wave
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

from bench import cache, fleurs, report, server
from bench.report import request_language, round_trip_key, stt_key, tts_key
from bench.server import RequestFailed, Server

REPO = Path(__file__).resolve().parents[2]
LANGUAGES = ["hi", "kn", "ta", "te", "ml", "en"]
DEFAULT_ROUND_TRIP = "whisper-large-v3-turbo"


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m bench", description=__doc__)
    p.add_argument("--languages", default=",".join(LANGUAGES), help="FLEURS languages")
    p.add_argument(
        "--tts-languages", help="languages for text-to-speech (default: --languages)"
    )
    p.add_argument(
        "--utterances", type=int, default=200, help="per language (default 200)"
    )
    p.add_argument(
        "--models", help="model ids to run (default: every model the server lists)"
    )
    p.add_argument(
        "--voices",
        default="first",
        help="`first` (each model's first listed voice), `all`, or model=Voice+Voice,...",
    )
    p.add_argument("--round-trip-model", default=DEFAULT_ROUND_TRIP)
    p.add_argument(
        "--features",
        default="metal"
        if (sys.platform, platform.machine()) == ("darwin", "arm64")
        else "",
        help="cargo features to build with, comma-separated (default: metal on Apple Silicon)",
    )
    p.add_argument(
        "--binary", type=Path, help="a built voxbridge to use instead of building"
    )
    p.add_argument("--models-dir", type=Path, default=REPO / "models")
    p.add_argument("--server", help="attach to a running server at this URL instead")
    p.add_argument("--server-pid", type=int, help="its process id, for memory readings")
    p.add_argument(
        "--server-commit", default="unknown", help="its git commit, for provenance"
    )
    p.add_argument(
        "--out", type=Path, help="run directory (default bench-runs/run-<time>)"
    )
    p.add_argument("--cache", type=Path, default=REPO / "bench-runs" / "cache")
    p.add_argument("--data", type=Path, default=REPO / "bench-runs" / "datasets")
    p.add_argument("--label", help="a line printed at the top of the report")
    args = p.parse_args(argv)
    # The server starts from the repository, not from here: paths must not be relative.
    for name in ("binary", "models_dir", "out", "cache", "data"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    return args


def manifests(models_dir: Path) -> dict[str, dict]:
    """The manifests on disk: which experimental models to opt in when starting a server,
    and revisions for a server too old to list them. None when attached elsewhere."""
    found = {}
    for path in sorted(models_dir.glob("*.toml")):
        m = tomllib.loads(path.read_text())
        found[m["id"]] = m
    return found


def voices_for(spec: str, model: dict) -> list[str]:
    # ponytail: one voice per model by default; differences between voices go unmeasured
    # unless `--voices all` (twenty times the time for Maya 2).
    listed = model.get("voices") or []
    if spec == "all":
        return listed
    for part in spec.split(","):
        name, _, chosen = part.partition("=")
        if name == model["id"]:
            return chosen.split("+")
    return listed[:1]


def write_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(server.PCM_RATE)
        w.writeframes(pcm)


class Bench:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.created = datetime.now(UTC).isoformat(timespec="seconds")
        self.out = (
            args.out or REPO / "bench-runs" / f"run-{self.created.replace(':', '')}"
        )
        self.features = [f for f in args.features.split(",") if f]
        self.binary: Path | None = None
        self.attached: Server | None = None
        self.memory: dict[str, cache.Store] = {}

    @contextlib.contextmanager
    def serve(self, model: str | None, experimental: list[str]) -> Iterator[Server]:
        """A server for `model`: a fresh process per model, or the one attached to."""
        if self.attached:
            yield self.attached
            return
        assert self.binary is not None
        name = model or "listing"
        with server.launch(
            self.binary,
            self.args.models_dir,
            experimental,
            self.out / f"voxbridge-{name}.log",
        ) as s:
            yield s

    def experimental(self, model: str) -> list[str]:
        return [model] if self.models[model]["class"] == "experimental" else []

    def readings(self, s: Server) -> tuple[float, float] | None:
        return server.tree_footprint(s.pid) if s.pid else None

    def session(
        self,
        model: str,
        todo: list,
        warm: Callable[[Server, object, set], bool],
        work: Callable,
    ) -> None:
        """Start `model`'s server, read idle memory, warm, read loaded memory, do `todo`."""
        with self.serve(model, self.experimental(model)) as s:
            idle = self.readings(s)
            started = time.perf_counter()
            load_seconds = loaded = None
            warmed: set = set()
            try:
                for i, item in enumerate(todo):
                    if warm(s, item, warmed) and load_seconds is None:
                        load_seconds = time.perf_counter() - started
                        loaded = self.readings(s)
                    if not s.is_loaded(model):  # unloaded since: load again, untimed
                        warmed.clear()
                        warm(s, item, warmed)
                    work(s, item)
                    if i % 10 == 9 or i == len(todo) - 1:
                        log(f"  {model}: {i + 1}/{len(todo)}")
            finally:
                # Also when interrupted: the readings so far are still this model's.
                if idle is not None and loaded is not None and load_seconds is not None:
                    self.memory[model].put(
                        {
                            "key": self.created,
                            "idle_mb": idle[0],
                            "loaded_mb": loaded[0],
                            "peak_mb": self.readings(s)[1],
                            "load_seconds": load_seconds,
                            "processes": len(server.process_tree(s.pid)),
                        }
                    )

    def stt(self, model: str) -> None:
        m, store = self.models[model], self.stores[("stt", model)]
        todo = [
            u
            for (_, lang), utts in self.utterances.items()
            if request_language(lang) in m["languages"]
            for u in utts
            if report.fits(u, m) and not store.done(stt_key(u))
        ]
        log(
            f"{model}: {len(todo)} utterances to transcribe, {len(store.records)} cached"
        )
        if not todo:
            return
        first = {}
        for u in reversed(todo):
            first[u.language] = u

        def warm(s: Server, u, warmed: set) -> bool:
            if u.language in warmed:
                return False
            probe = first[u.language]
            s.transcribe(model, probe.path, request_language(probe.language))
            warmed.add(u.language)
            return True

        def work(s: Server, u) -> None:
            record = {"key": stt_key(u), "load_average": server.load_average()}
            try:
                text, seconds = s.transcribe(
                    model, u.path, request_language(u.language)
                )
                record |= {"text": text, "seconds": seconds}
            except RequestFailed as e:
                record["error"] = str(e)
                log(f"  {model} {u.language} {u.utterance}: {e}")
            store.put(record)

        self.session(model, todo, warm, work)

    def tts(self, model: str) -> None:
        m, store = self.models[model], self.stores[("tts", model)]
        languages = (self.args.tts_languages or self.args.languages).split(",")
        todo = [
            (u, voice)
            for (dataset, lang), utts in self.utterances.items()
            if dataset == fleurs.DATASET
            and lang in languages
            and lang in m["languages"]
            for voice in self.voices[model]
            for u in utts
            if not store.done(tts_key(u, voice))
        ]
        log(f"{model}: {len(todo)} sentences to speak, {len(store.records)} cached")
        if not todo:
            return

        def warm(s: Server, item, warmed: set) -> bool:
            u, voice = item
            if (u.language, voice) in warmed:
                return False
            s.speak(model, u.text, voice, u.language)
            warmed.add((u.language, voice))
            return True

        def work(s: Server, item) -> None:
            u, voice = item
            k = tts_key(u, voice)
            record = {"key": k, "load_average": server.load_average()}
            try:
                pcm, first, total = s.speak(model, u.text, voice, u.language)
                path = self.audio_path(model, u, voice)
                write_wav(path, pcm)
                record |= {
                    "first_audio_seconds": first,
                    "seconds": total,
                    "audio_seconds": len(pcm) / 2 / server.PCM_RATE,
                    "audio": str(path.relative_to(self.args.cache)),
                }
            except RequestFailed as e:
                record["error"] = str(e)
                log(f"  {model} {u.language} {voice} {u.sentence}: {e}")
            store.put(record)

        self.session(model, todo, warm, work)

    def guarded(self, phase: Callable, model: str, *more) -> None:
        """Run one model's phase; a server that will not start or warm up skips the model."""
        try:
            phase(model, *more)
        except (RequestFailed, RuntimeError) as e:
            log(f"{model}: {e}")
            self.skipped.append({"model": model, "reason": f"{phase.__name__}: {e}"})

    def audio_path(self, model: str, u, voice: str) -> Path:
        return (
            self.args.cache
            / self.sources
            / "tts-audio"
            / model
            / voice
            / u.language
            / f"{u.sentence}.wav"
        )

    def round_trip(self, model: str, tts_models: list[str]) -> None:
        m, store = self.models[model], self.stores[("round_trip", model)]
        todo = []
        for t in tts_models:
            for (_, lang), utts in self.utterances.items():
                if lang not in m["languages"]:
                    continue
                for voice in self.voices[t]:
                    for u in utts:
                        spoken = self.stores[("tts", t)].records.get(tts_key(u, voice))
                        k = round_trip_key(t, u, voice)
                        if spoken and not spoken.get("error") and not store.done(k):
                            todo.append(
                                (k, self.args.cache / spoken["audio"], u.language)
                            )
        log(f"{model}: {len(todo)} synthesised utterances to transcribe back")
        if not todo:
            return
        with self.serve(model, self.experimental(model)) as s:
            for i, (k, path, lang) in enumerate(todo):
                record = {"key": k}
                try:
                    record["text"], record["seconds"] = s.transcribe(
                        model, path, request_language(lang)
                    )
                except RequestFailed as e:
                    record["error"] = str(e)
                store.put(record)
                if i % 10 == 9 or i == len(todo) - 1:
                    log(f"  round trip {model}: {i + 1}/{len(todo)}")

    def run(self) -> Path:
        args = self.args
        load_start = server.load_average()
        log(f"load average {load_start}")
        found = manifests(args.models_dir)
        if args.server:
            self.attached = Server(args.server, args.server_pid)
            self.commit = self.sources = args.server_commit
        else:
            self.binary = args.binary or server.build(REPO, self.features)
            self.commit, self.sources = server.commit(REPO)
        hardware = server.hardware()
        log(f"server commit {self.commit} (sources {self.sources}); {hardware}")

        everything = [i for i, m in found.items() if m.get("class") == "experimental"]
        with self.serve(None, everything) as s:
            listing = s.models()
        self.models = {}
        for m in listing:
            manifest = found.get(m["id"], {})
            served = "revision" in m
            m["revision"] = m.get("revision") or manifest.get("revision")
            m["revision_source"] = "served" if served else "manifest file"
            m["repository"] = m.get("repository") or manifest.get("repository")
            self.models[m["id"]] = m
        wanted = args.models.split(",") if args.models else list(self.models)
        self.skipped = skipped = []
        chosen = []
        for model in wanted:
            m = self.models.get(model)
            if m is None:
                skipped.append(
                    {"model": model, "reason": "the server does not list it"}
                )
            elif not m["available"]:
                skipped.append({"model": model, "reason": m.get("unavailable_reason")})
            else:
                chosen.append(model)
        stt_models = [m for m in chosen if "stt" in self.models[m]["tasks"]]
        tts_models = [m for m in chosen if "tts" in self.models[m]["tasks"]]
        self.voices = {t: voices_for(args.voices, self.models[t]) for t in tts_models}
        trip = args.round_trip_model if tts_models else None
        if trip and trip not in self.models:
            skipped.append({"model": trip, "reason": "round-trip model not listed"})
            trip = None

        limits = [self.models[m].get("max_audio_seconds") for m in stt_models]
        strictest = min((x for x in limits if x), default=None)
        log("preparing data")
        self.utterances, languages_info = {}, {}
        for lang in args.languages.split(","):
            pool = fleurs.prepare(lang, args.utterances, args.data, strictest)
            self.utterances[(fleurs.DATASET, lang)] = pool.selected
            languages_info[lang] = {
                "pool": pool.sentences - pool.with_digits,
                "with_digits": pool.with_digits,
                "selected": len(pool.selected),
            }
        datasets = [
            {
                "name": fleurs.DATASET,
                "revision": fleurs.REVISION,
                "license": fleurs.LICENSE,
                "split": fleurs.SPLIT,
                "selection": fleurs.SELECTION.replace(
                    "first N", f"first {args.utterances}"
                ),
                "languages": languages_info,
            }
        ]
        self.stores = {}
        for model in stt_models:
            self.stores[("stt", model)] = cache.Store(
                args.cache, self.sources, "stt", model
            )
        for model in tts_models:
            self.stores[("tts", model)] = cache.Store(
                args.cache, self.sources, "tts", model
            )
        if trip:
            self.stores[("round_trip", trip)] = cache.Store(
                args.cache, self.sources, "round_trip", trip
            )
        for model in stt_models + tts_models:
            self.memory[model] = cache.Store(args.cache, self.sources, "memory", model)

        interrupted = False
        try:
            for model in stt_models:
                self.guarded(self.stt, model)
            for model in tts_models:
                self.guarded(self.tts, model)
            if trip:
                self.guarded(self.round_trip, trip, tts_models)
        except KeyboardInterrupt:
            interrupted = True
            log("interrupted: finished utterances are cached; the report covers them")

        conditions = {
            "load_average_start": load_start,
            "load_average_end": server.load_average(),
            "attached": bool(self.attached),
        }
        if args.label:
            conditions["label"] = args.label
        if interrupted:
            conditions["interrupted"] = True
        result = report.assemble(
            created=self.created,
            hardware=hardware,
            voxbridge={
                "commit": self.commit,
                "sources_commit": self.sources,
                "features": self.features,
            },
            datasets=datasets,
            models={k: self.models[k] for k in self.models},
            utterances=self.utterances,
            stt={m: self.stores[("stt", m)].records for m in stt_models},
            tts={m: self.stores[("tts", m)].records for m in tts_models},
            voices=self.voices,
            round_trip_model=trip,
            round_trip=self.stores[("round_trip", trip)].records if trip else {},
            memory={
                m: list(self.memory[m].records.values())
                for m in stt_models + tts_models
            },
            conditions=conditions,
            skipped=skipped,
            tts_languages=(args.tts_languages or args.languages).split(","),
        )
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "report.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (self.out / "report.md").write_text(report.markdown(result), encoding="utf-8")
        log(f"wrote {self.out / 'report.json'} and report.md")
        if interrupted:
            raise SystemExit(130)
        return self.out


def main(argv: list[str] | None = None) -> None:
    Bench(parse(argv)).run()
