"""Per-utterance results on disk, so an interrupted run resumes where it stopped.

Each (server commit, task, model) has one append-only JSON Lines file. Every record carries a
`key` naming what it measured (dataset revision, language, utterance, voice...). When a key
appears more than once the last record wins, so a retried failure replaces the failure. A line
cut short by a crash is skipped.
"""

import json
from pathlib import Path


def key(*parts: str) -> str:
    return "|".join(parts)


class Store:
    """The records of one task and model at one server commit."""

    def __init__(self, root: Path, commit: str, task: str, model: str) -> None:
        self.path = root / commit / task / f"{model}.jsonl"
        self.records: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # the last line of an interrupted write
                self.records[record["key"]] = record

    def done(self, k: str) -> bool:
        """Whether `k` has a result. A failure is not one: it is tried again."""
        record = self.records.get(k)
        return record is not None and record.get("error") is None

    def put(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records[record["key"]] = record
