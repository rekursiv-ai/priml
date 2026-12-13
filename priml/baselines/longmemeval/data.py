"""LongMemEval's released histories, read as the authors' scripts read them.

Each file is one JSON array of 500 instances: a question, its gold answer, and
the timestamped user-assistant sessions that precede it, evidence turns
marked ``has_answer``. The format is the README's "Dataset Format" of
xiaowu0162/LongMemEval at 9e0b455f4ef0e2ab8f2e582289761153549043fc (MIT);
``scripts/prepare_data.py`` stages the files at pinned revisions.
"""

from __future__ import annotations

from pathlib import Path
from typing import NotRequired, Self, TypedDict, override

from configgle import Fig
from treekle import json_loads

from priml.paths import resolve_working_dir


class Turn(TypedDict):
    """One message of a session."""

    role: str
    """``user`` or ``assistant``."""

    content: str
    """The message text."""

    has_answer: NotRequired[bool]
    """Whether the turn holds evidence; present in evidence sessions only."""


class Instance(TypedDict):
    """One evaluation question with its history."""

    question_id: str
    """Unique id; an ``_abs`` suffix marks an abstention question."""

    question_type: str
    """One of the six question types."""

    question: str
    """The question asked after the history."""

    answer: str | int
    """The gold answer; 32 of the 500 are JSON numbers."""

    question_date: str
    """When the question is asked."""

    haystack_dates: list[str]
    """Each session's timestamp."""

    haystack_session_ids: list[str]
    """Each session's id; evidence sessions start ``answer_``."""

    haystack_sessions: list[list[Turn]]
    """The sessions, oldest first except in the oracle file."""

    answer_session_ids: list[str]
    """Ids of the evidence sessions."""


class LongMemEval:
    """One released file of instances, in file order."""

    class Config(Fig["LongMemEval"]):
        """Which file to read."""

        base_dir: Path | str | None = "/opt/scratch"
        """Root the file's logical path is resolved beneath."""

        path: Path | str = "/datasets/longmemeval/longmemeval/longmemeval_m"
        """The JSON file, as ``scripts/prepare_data.py`` stages it."""

        @override
        def finalize(self) -> Self:
            self.path = resolve_working_dir(self.base_dir, self.path)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.path = Path(config.path)
        self.instances = json_loads(self.path.read_bytes(), list[Instance])
        """Every instance, in file order."""
