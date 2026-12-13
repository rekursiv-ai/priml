"""bAbI stories cut into single-question samples, as BABILong cuts them.

A port of ``get_dataset_df`` and ``TaskDataset`` from ``babilong/babilong_utils.py``
of booydar/babilong at commit 7a6efee29f5cac03c3c410e6799c80fd2ffe3610
(Apache-2.0, https://github.com/booydar/babilong). Theirs builds pandas
frames; this reads the same lines into the same samples, in the same order.
``scripts/babilong_parity.py`` proves every sample equal to theirs, for every
task file and every ``max_n_facts`` the generator uses.

A bAbI file is numbered lines; numbering restarts at 1 with each story. A
line holding a tab is a question: its answer follows the first tab, then the
numbers of its supporting lines. Each question becomes one sample: every
non-question line of its story before it, then the question. A sample of
more than ``max_n_facts`` lines, the question counted, is dropped.

Their ``len`` is the largest sample number, one less than the sample count,
so the last sample is never drawn; :attr:`BabiTask.size` keeps that.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict, cast

import itertools


if TYPE_CHECKING:
    from pathlib import Path


class BabiSample(TypedDict):
    """One question and the story lines before it."""

    facts: list[str]
    """Every non-question line of the story before the question, in order."""

    question: str
    """The question line, its trailing space kept."""

    answer: str
    """The answer, as written after the first tab."""

    references: list[str]
    """The lines whose numbers the question cites, in story order."""


class BabiTask:
    """One bAbI file's samples, read as ``TaskDataset`` reads them."""

    def __init__(self, path: Path, *, max_n_facts: int | None = None) -> None:
        """Read ``path`` and cut it into single-question samples.

        Args:
          path: A bAbI task file, e.g. ``qa1_single-supporting-fact_train.txt``.
          max_n_facts: Drop samples of more lines than this, the question
            counted; ``None`` keeps all.

        """
        self.samples = babi_samples(path.read_text(), max_n_facts=max_n_facts)
        """Every sample, in file order."""

    @property
    def size(self) -> int:
        """Return their ``len``: one less than the sample count."""
        return len(self.samples) - 1

    def __getitem__(self, index: int) -> BabiSample:
        """Return sample ``index``."""
        return self.samples[index]


class _Asked(TypedDict):
    answer: str
    cited: list[int]


class _Line(TypedDict):
    number: int
    text: str
    asked: _Asked | None


def babi_samples(text: str, *, max_n_facts: int | None = None) -> list[BabiSample]:
    """Cut a bAbI file's text into single-question samples.

    Args:
      text: The file's contents.
      max_n_facts: Drop samples of more lines than this, the question counted;
        ``None`` keeps all.

    Returns:
      samples: One per kept question, in file order.

    """
    kept: list[_Line] = []
    for story in _stories([_line(raw) for raw in text.strip().split("\n")]):
        for end, line in enumerate(story):
            if line["asked"] is None:
                continue
            rows = [*(r for r in story[:end] if r["asked"] is None), line]
            if max_n_facts is None or len(rows) <= max_n_facts:
                kept += rows
    return [_sample(rows) for rows in _stories(kept)]


# A line is its number, a space, and its text; a question's text is followed by a tab,
# its answer, a tab, and the space-separated numbers it cites.
def _line(raw: str) -> _Line:
    """Parse one numbered line as ``get_dataset_df`` does."""
    number, _, text = raw.partition(" ")
    text, tab, tail = text.partition("\t")
    if not tab:
        return {"number": int(number), "text": text, "asked": None}
    answer, cited = tail.split("\t")
    return {
        "number": int(number),
        "text": text,
        "asked": {"answer": answer, "cited": [int(n) for n in cited.split()]},
    }


# Theirs marks a story from each line numbered 1 up to the next, both on the whole
# file and on the joined samples; a sample therefore starts wherever a 1 does.
def _stories(lines: list[_Line]) -> list[list[_Line]]:
    """Split rows into runs, each starting at a line numbered 1."""
    starts = [i for i, line in enumerate(lines) if line["number"] == 1]
    return [lines[a:b] for a, b in itertools.pairwise([*starts, len(lines)])]


def _sample(rows: list[_Line]) -> BabiSample:
    """Build ``TaskDataset.__getitem__``'s sample from its rows."""
    question = rows[-1]
    # A sample's rows end with its question, the one asked line among them.
    asked = cast(_Asked, question["asked"])
    return {
        "facts": [row["text"] for row in rows[:-1]],
        "question": question["text"],
        "answer": asked["answer"],
        "references": [row["text"] for row in rows if row["number"] in asked["cited"]],
    }
