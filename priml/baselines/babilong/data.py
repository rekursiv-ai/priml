"""BABILong's inputs as staged by ``scripts/prepare_data.py``: bAbI, PG-19, hosted sets.

booydar/babilong (commit 7a6efee29f5cac03c3c410e6799c80fd2ffe3610,
Apache-2.0) builds samples from the bAbI tasks' ``en-10k`` training files and
the PG-19 test books, and its published numbers score the sets it hosts on
Hugging Face: ``RMT-team/babilong`` (100 samples per task and length) and
``RMT-team/babilong-1k-samples`` (1000). Licenses: bAbI is BSD
(facebookarchive/bAbI-tasks), PG-19 Apache-2.0 (google-deepmind/pg19).

PG-19's books are read as the dataset's pinned ``pg19.py`` loader yields
them: the split's file list sorted, each file read as UTF-8 text, newlines
translated. ``scripts/babilong_parity.py`` proves the order and every text
equal to what that loader gives their ``load_dataset("pg19")``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from treekle import json_loads

from priml.baselines.babilong.generation import Record


if TYPE_CHECKING:
    from pathlib import Path

    from pyarrow import parquet
else:
    from wrapt import lazy_import

    parquet = lazy_import(
        "pyarrow.parquet",
    )  # ~150 ms; only the 1k-sample set needs it.


TASK_FILES: Final = {
    "qa1": "qa1_single-supporting-fact",
    "qa2": "qa2_two-supporting-facts",
    "qa3": "qa3_three-supporting-facts",
    "qa4": "qa4_two-arg-relations",
    "qa5": "qa5_three-arg-relations",
    "qa6": "qa6_yes-no-questions",
    "qa7": "qa7_counting",
    "qa8": "qa8_lists-sets",
    "qa9": "qa9_simple-negation",
    "qa10": "qa10_indefinite-knowledge",
    "qa11": "qa11_basic-coreference",
    "qa12": "qa12_conjunction",
    "qa13": "qa13_compound-coreference",
    "qa14": "qa14_time-reasoning",
    "qa15": "qa15_basic-deduction",
    "qa16": "qa16_basic-induction",
    "qa17": "qa17_positional-reasoning",
    "qa18": "qa18_size-reasoning",
    "qa19": "qa19_path-finding",
    "qa20": "qa20_agents-motivations",
}
"""Each task's bAbI file stem."""

LENGTHS: Final = {
    "0k": 0,
    "1k": 1000,
    "2k": 2000,
    "4k": 4000,
    "8k": 8000,
    "16k": 16_000,
    "32k": 32_000,
    "64k": 64_000,
    "128k": 128_000,
    "256k": 256_000,
    "512k": 512_000,
    "1M": 1_000_000,
}
"""Every length ``create_tasks.py`` generates: its name and its tokens."""


def babi_path(directory: Path, task: str, split: str = "train") -> Path:
    """Return a task's bAbI file under the staged directory.

    Args:
      directory: The staged root.
      task: ``qa1`` to ``qa20``.
      split: ``train`` (what ``create_tasks.py`` reads) or ``test``.

    Returns:
      path: The ``en-10k`` file.

    """
    return directory / "tasks_1-20_v1-2" / "en-10k" / f"{TASK_FILES[task]}_{split}.txt"


def pg19_books(directory: Path) -> list[str]:
    """Return PG-19's test books' texts, in the order their loader yields them.

    Args:
      directory: The staged root, holding ``pg19/test_files.txt`` and the books.

    Returns:
      texts: Each book, read as ``pg19.py`` reads it.

    """
    root = directory / "pg19"
    names = sorted((root / "test_files.txt").read_bytes().decode().splitlines())
    # Text mode's universal newlines, as their ``open(file, encoding="utf-8")``.
    return [
        (root / name).read_bytes().decode().replace("\r\n", "\n").replace("\r", "\n")
        for name in names
    ]


def hosted_tasks(directory: Path, hosted: str, length: str) -> list[str]:
    """Return the tasks a staged hosted set holds at ``length``, in task order.

    Args:
      directory: The staged root.
      hosted: ``babilong`` or ``babilong-1k-samples``.
      length: A length name, e.g. ``4k``.

    Returns:
      tasks: ``qa1`` to ``qa20``, those staged.

    """
    return [
        t for t in TASK_FILES if _hosted_path(directory, hosted, t, length).is_file()
    ]


def hosted_records(
    directory: Path,
    hosted: str,
    task: str,
    length: str,
) -> list[Record]:
    """Return one task and length of a hosted set, in its rows' order.

    Args:
      directory: The staged root.
      hosted: ``babilong`` (JSON files) or ``babilong-1k-samples`` (Parquet).
      task: ``qa1`` to ``qa20``.
      length: A length name, e.g. ``4k``.

    Returns:
      records: Each sample's ``input``, ``question``, and ``target``.

    """
    path = _hosted_path(directory, hosted, task, length)
    if path.suffix == ".json":
        return json_loads(path.read_bytes().decode(), list[Record])
    return [
        {
            "input": str(row["input"]),
            "question": str(row["question"]),
            "target": str(row["target"]),
        }
        for row in parquet.read_table(path).to_pylist()
    ]


def _hosted_path(directory: Path, hosted: str, task: str, length: str) -> Path:
    """Where a staged set keeps a task and length: JSON for 100 samples, Parquet else."""
    if hosted == "babilong":
        return directory / hosted / "data" / task / f"{length}.json"
    return directory / hosted / length / f"{task}-00000-of-00001.parquet"
