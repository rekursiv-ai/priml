"""Run xiaowu0162/LongMemEval's own code and save what the parity proofs compare.

The reference is https://github.com/xiaowu0162/LongMemEval at commit
9e0b455f4ef0e2ab8f2e582289761153549043fc (MIT). This module runs under the
reference's own interpreter (Python 3.9, NumPy 1.26.3, rank-bm25 0.2.2, the
versions of its ``requirements-*.txt``) with the clone on ``sys.path``;
``longmemeval_parity.py`` starts it and compares what it saves. It imports the
standard library, NumPy, and the clone, never ``loop``, and it is written for
Python 3.9. The parity script imports the deterministic stand-ins below
(:func:`hypothesis`, :func:`judge_reply`, :func:`note_reply`,
:class:`CharEncoding`) to give our side the same inputs; no priml library
module and no golden imports this file.

Three stages, each run through the authors' entry points unmodified:

- ``retrieval``: their ``run_retrieval.main`` with ``flat-bm25``, for each file
  and granularity, its ``multiprocessing.Pool`` replaced by an in-process pool
  (the worker reads its process name for a GPU id, so the process is named
  ``InlineWorker-1``); then their ``print_retrieval_metrics.py`` on the log.
  Every ``BM25Okapi.get_scores`` result is recorded. Run with NumPy's AVX-512
  kernels disabled (``NPY_DISABLE_CPU_FEATURES``; see ``introsort``).
- ``judge``: their ``evaluate_qa.py`` as ``__main__`` on a synthetic hypothesis
  per question, ``openai.OpenAI`` replaced by a recorder that answers with
  :func:`judge_reply`; then their ``print_qa_metrics.py`` on its log. No
  network is touched.
- ``prompts``: their ``run_generation.prepare_prompt`` on a deep copy of each
  instance (it deletes ``has_answer`` from the instance it is given) for every
  setting of :func:`prompt_settings`, the history counted by
  :class:`CharEncoding`, Chain-of-Note answered by :func:`note_reply`.

Run-hook (``longmemeval_parity.py`` runs it)::

    <venv>/bin/python -P longmemeval_reference.py <clone> <data> <out> <stage> <file>...
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, TypedDict, cast

import contextlib
import copy
import importlib
import io
import json
import multiprocessing
import runpy
import sys

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator, Mapping

    from numpy.typing import NDArray


FILES: Final = {
    "original_s": "longmemeval/longmemeval_s",
    "original_m": "longmemeval/longmemeval_m",
    "original_oracle": "longmemeval/longmemeval_oracle",
    "cleaned_s": "longmemeval-cleaned/longmemeval_s_cleaned.json",
    "cleaned_oracle": "longmemeval-cleaned/longmemeval_oracle.json",
}
"""Each staged file, by the name the outputs use, beneath the data root."""

GRANULARITIES: Final = ("session", "turn")
"""``run_retrieval.py``'s ``--granularity`` choices."""

NO_LIMIT: Final = 10**9
"""A history budget no history reaches."""


class PromptSetting(NamedTuple):
    """One call of ``prepare_prompt``: its reading flags."""

    chunks: str
    """``retriever_type``."""

    history_format: str
    """``json`` or ``nl``."""

    useronly: bool
    """Keep user turns only."""

    cot: bool
    """Step-by-step template."""

    topk: int
    """``topk_context``."""

    notes: bool
    """Chain-of-Note extraction first (``con``)."""

    budget: int
    """``max_retrieval_length``, in :class:`CharEncoding` tokens."""

    @property
    def name(self) -> str:
        """The setting's file name."""
        return (
            f"{self.chunks}.{self.history_format}.u{int(self.useronly)}"
            f".c{int(self.cot)}.k{self.topk}.n{int(self.notes)}.b{self.budget}"
        )


def prompt_settings(file: str) -> list[PromptSetting]:
    """Every reading setting compared on ``file``.

    Args:
      file: A key of :data:`FILES`.

    Returns:
      settings: On an oracle file every source, format, user filter, and
        template at a cut of 3, Chain-of-Note in both formats, the cut at 0,
        and two truncations; on an S file the full-history Chain-of-Note
        recipe and one turn-level setting; none on M.

    """
    sources = (
        "orig-session",
        "orig-turn",
        "oracle-session",
        "oracle-turn",
        "flat-session",
        "flat-turn",
        "no-retrieval",
    )
    if file.endswith("_s"):
        return [
            PromptSetting("orig-session", "json", False, True, 1000, False, NO_LIMIT),
            PromptSetting("orig-turn", "nl", True, False, 50, False, NO_LIMIT),
        ]
    if not file.endswith("_oracle"):
        return []
    settings = [
        PromptSetting(source, form, useronly, cot, 3, False, NO_LIMIT)
        for source in sources
        for form in ("json", "nl")
        for useronly in (False, True)
        for cot in (True, False)
    ]
    settings += [
        PromptSetting(source, form, False, True, 1000, True, NO_LIMIT)
        for source in sources
        for form in ("json", "nl")
    ]
    return [
        *settings,
        PromptSetting("orig-session", "json", False, True, 0, False, NO_LIMIT),
        PromptSetting("flat-session", "json", False, True, 0, False, NO_LIMIT),
        PromptSetting("orig-session", "json", False, True, 1000, False, 2000),
        PromptSetting("flat-turn", "nl", False, False, 5, False, 1500),
    ]


def hypothesis(index: int, instance: Mapping[str, object]) -> str:
    """Return a synthetic answer: some quote the gold one; all hold braces, non-ASCII."""
    answer = instance["answer"] if index % 3 else "something else"
    return f"Hypothesis {index} {{x}}: the answer is {answer}. Ünïcödé ✓"


def judge_reply(prompt: str) -> str:
    """Return a judge's reply, chosen by the prompt's length: two say yes, two no."""
    return ("Yes.", "no", " YES, mostly", "No, it is not.")[len(prompt) % 4]


def note_reply(prompt: str) -> str:
    """Return a reading note: the prompt's length and first characters, padded."""
    return f"  note {len(prompt)}: {prompt[:24]}  "


class CharEncoding:
    """A tiktoken-style encoding whose tokens are code points."""

    def encode(self, text: str, *, allowed_special: set[str]) -> list[int]:
        """Return each character's code point."""
        del allowed_special
        return [ord(character) for character in text]

    def decode(self, tokens: list[int]) -> str:
        """Return the characters of the code points."""
        return "".join(chr(token) for token in tokens)


def dump(clone: Path, data: Path, out: Path, stage: str, files: list[str]) -> None:
    """Run one stage on each file and save its outputs beneath ``out/stage``.

    Args:
      clone: The pinned LongMemEval checkout.
      data: The dataset root ``prepare_data.py`` staged.
      out: The measurement root.
      stage: ``retrieval``, ``judge``, or ``prompts``.
      files: Keys of :data:`FILES`.

    """
    sys.path.insert(0, str(clone))
    target = out / stage
    target.mkdir(parents=True, exist_ok=True)
    for file in files:
        if stage == "retrieval":
            for granularity in GRANULARITIES:
                _retrieval(clone, data / FILES[file], target, file, granularity)
        elif stage == "judge":
            _judge(clone, data / FILES[file], target, file)
        else:
            _prompts(data / FILES[file], out / "retrieval", target, file)


class _Retrieval(Protocol):
    """Their ``src.retrieval.run_retrieval`` module."""

    def parse_args(self) -> object: ...

    def main(self, args: object) -> None: ...


class _Okapi(Protocol):
    """Their ``rank_bm25.BM25Okapi`` class, as patched here."""

    def get_scores(self, query: list[str]) -> NDArray[np.float64]: ...


class _Bm25Module(Protocol):
    """The ``rank_bm25`` module."""

    BM25Okapi: type[_Okapi]


class _Generation(Protocol):
    """Their ``src.generation.run_generation`` module."""

    def prepare_prompt(
        self,
        entry: dict[str, object],
        *,
        retriever_type: str,
        topk_context: int,
        useronly: bool,
        history_format: str,
        cot: bool,
        tokenizer: CharEncoding,
        tokenizer_backend: str,
        max_retrieval_length: int,
        merge_key_expansion_into_value: str,
        con: bool,
        con_client: object,
        con_model: str,
    ) -> str: ...


class _Ranked(TypedDict):
    """One ranked item of their retrieval log, as read here."""

    corpus_id: str


class _Results(TypedDict):
    """Their ``retrieval_results``, as read here."""

    ranked_items: list[_Ranked]


class _Logged(TypedDict):
    """One line of their retrieval log, as read here."""

    question_id: str
    retrieval_results: _Results


class _InlinePool:
    """``multiprocessing.Pool``'s interface, running each task here, in order."""

    def __init__(self, processes: int) -> None:
        del processes

    def imap_unordered(
        self,
        func: Callable[[list[object]], list[object]],
        chunks: Iterable[list[object]],
    ) -> Iterator[list[object]]:
        for chunk in chunks:
            yield func(chunk)

    def close(self) -> None:
        """Nothing to release."""


def _retrieval(
    clone: Path,
    path: Path,
    target: Path,
    file: str,
    granularity: str,
) -> None:
    """Run their retrieval on one file at one granularity; save log, scores, prints."""
    module = cast("_Retrieval", importlib.import_module("src.retrieval.run_retrieval"))
    okapi = cast("_Bm25Module", importlib.import_module("rank_bm25")).BM25Okapi
    scores: list[NDArray[np.float64]] = []
    original = okapi.get_scores

    def recording(self: _Okapi, query: list[str]) -> NDArray[np.float64]:
        result = original(self, query)
        scores.append(result.copy())
        return result

    multiprocessing.current_process().name = "InlineWorker-1"
    with (
        _patched(multiprocessing, "Pool", _InlinePool),
        _patched(multiprocessing, "set_start_method", _ignore),
        _patched(okapi, "get_scores", recording),
    ):
        printed = _run(
            lambda: module.main(module.parse_args()),
            [
                "run_retrieval.py",
                "--in_file",
                str(path),
                "--out_dir",
                str(target),
                "--outfile_prefix",
                file,
                "--retriever",
                "flat-bm25",
                "--granularity",
                granularity,
            ],
        )
    log = target / f"{file}_retrievallog_{granularity}_flat-bm25"
    runtime = io.StringIO()
    with contextlib.redirect_stdout(runtime):
        np.show_runtime()
    (target / f"{file}_{granularity}.stdout").write_text(printed + runtime.getvalue())
    np.savez(
        target / f"{file}_{granularity}_scores.npz",
        scores=np.concatenate(scores),
        lengths=np.array([len(s) for s in scores]),
    )
    script = clone / "src/evaluation/print_retrieval_metrics.py"
    (target / f"{file}_{granularity}.printed").write_text(
        _run(
            lambda: runpy.run_path(str(script), run_name="__main__"),
            [str(script), str(log)],
        ),
    )


def _judge(clone: Path, path: Path, target: Path, file: str) -> None:
    """Run their judge on synthetic hypotheses; save requests, log, and prints."""
    instances = cast("list[dict[str, object]]", json.loads(path.read_text()))
    hypotheses = target / f"{file}.hypotheses.jsonl"
    hypotheses.write_text(
        "".join(
            json.dumps(
                {
                    "question_id": instance["question_id"],
                    "hypothesis": hypothesis(i, instance),
                },
            )
            + "\n"
            for i, instance in enumerate(instances)
        ),
    )
    requests: list[dict[str, object]] = []
    openai = importlib.import_module("openai")
    script = clone / "src/evaluation/evaluate_qa.py"
    with _patched(openai, "OpenAI", _client_class(requests, judge_reply)):
        printed = _run(
            lambda: runpy.run_path(str(script), run_name="__main__"),
            [str(script), "gpt-4o", str(hypotheses), str(path)],
        )
    (target / f"{file}.stdout").write_text(printed)
    (target / f"{file}.requests.jsonl").write_text(
        "".join(json.dumps(request) + "\n" for request in requests),
    )
    metrics = clone / "src/evaluation/print_qa_metrics.py"
    log = Path(f"{hypotheses}.eval-results-gpt-4o")
    (target / f"{file}.printed").write_text(
        _run(
            lambda: runpy.run_path(str(metrics), run_name="__main__"),
            [str(metrics), str(log), str(path)],
        ),
    )


def _prompts(path: Path, retrieval: Path, target: Path, file: str) -> None:
    """Run their ``prepare_prompt`` for every setting; save prompts and note requests."""
    settings = prompt_settings(file)
    if not settings:
        return
    module = cast(
        "_Generation",
        importlib.import_module("src.generation.run_generation"),
    )
    instances = cast("list[dict[str, object]]", json.loads(path.read_text()))
    ranked = {
        granularity: _ranked(retrieval / f"{file}_retrievallog_{granularity}_flat-bm25")
        for granularity in GRANULARITIES
    }
    folder = target / file
    folder.mkdir(parents=True, exist_ok=True)
    for setting in settings:
        lines: list[str] = []
        for instance in instances:
            entry = copy.deepcopy(instance)
            entry["retrieval_results"] = {
                "ranked_items": [
                    {"corpus_id": doc_id}
                    for doc_id in ranked.get(setting.chunks.rsplit("-", 1)[-1], {}).get(
                        str(instance["question_id"]),
                        [],
                    )
                ],
            }
            lines.append(json.dumps(_prompt(module, entry, setting)) + "\n")
        (folder / f"{setting.name}.jsonl").write_text("".join(lines))


def _prompt(
    module: _Generation,
    entry: dict[str, object],
    setting: PromptSetting,
) -> dict[str, object]:
    """One ``prepare_prompt`` call: its prompt or its error, and its note requests."""
    requests: list[dict[str, object]] = []
    client = _client_class(requests, note_reply)()
    record: dict[str, object] = {"question_id": entry["question_id"]}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            record["prompt"] = module.prepare_prompt(
                entry,
                retriever_type=setting.chunks,
                topk_context=setting.topk,
                useronly=setting.useronly,
                history_format=setting.history_format,
                cot=setting.cot,
                tokenizer=CharEncoding(),
                tokenizer_backend="openai",
                max_retrieval_length=setting.budget,
                merge_key_expansion_into_value="none",
                con=setting.notes,
                con_client=client,
                con_model="reader-model",
            )
    except Exception as error:  # noqa: BLE001 -- Their raise is a measured outcome.
        record["error"] = type(error).__name__
    record["requests"] = requests
    return record


def _ranked(log: Path) -> dict[str, list[str]]:
    """Each question's ranked ids from their retrieval log."""
    ranked: dict[str, list[str]] = {}
    with log.open() as lines:
        for line in lines:
            entry = cast("_Logged", json.loads(line))
            ranked[entry["question_id"]] = [
                item["corpus_id"] for item in entry["retrieval_results"]["ranked_items"]
            ]
    return ranked


def _client_class(
    requests: list[dict[str, object]],
    reply: Callable[[str], str],
) -> Callable[..., object]:
    """Return an ``OpenAI`` stand-in recording each request, answering with ``reply``."""

    class Message(NamedTuple):
        content: str

    class Choice(NamedTuple):
        message: Message

    class Completion(NamedTuple):
        choices: list[Choice]

    class Completions:
        def create(self, **kwargs: object) -> Completion:
            requests.append(kwargs)
            messages = cast("list[dict[str, str]]", kwargs["messages"])
            return Completion([Choice(Message(reply(messages[0]["content"])))])

    class Chat:
        completions = Completions()

    class Client:
        def __init__(self, api_key: object = None, base_url: object = None) -> None:
            del api_key, base_url
            self.chat = Chat()

    return Client


def _run(call: Callable[[], object], argv: list[str]) -> str:
    """Call ``call`` with ``sys.argv`` set to ``argv``; return what it printed."""
    saved = sys.argv
    sys.argv = argv
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            call()
    finally:
        sys.argv = saved
    return buffer.getvalue()


@contextlib.contextmanager
def _patched(owner: object, name: str, value: object) -> Generator[None]:
    """Set ``owner.name`` to ``value`` for the block."""
    saved = cast(object, getattr(owner, name))
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, saved)


def _ignore(*args: object, **kwargs: object) -> None:
    """Accept and drop a call."""
    del args, kwargs


if __name__ == "__main__":
    dump(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        sys.argv[4],
        sys.argv[5:],
    )
