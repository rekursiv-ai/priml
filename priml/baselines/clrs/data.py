"""CLRS-30 batches, drawn as the authors' ``examples/run.py`` draws them.

A port of the data pipeline of google-deepmind/clrs ``clrs/examples/run.py``
(``make_sampler``, ``make_multi_sampler``, ``create_samplers``) and of
``clrs/_src/dataset.py``'s ``create_dataset`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs).

One NumPy ``RandomState`` seeded with ``seed`` is the run's generator, as
``run.py``'s ``rng``: it first draws the model's key seed, then each sampler's
seed, training lengths first, then validation; and every training and
validation batch then draws its random ``pos`` from it, in the order the loop
asks for batches. Training samples each batch afresh, cycling through
``train_lengths``; validation serves random batches, with replacement, of a
fixed set of ``2 * multiplier * 32`` trajectories; test serves the
benchmark's published size-64 set (``scripts/prepare_data.py`` stages it) in
file order, its probes in the order TFDS returns them, sorted by name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Self, TypedDict, cast, override

from configgle import Fig
from numpy.lib.npyio import NpzFile

import numpy as np

from priml.baselines.clrs.model import Probe, probe
from priml.baselines.clrs.probing import DataPoint
from priml.baselines.clrs.samplers import (
    CLRS30,
    Features,
    Feedback,
    build_sampler,
    permutations_spec,
    pred_as_input_spec,
    process_permutations,
    process_pred_as_input,
    random_pos,
)
from priml.baselines.clrs.specs import (
    CLRS_30_ALGS,
    NUM_SAMPLES_MULTIPLIER,
    SPECS,
    Spec,
    Stage,
)
from priml.paths import resolve_working_dir
from priml.timer import CheckpointableStepTimer


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    import torch
else:
    from wrapt import lazy_import

    torch = lazy_import("torch")  # ~1050 ms; only as_batch converts lengths with it.


class Batch(TypedDict):
    """A batch as the step reads it: probes as tensors, and the hint lengths."""

    inputs: tuple[Probe, ...]
    hints: tuple[Probe, ...]
    lengths: torch.Tensor
    outputs: tuple[Probe, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Task:
    """One algorithm and the facts ``run.py`` keys on its name."""

    name: str
    """The algorithm (a key of ``SPECS``)."""

    pred_as_input: bool = False
    """Its constant ``pred_h`` hint is an input (``PRED_AS_INPUT_ALGOS``)."""

    sparse: bool = False
    """Its graphs are drawn at half the edge rates, else trajectories are very long."""

    haystack: bool = False
    """A string matcher: trained on one length, 5/4 of the longest training length."""


TASKS: Final[Mapping[str, Task]] = MappingProxyType(
    {
        name: Task(
            name=name,
            pred_as_input=name
            in {
                "binary_search",
                "minimum",
                "find_maximum_subarray_kadane",
                "matrix_chain_order",
                "lcs_length",
                "optimal_bst",
                "activity_selector",
                "task_scheduling",
                "naive_string_matcher",
                "kmp_matcher",
                "jarvis_march",
            },
            sparse=name in {"articulation_points", "bridges", "mst_kruskal"},
            haystack=name in {"naive_string_matcher", "kmp_matcher"},
        )
        for name in CLRS_30_ALGS
    },
)
"""Each benchmark algorithm's task."""


class Clrs:
    """Training, validation, and test batches of one algorithm, one shared generator."""

    class Config(Fig["Clrs"]):
        """The task, sizes, batch sizes, seed, and ``run.py``'s preprocessing flags."""

        task: Task = TASKS["bfs"]
        """The algorithm (``--algorithms``)."""

        train_lengths: list[int] = field(default_factory=lambda: [4, 7, 11, 13, 16])
        """Problem sizes trained on, cycled batch by batch (``--train_lengths``)."""

        val_length: int = 16
        """Problem size validated on; ``run.py``'s ``main`` passes the longest
        training length (``val_lengths``)."""

        batch_size: int = 32
        """Training trajectories per batch (``--batch_size``)."""

        eval_batch_size: int = 32
        """Validation and test trajectories per batch."""

        seed: int = 42
        """Seed of the run's generator (``--seed``)."""

        length_needle: int = -8
        """String matchers' needle length; negative draws it from ``[1, -value]``,
        0 keeps a fifth of the haystack (``--length_needle``)."""

        random_pos: bool = True
        """Redraw training and validation ``pos`` from the generator (``--random_pos``)."""

        enforce_permutations: bool = True
        """Split should-be permutations into pointer and first node (``--enforce_permutations``)."""

        enforce_pred_as_input: bool = True
        """Make a task's constant ``pred_h`` hint an input (``--enforce_pred_as_input``)."""

        max_steps_samples: int = 1000
        """Samples each training stream draws first to find the longest hint it
        pads to (the reference ``Sampler``'s 1000)."""

        base_dir: Path | str | None = None
        """Resource root supplied during parent finalization."""

        working_dir: Path | str = "/datasets/clrs"
        """Logical directory of ``scripts/prepare_data.py``'s test sets."""

        @override
        def finalize(self) -> Self:
            self.working_dir = resolve_working_dir(self.base_dir, self.working_dir)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.config = config
        self.rng = np.random.RandomState(config.seed)
        """The run's generator: seeds, then every batch's ``pos``."""
        self.key_seed = self.rng.randint(2**32)
        """Seed of the model's random keys, the generator's first draw."""
        task = config.task
        lengths = config.train_lengths
        if task.haystack:
            lengths = [max(lengths) * 5 // 4]
        self.sampler_kwargs: dict[str, object] = {
            "p": tuple(np.array([0.1 + 0.1 * i for i in range(9)]) / 2)
            if task.sparse
            else tuple(0.1 + 0.1 * i for i in range(9)),
        }
        """Distribution settings of training and validation samplers."""
        if config.length_needle:
            self.sampler_kwargs["length_needle"] = config.length_needle
        self.train_streams = [
            self._stream(length, "train", -1, randomize=config.random_pos)[0]
            for length in lengths
        ]
        """One on-the-fly stream per training length."""
        self.train_steps = 0
        """Training batches served; the next comes from ``train_steps % len(lengths)``."""
        multiplier = NUM_SAMPLES_MULTIPLIER.get(task.name, 1)
        self.val_stream, self.val_samples = self._stream(
            config.val_length,
            "val",
            2 * multiplier,
            randomize=config.random_pos,
        )
        """Validation batches, and the trajectories an evaluation reads."""
        self.test: tuple[Iterator[Feedback], int] | None = None
        """Test batches and their count, read from disk when first asked for."""
        self.dummy_batch = next(self.val_stream)
        """The validation batch ``main`` builds its model on; drawn here, before
        any training batch, so every later draw follows it."""
        self.timer_epoch = CheckpointableStepTimer()
        """Passes over the training data; the stream is endless, so never ticked."""

    def next_train(self) -> Feedback:
        """Return the next training batch, cycling through the training lengths."""
        stream = self.train_streams[self.train_steps % len(self.train_streams)]
        self.train_steps += 1
        return next(stream)

    def train_dataloader(self) -> Iterator[dict[str, object]]:
        """Yield training batches as the step reads them, without end."""
        while True:
            yield {**as_batch(self.next_train())}

    def eval_dataloader(self, split: str = "val") -> Iterator[Feedback]:
        """Yield one evaluation pass: batches until the split's count is read.

        As ``collect_and_eval`` reads them: a pass may end past the count, on
        a whole batch.

        Args:
          split: ``val`` or ``test``.

        Yields:
          batch: Each batch, in the generator's order.

        Raises:
          ValueError: ``split`` is neither ``val`` nor ``test``.

        """
        if split == "test":
            if self.test is None:
                self.test = self._test_stream()
            stream, count = self.test
        elif split == "val":
            stream, count = self.val_stream, self.val_samples
        else:
            raise ValueError(f"Evaluation splits are val and test, not {split!r}.")
        processed = 0
        while processed < count:
            feedback = next(stream)
            processed += feedback.outputs[0].data.shape[0]
            yield feedback

    class StateDict(TypedDict):
        """The pass timer; the generators' states are not saved."""

        timer_epoch: CheckpointableStepTimer.StateDict

    def state_dict(self) -> StateDict:
        """Return the pass timer's state."""
        return {"timer_epoch": self.timer_epoch.state_dict()}

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        """Restore the pass timer; a resumed run draws new data, not the original's."""
        state = cast(Clrs.StateDict, state_dict)
        self.timer_epoch.load_state_dict(state["timer_epoch"])

    def _stream(
        self,
        length: int,
        split: str,
        multiplier: int,
        *,
        randomize: bool,
    ) -> tuple[Iterator[Feedback], int]:
        """Return one size's batches and sample count (``make_sampler``, ``length > 0``)."""
        num_samples = CLRS30[split].num_samples * multiplier
        sampler = build_sampler(
            self.config.task.name,
            num_samples,
            seed=self.rng.randint(2**32),
            length=length,
            kwargs=self.sampler_kwargs,
            max_steps_samples=self.config.max_steps_samples,
        )
        batch_size = (
            self.config.batch_size if split == "train" else self.config.eval_batch_size
        )
        return self._processed(
            _drawn(sampler.next, batch_size),
            randomize=randomize,
        ), num_samples

    def _test_stream(self) -> tuple[Iterator[Feedback], int]:
        """Return the staged test set's batches, repeated, and its size."""
        path = Path(self.config.working_dir) / f"{self.config.task.name}_test.npz"
        if not path.is_file():
            # pragma: no mutate[diagnostic-text] start -- Only a person reads it.
            raise FileNotFoundError(
                f"{path} not found. Run `uv --quiet run --frozen python -m "
                "priml.baselines.clrs.scripts.prepare_data` first.",
            )
            # pragma: no mutate end
        with cast(NpzFile, np.load(path)) as archive:
            records = {key: archive[key] for key in archive.files}
        num_samples = len(records["lengths"])
        return (
            self._processed(
                _file_batches(
                    records,
                    self.config.task.name,
                    self.config.eval_batch_size,
                ),
                randomize=False,  # pragma: no mutate[truthiness] -- Only its truth value is read.
            ),
            num_samples,
        )

    def _processed(
        self,
        batches: Iterator[Feedback],
        *,
        randomize: bool,
    ) -> Iterator[Feedback]:
        """Apply ``make_sampler``'s steps: random ``pos``, ``pred`` as input, permutations."""
        config = self.config
        while True:
            batch = next(batches)
            feedback = random_pos(batch, self.rng) if randomize else batch
            if config.enforce_pred_as_input and config.task.pred_as_input:
                feedback = process_pred_as_input(feedback)
            if config.enforce_permutations:
                feedback = process_permutations(feedback)
            yield feedback


def as_batch(feedback: Feedback) -> Batch:
    """Return a batch as the step reads it: probes as tensors, lengths, outputs.

    Args:
      feedback: A batch of NumPy probes.

    Returns:
      batch: ``inputs``, ``hints``, and ``outputs`` as :class:`Probe` tuples;
        ``lengths`` a tensor.

    """
    return {
        "inputs": tuple(probe(p) for p in feedback.features.inputs),
        "hints": tuple(probe(p) for p in feedback.features.hints),
        "lengths": torch.from_numpy(feedback.features.lengths),
        "outputs": tuple(probe(p) for p in feedback.outputs),
    }


def processed_spec(config: Clrs.Config) -> Spec:
    """Return the task's spec after ``run.py``'s changes: ``pred`` as input, permutations.

    Args:
      config: The data's task and preprocessing flags.

    Returns:
      spec: The spec the network encodes and decodes.

    """
    spec = SPECS[config.task.name]
    if config.enforce_pred_as_input and config.task.pred_as_input:
        spec = pred_as_input_spec(spec)
    if config.enforce_permutations:
        spec = permutations_spec(spec)
    return spec


def _drawn(draw: Callable[[int], Feedback], batch_size: int) -> Iterator[Feedback]:
    """Yield ``draw(batch_size)`` forever (``_iterate_sampler``)."""
    while True:
        yield draw(batch_size)


# Probes come in TFDS's order, their keys sorted; hints are time-major.
def _file_batches(
    records: Mapping[str, np.ndarray],
    algorithm: str,
    batch_size: int,
) -> Iterator[Feedback]:
    """Serve staged records as ``create_dataset``'s ``repeat().batch()`` does."""
    spec = SPECS[algorithm]
    count = len(records["lengths"])
    keys = sorted(records)
    while True:
        for start in range(0, count, batch_size):
            rows = slice(start, start + batch_size)
            groups: dict[Stage, list[DataPoint]] = {stage: [] for stage in Stage}
            for key in keys:
                if key == "lengths":
                    continue
                stage_name, name = key.split("_", 1)
                stage, location, type_ = spec[name]
                if stage != Stage(stage_name):
                    raise ValueError(f"Staged key {key} names {name}, a {stage} probe.")
                data = records[key][rows]
                if stage == Stage.HINT:
                    data = np.swapaxes(data, 0, 1)
                groups[stage].append(
                    DataPoint(name=name, location=location, type_=type_, data=data),
                )
            yield Feedback(
                features=Features(
                    inputs=tuple(groups[Stage.INPUT]),
                    hints=tuple(groups[Stage.HINT]),
                    lengths=records["lengths"][rows],
                ),
                outputs=tuple(groups[Stage.OUTPUT]),
            )
