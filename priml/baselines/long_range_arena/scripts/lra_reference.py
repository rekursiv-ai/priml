"""Run google-research/long-range-arena's own ListOps code and save what the parity proofs compare.

The reference is https://github.com/google-research/long-range-arena at commit
cd31e5c6b8e5bceabd28de2d2afb23f7ae5d36d8 (Apache-2.0). This module runs under
the reference's own interpreter (Python 3.9; jax 0.2.25, jaxlib 0.1.74,
flax 0.3.6, tensorflow 2.8.4, tensorflow-text 2.8.2, tensorflow-datasets
4.5.2), with the clone on ``PYTHONPATH``; ``lra_parity.py`` starts it and
compares what it saves. It imports numpy and, through ``importlib``, their
stack, never ``loop``, so the reference runs exactly as its authors' code
runs. No priml library module and no golden imports it.

Their recipe draws from four unseeded sources. Each is pinned here, without
editing a file of theirs, and the port takes the same pins:

- ``random`` in their generator: seeded, and every draw counted by call site.
- ``set`` in their generator and in their vocabulary build: an
  insertion-ordered set, since CPython's order depends on the hash seed.
- ``make_csv_dataset``'s shuffle and ``Dataset.shuffle``: identity orders.
- ``jax._src.random._random_bits``, JAX's lowest primitive: a fixed
  formula of the draw's shape, its ordinal among draws of that shape, and the
  element index (:func:`pinned_bits`). The jitted samplers above it are
  unwrapped so each call reaches the pin; their arithmetic (uniform from bits,
  ``erf_inv``, truncation, Bernoulli) runs unmodified on top.

Run-hook (``lra_parity.py`` runs it)::

    <venv>/bin/python lra_reference.py <clone> <out> <stage>
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from types import FrameType, FunctionType
from typing import TYPE_CHECKING, Final, Protocol, cast

import ast
import importlib
import inspect
import json
import random
import sys
import traceback
import zipfile

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence


SMALL: Final = {
    "num_train_samples": 40,
    "num_valid_samples": 24,
    "num_test_samples": 26,
    "max_depth": 4,
    "max_args": 5,
    "min_length": 6,
    "max_length": 60,
}
"""A small generation: their flags at sizes whose run takes a second."""

FULL: Final = {
    "num_train_samples": 96_000,
    "num_valid_samples": 2_000,
    "num_test_samples": 2_000,
    "max_depth": 10,
    "max_args": 10,
    "min_length": 500,
    "max_length": 2_000,
}
"""Their generator's defaults: the data exp000 trains on."""

PIPELINES: Final = {"small": (9, 4), "full": (2_000, 32)}
"""``max_length`` and ``batch_size`` of each pipeline run: the small one cuts
examples (their lengths reach 59), the full one is exp000's."""

GENERATOR_SEED: Final = 0
"""``random.seed`` before their generator runs."""

TRAIN_BATCHES: Final = 3_008
"""Training batches recorded: the 3,000 of a full pass and 8 of the next."""

SMOKE: Final = {
    "batch_size": 3,
    "max_length": 8,
    "emb_dim": 4,
    "num_heads": 2,
    "qkv_dim": 10,
    "mlp_dim": 7,
    "num_layers": 2,
}
"""A tiny model of exp000's recipe: batch 3, 9 positions with ``CLS``, width 4,
2 heads of 5, MLP 7, 2 layers; the axes that meet are distinct."""

STEPS: Final = 5
"""Training updates compared."""

EVAL_BATCHES: Final = 3
"""Validation batches their evaluation after the updates scores (``num_eval_steps``)."""

SCHEDULE_STEPS: Final = 5_100
"""Updates whose rate is recorded: the 5,000 of the recipe and some past."""

WIDE: Final = {"batch_size": 3, "max_length": 8, "num_layers": 1}
"""exp000's widths (512 wide, 8 heads of 64, MLP 1,024) in one layer, on
batches of 3 examples of 9 positions with ``CLS``."""

TRAIN_SIZES: Final = {"train_smoke": SMOKE, "train_wide": WIDE}
"""Their config overrides of each ``train`` stage, run eagerly on the small data."""

TRAIN_STAGES: Final = tuple(TRAIN_SIZES)
"""The ``train`` stages."""

STAGES: Final = (
    "generate_small",
    "generate_full",
    "pipeline_small",
    "pipeline_full",
    "schedule",
    "metric_small",
    "metric_full",
    *TRAIN_STAGES,
)
"""Every stage, in the order ``lra_parity.py`` runs them."""

PIN_STEP: Final = 0x9E3779B97F4A7C15
"""Multiplier of the element index in :func:`pinned_bits`."""

PIN_SALT: Final = 0xBF58476D1CE4E5B9
"""Multiplier of the draw's ordinal in :func:`pinned_bits`."""

PIN_OFFSET: Final = 0x94D049BB133111EB
"""Constant of :func:`pinned_bits`."""


def pinned_bits(shape: tuple[int, ...], ordinal: int, bit_width: int) -> np.ndarray:
    """Return the pinned unsigned bits of one draw.

    Element ``i`` of the ``ordinal``-th draw of ``shape`` is
    ``((i + 1) * PIN_STEP + ordinal * PIN_SALT + PIN_OFFSET) mod 2**bit_width``
    with odd 64-bit constants, so the floats made from it cover [0, 1) evenly
    and a draw differs from every other draw of its shape.

    Args:
      shape: The draw's shape.
      ordinal: Draws of this shape and width before it.
      bit_width: 32 or 64.

    Returns:
      bits: ``uint32`` or ``uint64`` array of ``shape``.

    """
    count = int(np.prod(shape))
    # uint64 arithmetic wraps modulo 2**64, whose low 32 bits are the value modulo 2**32.
    index = np.arange(1, count + 1, dtype=np.uint64)
    base = np.uint64((ordinal * PIN_SALT + PIN_OFFSET) % (1 << 64))
    values = index * np.uint64(PIN_STEP) + base
    if bit_width == 32:
        values = values.astype(np.uint32)
    return values.reshape(shape)


class InsertionOrderedSet:
    """A ``set`` whose iteration order is insertion order (pins CPython's hash order)."""

    def __init__(self, items: Iterable[object] = ()) -> None:
        self._items: dict[object, None] = {}
        self.update(items)

    def add(self, item: object) -> None:
        """Insert ``item`` if absent."""
        self._items.setdefault(item)

    def update(self, items: Iterable[object]) -> None:
        """Insert each of ``items`` in order."""
        for item in items:
            self.add(item)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[object]:
        return iter(self._items)

    def __contains__(self, item: object) -> bool:
        return item in self._items


class CountedRandom:
    """Their ``random`` module, seeded, counting each draw by its caller's line.

    The caller is read from the frame directly: their generator draws tens of
    millions of times, too many to walk the stack each time.
    """

    def __init__(self, seed: int) -> None:
        self._random = random.Random(seed)  # noqa: S311 -- Their generator draws from Python's Mersenne Twister.
        self.sites: Counter[str] = Counter()

    def random(self) -> float:
        """Draw as ``random.random``."""
        self._count()
        return self._random.random()

    def choice(self, seq: Sequence[object]) -> object:
        """Draw as ``random.choice``."""
        self._count()
        return self._random.choice(seq)

    def randint(self, a: int, b: int) -> int:
        """Draw as ``random.randint``."""
        self._count()
        return self._random.randint(a, b)

    def _count(self) -> None:
        # Up past this file's frames (the draw method) and any installed wrapper of
        # them (a profiler, a mutation tool) to their drawing line.
        caller = cast(FrameType, cast(FrameType, inspect.currentframe()).f_back)
        while (
            caller.f_code.co_filename == __file__
            or "site-packages" in caller.f_code.co_filename
        ):
            caller = cast(FrameType, caller.f_back)
        path = Path(caller.f_code.co_filename)
        self.sites[f"{path.parent.name}/{path.name}:{caller.f_lineno}"] += 1


def generate(clone: Path, out: Path, sizes: dict[str, int]) -> dict[str, object]:
    """Run their generator's ``main`` under the pins, writing its three files.

    Args:
      clone: The pinned checkout.
      out: Directory receiving ``basic_{train,val,test}.tsv``.
      sizes: Their flags.

    Returns:
      record: Draws per call site.

    """
    sys.path.insert(0, str(clone))
    listops = importlib.import_module("lra_benchmarks.data.listops")
    shim = CountedRandom(GENERATOR_SEED)
    _swap(listops, "random", shim)
    _swap(listops, "set", InsertionOrderedSet)
    flags = cast(_Flags, _member(importlib.import_module("absl.flags"), "FLAGS"))
    argv = ["listops", f"--output_dir={out}", "--task=basic"]
    argv += [f"--{name}={value}" for name, value in sizes.items()]
    flags(argv)
    cast(Callable[[list[str]], None], _member(listops, "main"))(["listops"])
    return {"sites": dict(shim.sites)}


class _Encoder(Protocol):
    vocab_size: int
    tokens: list[str]


class _Dataset(Protocol):
    def repeat(self) -> _Dataset: ...

    def __iter__(self) -> Iterator[Mapping[str, _Tensor]]: ...


class _Tensor(Protocol):
    def numpy(self) -> np.ndarray: ...


def pipeline(
    clone: Path,
    data: Path,
    *,
    max_length: int,
    batch_size: int,
) -> dict[str, np.ndarray]:
    """Run their ``get_datasets`` under the identity orders and read every batch.

    Args:
      clone: The pinned checkout.
      data: Directory of ``basic_{train,val,test}.tsv``, with a trailing slash
        added as their path joining needs.
      max_length: Their ``max_length``.
      batch_size: Their ``batch_size``.

    Returns:
      record: Each split's ``inputs`` (``uint8``), ``targets`` (``int32``) and
        batch ``sizes``; the vocabulary's ``tokens`` and ``vocab_size``. The
        training split is read through ``repeat`` for ``TRAIN_BATCHES`` batches
        or two passes, whichever is fewer.

    """
    get = _pin_pipeline(clone)
    train, val, test, encoder = get(
        n_devices=1,
        task_name="basic",
        data_dir=f"{data}/",
        batch_size=batch_size,
        max_length=max_length,
    )
    record: dict[str, np.ndarray] = {
        "tokens": np.array(encoder.tokens),
        "vocab_size": np.array(encoder.vocab_size),
    }
    with (data / "basic_train.tsv").open() as f:
        rows = sum(1 for _ in f) - 1
    passes = -(-rows // batch_size)
    for split, dataset, limit in (
        ("train", train.repeat(), min(TRAIN_BATCHES, 2 * passes)),
        ("val", val, None),
        ("test", test, None),
    ):
        record |= _batches(split, dataset, limit)
    return record


class JaxPins:
    """Pins ``jax._src.random._random_bits`` to :func:`pinned_bits`, logging each draw.

    Ordinals count per ``(shape, bit_width)`` and restart at every call of a
    compiled function (:meth:`compiled`), so a traced program's draws are
    numbered from 0 within it, as the port numbers each update's.
    """

    def __init__(self) -> None:
        self.random = importlib.import_module("jax._src.random")
        self.jnp = importlib.import_module("jax.numpy")
        self.counts: Counter[tuple[tuple[int, ...], int]] = Counter()
        self.calls = 0
        """Calls of compiled functions so far."""
        self.draws: list[tuple[tuple[int, ...], int, int, str, int]] = []
        """Each draw's shape, bit width, ordinal, call site, and the compiled call
        it was traced in, in trace order."""
        self.sites: Counter[str] = Counter()
        """Draws per call site."""

    def install(self) -> None:
        """Replace the primitive and unwrap the jitted samplers that call it."""
        _swap(self.random, "_random_bits", self.bits)
        for name in (
            "_uniform",
            "_normal",
            "_normal_real",
            "_truncated_normal",
            "_bernoulli",
        ):
            _swap(self.random, name, _member(self.random, name, "__wrapped__"))

    def bits(self, key: object, bit_width: int, shape: object) -> object:
        """Return the pinned bits of one draw, logging it.

        Args:
          key: Their PRNG key; unused, the bits are pinned.
          bit_width: 32 or 64.
          shape: The draw's shape, a tuple or their ``NamedShape``.

        Returns:
          bits: :func:`pinned_bits` as a JAX array.

        """
        del key
        positional = tuple(cast(tuple[int, ...], getattr(shape, "positional", shape)))
        ordinal = self.counts[positional, bit_width]
        self.counts[positional, bit_width] += 1
        site = _call_site(skip="jax")
        self.draws.append((positional, bit_width, ordinal, site, self.calls))
        self.sites[site] += 1
        return cast(Callable[[np.ndarray], object], _member(self.jnp, "asarray"))(
            pinned_bits(positional, ordinal, bit_width),
        )

    def compiled(
        self,
        transform: Callable[..., Callable[..., object]],
    ) -> Callable[..., Callable[..., object]]:
        """Wrap ``jax.jit`` or ``jax.pmap`` so each call of its result restarts the ordinals.

        Args:
          transform: ``jax.jit`` or ``jax.pmap``.

        Returns:
          wrapped: The transform, its results counting calls and restarting ordinals.

        """

        def wrapped(
            fun: Callable[..., object],
            *args: object,
            **kwargs: object,
        ) -> Callable[..., object]:
            compiled = transform(fun, *args, **kwargs)

            def call(*call_args: object, **call_kwargs: object) -> object:
                self.counts.clear()
                self.calls += 1
                return compiled(*call_args, **call_kwargs)

            return call

        return wrapped


def run_main(
    clone: Path,
    data: Path,
    model_dir: Path,
    overrides: dict[str, object],
) -> dict[str, np.ndarray]:
    """Run their ``listops/train.py`` ``main`` under every pin, recording each update.

    Their flags are parsed as their command line parses them: the
    ``transformer_base.py`` config with ``--config.<field>`` overrides. Every
    call of their pmapped ``train_step`` and ``eval_step`` is recorded with its
    inputs and outputs, and every summary scalar is kept.

    Nothing is compiled: ``jax.disable_jit`` executes each ``jit`` op by op,
    and, since ``disable_jit`` does not reach ``pmap`` in jax 0.2.25
    (measured), each ``pmap`` over the one device becomes a ``vmap`` over the
    same leading axis, which binds the same axis name for their collectives
    and also executes op by op.

    Args:
      clone: The pinned checkout.
      data: Directory of ``basic_{train,val,test}.tsv``.
      model_dir: Their ``--model_dir``; must be empty, as a restored
        checkpoint would skip the updates.
      overrides: ``--config.<field>`` values.

    Returns:
      record: ``init`` parameters, per-update ``states``, ``metrics``,
        ``eval`` per-batch metrics, ``scalars``, and the pinned ``draws`` and
        their ``sites``.

    """
    # Their checkout on the path first: everything below imports from it.
    _pin_pipeline(clone)
    jax = importlib.import_module("jax")
    pins = JaxPins()
    pins.install()
    train = importlib.import_module("lra_benchmarks.listops.train")
    flags = cast(_Flags, _member(importlib.import_module("absl.flags"), "FLAGS"))
    argv = [
        "train",
        f"--config={clone}/lra_benchmarks/listops/configs/transformer_base.py",
        f"--model_dir={model_dir}",
        f"--data_dir={data}/",
    ]
    argv += [f"--config.{name}={value}" for name, value in overrides.items()]
    # ml_collections reads the ``--config.<field>`` overrides from ``sys.argv``.
    sys.argv = argv
    flags(argv)
    record: dict[str, np.ndarray] = {}
    jit = cast(Callable[..., Callable[..., object]], _member(jax, "jit"))
    pmap = cast(Callable[..., Callable[..., object]], _member(jax, "pmap"))
    vmap = cast(Callable[..., Callable[..., object]], _member(jax, "vmap"))
    _swap(jax, "jit", pins.compiled(jit))
    _swap(jax, "pmap", _recording_pmap(pins.compiled(_eager_pmap(vmap)), record))
    tensorboard = _member(train, "tensorboard")
    recorders: list[_Recorder] = []

    def summary_writer(directory: object) -> _Recorder:
        del directory
        recorder = _Recorder()
        recorders.append(recorder)
        return recorder

    writer = _swap(tensorboard, "SummaryWriter", summary_writer)
    disable_jit = cast(
        Callable[[], AbstractContextManager[object]],
        _member(jax, "disable_jit"),
    )
    try:
        with disable_jit():
            cast(Callable[[list[str]], None], _member(train, "main"))(["train"])
    finally:
        _swap(jax, "jit", jit)
        _swap(jax, "pmap", pmap)
        _swap(tensorboard, "SummaryWriter", writer)
    record["scalars"] = np.array(json.dumps([s for r in recorders for s in r.scalars]))
    record["draws"] = np.array(json.dumps(pins.draws))
    record["sites"] = np.array(json.dumps(dict(pins.sites)))
    record |= masks(pins)
    return record


DROPOUT_SITES: Final = ("nn/stochastic.py:", "nn/attention.py:")
"""Where their dropout and attention dropout draw: prefixes of :func:`_call_site`'s ``file:line``."""


def masks(pins: JaxPins) -> dict[str, np.ndarray]:
    """Their keep masks of the first update's dropout draws, from their ``bernoulli``.

    Each draw of the first ``train_step`` program is replayed outside ``jit``
    through their ``jax.random.bernoulli`` at their keep rate, with the pin
    set to that draw's ordinal: the same bits and the same comparison their
    traced program made.

    Args:
      pins: The installed pins, holding the run's draws.

    Returns:
      masks: ``mask{k}`` ``uint8`` arrays, in the first update's draw order.

    """
    random = importlib.import_module("jax.random")
    bernoulli = cast(Callable[..., object], _member(random, "bernoulli"))
    key = cast(Callable[[int], object], _member(random, "PRNGKey"))(0)
    dropout = [d for d in pins.draws if d[3].startswith(DROPOUT_SITES)]
    calls = sorted({d[4] for d in dropout})
    # The calls tracing dropout: the init (train mode), the forward, then the update.
    update = [d for d in dropout if d[4] == calls[-1]]
    out: dict[str, np.ndarray] = {}
    for index, (shape, width, ordinal, _, _) in enumerate(update):
        pins.counts.clear()
        pins.counts[shape, width] = ordinal
        out[f"mask{index}"] = np.asarray(bernoulli(key, 0.9, shape)).astype(np.uint8)
    return out


METRIC_SEED: Final = 1
"""Seed of the NumPy generator of the fixed logits the metric proof scores."""


def metric(clone: Path, data: Path, batch_size: int) -> dict[str, np.ndarray]:
    """Score fixed logits over the validation split with their ``run_eval``.

    Their ``run_eval`` is the function nested in ``main``; its source is
    compiled from their ``train.py`` with ``p_eval_step`` bound to their
    ``compute_metrics`` under ``pmap`` on logits drawn from a fixed NumPy
    generator, one batch at a time, for the batches their pipeline serves.

    Args:
      clone: The pinned checkout.
      data: Directory of ``basic_{train,val,test}.tsv``.
      batch_size: Their ``batch_size``.

    Returns:
      record: Each batch's ``logits{i}``, ``targets{i}`` and ``metrics{i}/<name>``,
        and the ``summary/<name>``.

    """
    get = _pin_pipeline(clone)
    jax = importlib.import_module("jax")
    train = importlib.import_module("lra_benchmarks.listops.train")
    _, val, _, _ = get(
        n_devices=1,
        task_name="basic",
        data_dir=f"{data}/",
        batch_size=batch_size,
        max_length=2000,
    )
    compute = cast(Callable[..., object], _member(train, "compute_metrics"))

    def compute_batch(logits: object, targets: object) -> object:
        return compute(logits, targets, None)

    p_compute = cast(Callable[..., Callable[..., object]], _member(jax, "pmap"))(
        compute_batch,
        axis_name="batch",
    )
    rng = np.random.RandomState(METRIC_SEED)
    record: dict[str, np.ndarray] = {}

    def p_eval_step(target: object, batch: dict[str, np.ndarray]) -> object:
        del target
        index = sum(1 for k in record if k.startswith("logits"))
        targets = np.asarray(batch["targets"])
        logits = (3 * rng.standard_normal((*targets.shape, 10))).astype(np.float32)
        record[f"logits{index}"] = logits[0]
        record[f"targets{index}"] = targets[0]
        out = p_compute(logits, targets)
        record.update(_flatten(out, f"metrics{index}/"))
        return out

    namespace: dict[str, object] = {
        **cast(dict[str, object], vars(train)),
        "p_eval_step": p_eval_step,
        "optimizer": _Target(),
    }
    run_eval = _nested_function(
        clone / "lra_benchmarks/listops/train.py",
        "main",
        "run_eval",
        namespace,
    )
    record.update(_flatten(run_eval(val), "summary/"))
    return record


def schedule(clone: Path, steps: int) -> np.ndarray:
    """Their rate at updates ``0 .. steps - 1``, computed by their function under ``pmap``.

    Args:
      clone: The pinned checkout.
      steps: Updates.

    Returns:
      rates: ``float32`` ``[steps]``.

    """
    sys.path.insert(0, str(clone))
    jax = importlib.import_module("jax")
    jnp = importlib.import_module("jax.numpy")
    utils = importlib.import_module("lra_benchmarks.utils.train_utils")
    create = cast(
        Callable[..., Callable[[object], object]],
        _member(utils, "create_learning_rate_scheduler"),
    )
    rate = create(base_learning_rate=0.05)
    pmapped = cast(Callable[..., Callable[[object], object]], _member(jax, "pmap"))(
        rate,
    )
    asarray = cast(Callable[..., object], _member(jnp, "asarray"))
    return np.array(
        [
            np.asarray(pmapped(asarray([step], dtype=np.int32)))[0]
            for step in range(steps)
        ],
    )


def save_arrays(path: Path, record: Mapping[str, np.ndarray]) -> None:
    """Write ``record`` as an ``.npz`` that ``np.load`` reads: one ``.npy`` per key."""
    with zipfile.ZipFile(path, "w") as archive:
        for key, value in record.items():
            with archive.open(f"{key}.npy", "w") as member:
                np.lib.format.write_array(member, np.asanyarray(value))


def dump(clone: Path, out: Path, stage: str) -> None:
    """Run one stage, saving its measurements under ``out``.

    Args:
      clone: The pinned checkout.
      out: The measurements' directory; made if absent.
      stage: ``generate_<size>``, ``pipeline_<size>``, ``metric_<size>``
        (``small`` or ``full``), ``schedule``, or one of :data:`TRAIN_STAGES`.

    Raises:
      ValueError: For an unknown stage.

    """
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}.")
    out.mkdir(parents=True, exist_ok=True)
    if stage.startswith("generate_"):
        name = stage.removeprefix("generate_")
        target = out / f"generated_{name}"
        target.mkdir(exist_ok=True)
        record = generate(clone, target, {"small": SMALL, "full": FULL}[name])
        (target / "sites.json").write_text(json.dumps(record))
    elif stage.startswith("pipeline_"):
        name = stage.removeprefix("pipeline_")
        max_length, batch_size = PIPELINES[name]
        record = pipeline(
            clone,
            out / f"generated_{name}",
            max_length=max_length,
            batch_size=batch_size,
        )
        save_arrays(out / f"pipeline_{name}.npz", record)
    elif stage.startswith("metric_"):
        name = stage.removeprefix("metric_")
        batch_size = PIPELINES[name][1]
        save_arrays(
            out / f"{stage}.npz",
            metric(clone, out / f"generated_{name}", batch_size),
        )
    elif stage == "schedule":
        np.save(out / "schedule.npy", schedule(clone, SCHEDULE_STEPS))
    else:
        overrides: dict[str, object] = {
            "num_train_steps": STEPS,
            "eval_frequency": STEPS - 1,
            "num_eval_steps": EVAL_BATCHES,
            "save_checkpoints": False,
            **TRAIN_SIZES[stage],
        }
        model_dir = out / f"{stage}_model"
        model_dir.mkdir(exist_ok=True)
        record = run_main(clone, out / "generated_small", model_dir, overrides)
        save_arrays(out / f"{stage}.npz", record)


def _eager_pmap(
    vmap: Callable[..., Callable[..., object]],
) -> Callable[..., Callable[..., object]]:
    """``pmap`` over one device as a ``vmap``: same axis, same axis name, op by op."""

    def eager_pmap(
        fun: Callable[..., object],
        axis_name: str | None = None,
    ) -> Callable[..., object]:
        return vmap(fun, axis_name=axis_name)

    return eager_pmap


class _Flags(Protocol):
    def __call__(self, argv: list[str]) -> list[str]: ...


def _identity_shuffle(dataset: object, *args: object, **kwargs: object) -> object:
    """``Dataset.shuffle`` pinned to the identity order."""
    del args, kwargs
    return dataset


def _batches(split: str, dataset: _Dataset, limit: int | None) -> dict[str, np.ndarray]:
    """Read ``limit`` batches (or all) of one split as their loop reads them."""
    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for index, batch in enumerate(dataset):
        if limit is not None and index >= limit:
            break
        inputs.append(batch["inputs"].numpy())
        targets.append(batch["targets"].numpy())
    stacked = np.concatenate(inputs)
    if stacked.max() > 255:
        raise ValueError(f"{split} holds an id above 255.")
    return {
        f"{split}_inputs": stacked.astype(np.uint8),
        f"{split}_targets": np.concatenate(targets),
        f"{split}_sizes": np.array([len(b) for b in inputs]),
    }


class _Recorder:
    """Their ``SummaryWriter``'s interface: keeps every scalar."""

    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []

    def scalar(self, tag: str, value: object, step: int) -> None:
        """Keep one scalar."""
        self.scalars.append((tag, float(cast(float, value)), step))

    def flush(self) -> None:
        """Nothing to flush."""


# Keys: ``init/<param>``; ``forward/{eval,train}``; per update ``i``,
# ``update{i}/{params,moments,batch,metrics}/<path>`` and ``update{i}/step``; per
# evaluation batch ``j``, ``eval{j}/{metrics,batch}/<path>``.
def _recording_pmap(
    pmap: Callable[..., Callable[..., object]],
    record: dict[str, np.ndarray],
) -> Callable[..., Callable[..., object]]:
    """``jax.pmap`` whose train and eval steps record what they take and return."""
    counts: Counter[str] = Counter()

    def wrapped(
        fun: Callable[..., object],
        *args: object,
        **kwargs: object,
    ) -> Callable[..., object]:
        compiled = pmap(fun, *args, **kwargs)
        name = cast(FunctionType, getattr(fun, "func", fun)).__name__

        def call(*call_args: object, **call_kwargs: object) -> object:
            index = counts[name]
            counts[name] += 1
            if name == "train_step" and not index:
                # Before the update, so its program is the last to draw.
                target = _member(call_args[0], "target")
                record.update(_flatten(target, "init/"))
                inputs = cast(dict[str, object], call_args[1])["inputs"]
                rng = call_kwargs["dropout_rng"]
                record.update(_flatten(_forward(pmap, target, inputs, rng), "forward/"))
            out = compiled(*call_args, **call_kwargs)
            if name == "train_step":
                optimizer, metrics, _ = cast(tuple[object, object, object], out)
                state = _member(optimizer, "state")
                prefix = f"update{index}/"
                record.update(
                    _flatten(_member(optimizer, "target"), f"{prefix}params/"),
                )
                record.update(
                    _flatten(_member(state, "param_states"), f"{prefix}moments/"),
                )
                record.update(_flatten(call_args[1], f"{prefix}batch/"))
                record.update(_flatten(metrics, f"{prefix}metrics/"))
                record[f"{prefix}step"] = np.asarray(_member(state, "step"))
            elif name == "eval_step":
                record.update(_flatten(out, f"eval{index}/metrics/"))
                record.update(_flatten(call_args[1], f"eval{index}/batch/"))
            return out

        return call

    return wrapped


class _Model(Protocol):
    def __call__(self, inputs: object, *, train: bool) -> object: ...


def _forward(
    pmap: Callable[..., Callable[..., object]],
    model: object,
    inputs: object,
    rng: object,
) -> dict[str, np.ndarray]:
    """Their model's logits on ``inputs``: in eval mode, and in train mode as ``train_step`` runs it."""
    stochastic = cast(
        Callable[[object], AbstractContextManager[object]],
        _member(importlib.import_module("flax.deprecated.nn"), "stochastic"),
    )
    split = cast(
        Callable[[object], tuple[object, object]],
        _member(importlib.import_module("jax.random"), "split"),
    )

    def evaluate(target: _Model, x: object) -> object:
        return target(x, train=False)

    def train(target: _Model, x: object, key: object) -> object:
        # As their train_step: split the key, then run the model under the first half.
        dropout_rng, _ = split(key)
        with stochastic(dropout_rng):
            return target(x, train=True)

    return {
        "eval": np.asarray(pmap(evaluate, axis_name="batch")(model, inputs)),
        "train": np.asarray(pmap(train, axis_name="batch")(model, inputs, rng)),
    }


class _Field(Protocol):
    metadata: Mapping[str, object]


def _flatten(tree: object, prefix: str) -> dict[str, np.ndarray]:
    """Return every leaf of a pytree of dicts and struct dataclasses, by ``/``-joined path."""
    if isinstance(tree, dict):
        items = cast(dict[str, object], tree)
        out: dict[str, np.ndarray] = {}
        for key in sorted(items):
            out |= _flatten(items[key], f"{prefix}{key}/")
        return out
    fields = cast(object, getattr(tree, "__dataclass_fields__", None))
    if fields is not None:
        out = {}
        for key, spec in cast(dict[str, _Field], fields).items():
            # A struct field marked ``pytree_node=False`` (a module, say) holds no array.
            if spec.metadata.get("pytree_node", True):
                out |= _flatten(_member(tree, key), f"{prefix}{key}/")
        return out
    return {prefix.removesuffix("/"): np.array(tree)}


# The pins: ``make_csv_dataset`` without its shuffle, ``Dataset.shuffle`` the identity,
# and their vocabulary's ``set`` in insertion order.
def _pin_pipeline(
    clone: Path,
) -> Callable[..., tuple[_Dataset, _Dataset, _Dataset, _Encoder]]:
    """Install the data pins for the process; return their ``get_datasets``."""
    sys.path.insert(0, str(clone))
    tf = importlib.import_module("tensorflow")
    readers = _member(tf, "data", "experimental")
    make_csv = cast(Callable[..., object], _member(readers, "make_csv_dataset"))

    def unshuffled_csv(*args: object, **kwargs: object) -> object:
        kwargs["shuffle"] = False
        return make_csv(*args, **kwargs)

    _swap(readers, "make_csv_dataset", unshuffled_csv)
    _swap(_member(tf, "data", "Dataset"), "shuffle", _identity_shuffle)
    module = importlib.import_module("lra_benchmarks.listops.input_pipeline")
    _swap(module, "set", InsertionOrderedSet)
    return cast(
        Callable[..., tuple[_Dataset, _Dataset, _Dataset, _Encoder]],
        _member(module, "get_datasets"),
    )


def _member(owner: object, *path: str) -> object:
    """Return ``owner.<path[0]>.<path[1]>...``: an attribute of their untyped stack."""
    for name in path:
        owner = cast(object, getattr(owner, name))
    return owner


# A module reading a builtin (their ``set``) holds no attribute of that name.
def _swap(owner: object, name: str, value: object) -> object:
    """Set ``owner.<name>`` to ``value``; return what it held, ``None`` if absent."""
    held = cast(object, getattr(owner, name, None))
    setattr(owner, name, value)
    return held


class _Target:
    """Stands in for their optimizer, whose ``target`` the scoring ignores."""

    target: None = None
    """Their ``optimizer.target``, which the stand-in ``p_eval_step`` never reads."""


def _nested_function(
    path: Path,
    outer: str,
    inner: str,
    namespace: dict[str, object],
) -> Callable[..., object]:
    """Compile function ``inner``, defined inside ``outer`` in ``path``, into ``namespace``."""
    tree = ast.parse(path.read_text())
    (definition,) = [
        node
        for top in tree.body
        if isinstance(top, ast.FunctionDef) and top.name == outer
        for node in top.body
        if isinstance(node, ast.FunctionDef) and node.name == inner
    ]
    module = ast.Module(body=[definition], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102 -- Runs their own function, from the pinned clone.
    return cast(Callable[..., object], namespace[inner])


# Frames inside it are passed outward, as are those before reaching it: this runner's
# own, and any wrapper installed around them.
def _call_site(skip: str) -> str:
    """``file:line`` of the frame that called into the ``skip`` package."""
    entered = False  # pragma: no mutate[truthiness] -- Only its truth is read.
    # Not ``walk_stack(None)``: on 3.12, the export's floor, it starts frames up.
    for frame, line in traceback.walk_stack(inspect.currentframe()):
        path = Path(frame.f_code.co_filename)
        if skip in path.parts:
            entered = True
        elif entered:
            return f"{path.parent.name}/{path.name}:{line}"
    raise ValueError(f"No frame is in {skip!r}.")


if __name__ == "__main__":
    dump(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
