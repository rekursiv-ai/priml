"""Run google-deepmind/clrs's own code and save what the CLRS parity proofs compare.

The reference is https://github.com/google-deepmind/clrs at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0). This module runs
under the reference's own interpreter, an isolated environment beside the
clone with the clone on ``PYTHONPATH``; ``clrs_parity.py`` starts it and
compares what it saves. It imports NumPy and, through ``importlib``, their
packages, never ``loop``. The parity script imports :class:`PinnedRandomState`
from here to run our side under the same pins; no priml library module and no
golden imports this file.

``data`` runs their ``examples/run.py`` ``main`` unmodified, with their
``BaselineModel`` replaced by a recorder and ``clrs.evaluate`` by one that
records the outputs it is given: every batch their loop draws -- the model's
dummy validation batch, each training batch, each validation and test batch
-- is saved in the order drawn. ``pinned`` swaps NumPy's ``RandomState`` for
:class:`PinnedRandomState` first.

Run-hook (``clrs_parity.py`` runs it)::

    <venv>/bin/python -P clrs_reference.py data <production|pinned> <algorithm> <out> <dataset_path>
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Final, Protocol, cast

import importlib
import json
import os
import runpy
import sys
import traceback

import numpy as np


_THIS: Final[Path] = Path(__file__).resolve()

TRAIN_STEPS: Final = 5
"""Training steps their loop takes in the data proof: one batch per training length."""

EVAL_EVERY: Final = 2
"""Their ``eval_every`` in the data proof, so validation runs at steps 0, 2, and 4."""

MODEL_BATCH_SIZE: Final = 4
"""Training batch of the model proof: the authors' width and depth, a small batch."""


class PinnedRandomState:
    """``numpy.random.RandomState``'s draws the samplers make, from one fixed sequence.

    Element ``k`` drawn from a state seeded ``seed`` is
    ``u = frac((k + seed % 9973 + 1) * 0.618...)``, a Weyl sequence; each method
    maps ``u`` as below and returns NumPy's dtypes and shapes. A method not
    defined here does not exist, so an unpinned draw raises. Each call is
    counted at its call site.
    """

    sites: Counter[str] = Counter()  # noqa: RUF012 -- One tally for every instance, read after a run.
    """Calls per ``method file:line``, every instance together."""

    def __init__(self, seed: int | np.integer | None = None) -> None:
        self.offset = 0 if seed is None else int(seed) % 9973

    def uniform(
        self,
        low: float = 0.0,
        high: float = 1.0,
        size: int | tuple[int, ...] | None = None,
    ) -> np.ndarray | float:
        """Return ``low + (high - low) * u``, float64."""
        u = self._draw("uniform", size)
        values = low + (high - low) * u
        return float(values[()]) if size is None else values

    def randint(
        self,
        low: int,
        high: int | None = None,
        size: int | tuple[int, ...] | None = None,
    ) -> np.ndarray | int:
        """Return ``low + floor(u * (high - low))``, int64.

        Args:
          low: The least value; with no ``high``, one past the greatest, from 0.
          high: One past the greatest value.
          size: The shape; ``None`` returns one ``int``.

        Returns:
          values: The draws.

        """
        if high is None:
            low, high = 0, low
        values = low + np.floor(self._draw("randint", size) * (high - low)).astype(
            np.int64,
        )
        return int(values[()]) if size is None else values

    def binomial(
        self,
        n: int,
        p: float,
        size: int | tuple[int, ...] | None = None,
    ) -> np.ndarray | int:
        """Return one trial: ``u < p``, int64.

        Args:
          n: Trials; only 1 is pinned.
          p: The success probability.
          size: The shape; ``None`` returns one ``int``.

        Returns:
          values: The draws.

        Raises:
          ValueError: ``n`` is not 1, which no sampler draws.

        """
        if n != 1:
            raise ValueError(f"Only one-trial binomials are pinned, not {n}.")
        values = (self._draw("binomial", size) < p).astype(np.int64)
        return int(values[()]) if size is None else values

    def permutation(self, x: int) -> np.ndarray:
        """Return the order of ``x`` draws: ``argsort(u)``, int64."""
        return np.argsort(self._draw("permutation", x), kind="stable").astype(np.int64)

    def choice(
        self,
        a: int | np.integer | Sequence[float],
        size: int | tuple[int, ...] | None = None,
        replace: bool = True,
    ) -> np.ndarray | float | int:
        """Return ``a[floor(u * len(a))]``; an int ``a`` is ``arange(a)``.

        Args:
          a: The pool, or its size.
          size: The shape; ``None`` returns one element.
          replace: Only ``True`` is pinned.

        Returns:
          values: The draws.

        Raises:
          ValueError: ``replace`` is false, which no sampler draws.

        """
        if not replace:
            raise ValueError(
                "Only choices with replacement are pinned.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
            )
        pool = np.arange(a) if isinstance(a, (int, np.integer)) else np.asarray(a)
        index = np.floor(self._draw("choice", size) * len(pool)).astype(np.int64)
        values = pool[index]
        return values[()].item() if size is None else values

    def _draw(self, method: str, size: int | tuple[int, ...] | None) -> np.ndarray:
        shape = () if size is None else (size if isinstance(size, tuple) else (size,))
        count = int(np.prod(shape))
        k = np.arange(count, dtype=np.float64) + self.offset + 1
        self.offset += count
        frame = traceback.extract_stack(limit=3)[0]
        PinnedRandomState.sites[
            f"{method} {Path(frame.filename).name}:{frame.lineno}"
        ] += 1
        return np.mod(k * 0.6180339887498949, 1.0).reshape(shape)


class _DataPoint(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def location(self) -> str: ...
    @property
    def type_(self) -> str: ...
    @property
    def data(self) -> object: ...


class _Features(Protocol):
    @property
    def inputs(self) -> Sequence[_DataPoint]: ...
    @property
    def hints(self) -> Sequence[_DataPoint]: ...
    @property
    def lengths(self) -> object: ...


class _Feedback(Protocol):
    @property
    def features(self) -> _Features: ...
    @property
    def outputs(self) -> Sequence[_DataPoint]: ...


def record_evaluate(
    outputs: Sequence[_DataPoint],
    predictions: object,
) -> dict[str, float]:
    """Their ``clrs.evaluate``'s place: record the outputs it scores."""
    del predictions
    _Recorder.events.append(("evaluate", point_record("outputs", outputs)))
    return {"score": 0.0}


def data(
    mode: str,
    algorithm: str,
    out: Path,
    dataset_path: Path,
    validation: str,
) -> None:
    """Run their ``run.py`` ``main`` with the recorder; save every batch it drew.

    Args:
      mode: ``production`` (NumPy's generator) or ``pinned``.
      algorithm: The algorithm trained.
      out: Directory receiving ``<algorithm>.npz`` and ``<algorithm>.sites.json``.
      dataset_path: Their ``dataset_path``, holding ``CLRS30_v1.0.0``.
      validation: ``main`` validates at the length ``main`` passes (the
        longest training length); ``create_samplers`` drops that argument so
        ``create_samplers`` picks its own (5/4 of it for string matchers).

    """
    clrs = cast(_Clrs, importlib.import_module("clrs"))
    run = cast(_Run, importlib.import_module("clrs.examples.run"))
    if mode == "pinned":
        random = cast(_RandomModule, importlib.import_module("numpy.random"))
        random.RandomState = PinnedRandomState
    models = cast(_Models, importlib.import_module("clrs.models"))
    models.BaselineModel = _Recorder
    clrs.evaluate = record_evaluate
    if validation == "create_samplers":
        run.create_samplers = partial(_default_validation, run.create_samplers)
    flags = cast(Callable[[list[str]], list[str]], run.FLAGS)
    flags(
        [
            "run",
            f"--algorithms={algorithm}",
            f"--train_steps={TRAIN_STEPS}",
            f"--eval_every={EVAL_EVERY}",
            f"--dataset_path={dataset_path}",
            f"--checkpoint_path={out}",
        ],
    )
    try:
        run.main([])
    finally:
        (out / f"{algorithm}.sites.json").write_text(
            json.dumps(dict(sorted(PinnedRandomState.sites.items()))),
        )
    record: dict[str, np.ndarray] = {}
    for index, (kind, arrays) in enumerate(_Recorder.events):
        for key, value in arrays.items():
            record[f"{index:03d}|{kind}|{key}"] = value
    np.savez(out / f"{algorithm}.npz", allow_pickle=False, **record)


def ties(out: Path, seeds: int, names: Sequence[str]) -> None:
    """Run each of their algorithms on our tie-laden inputs; save every probe.

    The inputs come from ``algorithms/tie_inputs.py``, which imports only
    NumPy and is run from its file here. Each call's probes are saved by
    stage, and each argument after the call (their sorts work in place), to
    ``ties.npz`` keyed ``<name>|<seed>|...``.

    Args:
      out: Directory receiving ``ties.npz``.
      seeds: Inputs per algorithm, seeds ``0 .. seeds - 1``.
      names: The algorithms.

    """
    namespace = runpy.run_path(str(_THIS.parents[1] / "algorithms" / "tie_inputs.py"))
    draw = cast(Callable[[str, int], tuple[object, ...]], namespace["tie_inputs"])
    algorithms = vars(importlib.import_module("clrs._src.algorithms"))
    probing = vars(importlib.import_module("clrs._src.probing"))
    split = cast(
        Callable[[object, object], tuple[list[_DataPoint], ...]],
        probing["split_stages"],
    )
    spec = cast(
        dict[str, object],
        vars(importlib.import_module("clrs._src.specs"))["SPECS"],
    )
    record: dict[str, np.ndarray] = {}
    for name in names:
        algorithm = cast(Callable[..., tuple[object, object]], algorithms[name])
        for seed in range(seeds):
            args = draw(name, seed)
            _, probes = algorithm(*args)
            for stage, points in zip(
                ("inputs", "outputs", "hints"),
                split(probes, spec[name]),
                strict=True,
            ):
                record |= prefixed(f"{name}|{seed}", point_record(stage, points))
            for index, arg in enumerate(args):
                record[f"{name}|{seed}/args|{index}"] = np.asarray(arg)
    np.savez(out / "ties.npz", allow_pickle=False, **record)


def feedback_record(feedback: _Feedback) -> dict[str, np.ndarray]:
    """Return a batch's features and outputs, keyed as both sides' records are."""
    return features_record(feedback.features) | point_record(
        "outputs",
        feedback.outputs,
    )


def features_record(features: _Features) -> dict[str, np.ndarray]:
    """Return a batch's inputs, hints, and ``lengths``.

    Args:
      features: A batch's model inputs.

    Returns:
      record: Each probe keyed by :func:`point_record`, and ``lengths``.

    """
    record = point_record("inputs", features.inputs) | point_record(
        "hints",
        features.hints,
    )
    record["lengths"] = np.asarray(features.lengths)
    return record


def point_record(group: str, points: Sequence[_DataPoint]) -> dict[str, np.ndarray]:
    """Key each point ``<group>|<index>|<name>|<location>|<type>``."""
    return {
        f"{group}|{i:02d}|{dp.name}|{dp.location}|{dp.type_}": np.asarray(dp.data)
        for i, dp in enumerate(points)
    }


def prefixed(prefix: str, record: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return ``record`` with every key under ``prefix/``."""
    return {f"{prefix}/{key}": value for key, value in record.items()}


# What the runner reaches on their objects, declared as attributes: their
# callables are module functions and bound methods alike.
class _Jax(Protocol):
    random: _JaxRandom


class _JaxRandom(Protocol):
    uniform: Callable[..., object]
    bernoulli: Callable[..., object]
    PRNGKey: Callable[[int], object]
    split: Callable[[object], tuple[object, object]]


class _Model(Protocol):
    params: dict[str, dict[str, object]]
    opt_state: object
    net_fn: _Transformed
    init: Callable[[list[_Features], int], None]
    feedback: Callable[[object, _Feedback, int], object]
    compute_grad: Callable[[object, _Feedback], tuple[object, object]]
    predict: Callable[[object, _Features, int], tuple[dict[str, _DataPoint], object]]


class _Transformed(Protocol):
    init: Callable[..., dict[str, dict[str, object]]]
    apply: Callable[..., tuple[dict[str, object], list[dict[str, object]]]]


def model(algorithm: str, out: Path, dataset_path: Path) -> None:
    """Build, run, train, and score their model as ``run.py`` ``main`` builds it.

    Their samplers make the batches, exactly as ``main`` makes them; their
    ``BaselineModel`` is built with ``main``'s arguments from the flag
    defaults, except a training batch of :data:`MODEL_BATCH_SIZE`; its width
    (128) and its one message-passing step are the authors'. Saved to
    ``model_<algorithm>.npz``: the batches used; the
    parameters initialized from ``seed + 1``; the forward on the first
    training batch; its loss and gradients; the loss, parameters, and Adam
    state after each of five ``feedback`` updates on ``main``'s first five
    batches; and the hard predictions and ``evaluate`` scores on two
    validation batches. Every ``jax.random`` uniform and bernoulli draw (the
    teacher-forcing coins, dropout, and Gumbel noise) is pinned
    (:class:`_Pins`). ``clrs_parity.py`` runs it with ``JAX_DISABLE_JIT=1``.

    Args:
      algorithm: The task.
      out: Directory receiving the record.
      dataset_path: Their ``dataset_path``.

    """
    # Typed by what this runner calls on their JAX, not the monorepo's partial stubs.
    jax = cast(_Jax, cast(object, importlib.import_module("jax")))
    jnp = importlib.import_module("jax.numpy")
    clrs = importlib.import_module("clrs")
    run = importlib.import_module("clrs.examples.run")
    pins = _Pins(jnp)
    jax.random.uniform = pins.uniform
    jax.random.bernoulli = pins.bernoulli
    flags = cast(Callable[[list[str]], list[str]], run.FLAGS)
    flags(
        [
            "run",
            f"--algorithms={algorithm}",
            f"--dataset_path={dataset_path}",
            f"--checkpoint_path={out}",
            f"--batch_size={MODEL_BATCH_SIZE}",
        ],
    )
    f = cast(_RunFlags, run.FLAGS)
    rng = np.random.RandomState(f.seed)
    rng_key = jax.random.PRNGKey(rng.randint(2**32))
    train_lengths = [int(x) for x in f.train_lengths]
    create = cast(
        Callable[
            ...,
            tuple[
                list[Iterator[_Feedback]],
                list[Iterator[_Feedback]],
                list[int],
                object,
                object,
                list[object],
            ],
        ],
        run.create_samplers,
    )
    train, val, _, _, _, spec_list = create(
        rng=rng,
        train_lengths=train_lengths,
        algorithms=f.algorithms,
        val_lengths=[max(train_lengths)],
        test_lengths=[-1],
        train_batch_size=f.batch_size,
        val_batch_size=MODEL_BATCH_SIZE,
    )
    factory = cast(Callable[..., object], clrs.get_processor_factory)(
        f.processor_type,
        use_ln=f.use_ln,
        nb_triplet_fts=f.nb_triplet_fts,
        nb_heads=f.nb_heads,
    )
    build = cast(
        Callable[..., _Model],
        importlib.import_module("clrs.models").BaselineModel,
    )
    dummy = [next(t) for t in val]
    their = build(
        spec=spec_list,
        dummy_trajectory=dummy,
        processor_factory=factory,
        hidden_dim=f.hidden_size,
        encode_hints=True,
        decode_hints=True,
        encoder_init=f.encoder_init,
        use_lstm=f.use_lstm,
        learning_rate=f.learning_rate,
        grad_clip_max_norm=f.grad_clip_max_norm,
        checkpoint_path=str(out),
        freeze_processor=f.freeze_processor,
        dropout_prob=f.dropout_prob,
        hint_teacher_forcing=f.hint_teacher_forcing,
        hint_repred_mode=f.hint_repred_mode,
        nb_msg_passing_steps=f.nb_msg_passing_steps,
    )
    (stream,) = train
    batches = [next(stream) for _ in range(5)]
    record: dict[str, np.ndarray] = {}
    for index, batch in enumerate(batches):
        record |= prefixed(f"batch/{index}", feedback_record(batch))
    their.init([batches[0].features], f.seed + 1)
    record |= prefixed("init", _params(their.params))
    record |= _forward(their, batches[0], rng_key)
    loss, grads = their.compute_grad(rng_key, batches[0])
    record["grad/loss"] = np.asarray(loss)
    record |= prefixed("grad", _params(cast(dict[str, dict[str, object]], grads)))
    for step, batch in enumerate(batches):
        rng_key, new_key = jax.random.split(rng_key)
        record[f"step/{step}/loss"] = np.asarray(their.feedback(rng_key, batch, 0))
        rng_key = new_key
        record |= prefixed(f"step/{step}", _params(their.params))
    record |= prefixed("adam", _leaves(their.opt_state))
    record |= _scores(jax, their, val[0], rng_key)
    record["pins/uniform"] = np.asarray(pins.uniform_calls)
    record["pins/bernoulli"] = np.asarray(pins.bernoulli_calls)
    record["jit"] = np.asarray(os.environ.get("JAX_DISABLE_JIT") != "1")
    np.savez(
        out / f"model_{algorithm}.npz",
        allow_pickle=False,  # pragma: no mutate[truthiness] -- savez reads only its truth value.
        **record,
    )


class _RunFlags(Protocol):
    seed: int
    train_lengths: list[str]
    algorithms: list[str]
    batch_size: int
    processor_type: str
    use_ln: bool
    nb_triplet_fts: int
    nb_heads: int
    hidden_size: int
    encoder_init: str
    use_lstm: bool
    learning_rate: float
    grad_clip_max_norm: float
    freeze_processor: bool
    dropout_prob: float
    hint_teacher_forcing: float
    hint_repred_mode: str
    nb_msg_passing_steps: int


def _forward(their: _Model, batch: _Feedback, rng_key: object) -> dict[str, np.ndarray]:
    """Their training-mode forward on ``batch``, eager: each output and each hint step."""
    outputs, hints = their.net_fn.apply(
        their.params,
        rng_key,
        [batch.features],
        repred=False,
        algorithm_index=0,
        return_hints=True,
        return_all_outputs=False,
    )
    record = {f"forward/output/{name}": np.asarray(v) for name, v in outputs.items()}
    for step, preds in enumerate(hints):
        for name, value in preds.items():
            record[f"forward/hint/{step}/{name}"] = np.asarray(value)
    return record


def _scores(
    jax: _Jax,
    their: _Model,
    stream: Iterator[_Feedback],
    rng_key: object,
) -> dict[str, np.ndarray]:
    """Return their hard predictions and ``evaluate`` scores on two validation batches, joined."""
    feedbacks = [next(stream), next(stream)]
    outputs: list[Sequence[_DataPoint]] = []
    preds: list[dict[str, _DataPoint]] = []
    for feedback in feedbacks:
        new_key, rng_key = jax.random.split(rng_key)
        cur_preds, _ = their.predict(new_key, feedback.features, 0)
        outputs.append(feedback.outputs)
        preds.append(cur_preds)
    record: dict[str, np.ndarray] = {}
    for index, feedback in enumerate(feedbacks):
        record |= prefixed(f"eval/batch/{index}", feedback_record(feedback))
    point = cast(
        Callable[[str, str, str, np.ndarray], _DataPoint],
        importlib.import_module("clrs._src.probing").DataPoint,
    )
    joined_outputs = [
        point(
            first.name,
            first.location,
            first.type_,
            np.concatenate([np.asarray(batch[k].data) for batch in outputs]),
        )
        for k, first in enumerate(outputs[0])
    ]
    joined_preds = {
        name: point(
            name,
            preds[0][name].location,
            preds[0][name].type_,
            np.concatenate([np.asarray(p[name].data) for p in preds]),
        )
        for name in preds[0]
    }
    evaluate = cast(
        Callable[..., dict[str, object]],
        importlib.import_module("clrs._src.evaluation").evaluate,
    )
    for name, value in evaluate(joined_outputs, joined_preds).items():
        record[f"eval/score/{name}"] = np.asarray(value, dtype=np.float64)
    for name, joined in joined_preds.items():
        record[f"eval/pred/{name}|{joined.location}|{joined.type_}"] = np.asarray(
            joined.data,
        )
    return record


def _params(params: dict[str, dict[str, object]]) -> dict[str, np.ndarray]:
    return {
        f"{module}/{name}": np.asarray(value)
        for module, values in params.items()
        for name, value in values.items()
    }


def _leaves(state: object) -> dict[str, np.ndarray]:
    flatten = cast(
        Callable[[object], tuple[list[tuple[object, object]], object]],
        importlib.import_module("jax.tree_util").tree_flatten_with_path,
    )
    leaves, _ = flatten(state)
    return {
        "".join(str(part) for part in cast(tuple[object, ...], path)): np.asarray(leaf)
        for path, leaf in leaves
    }


def _default_validation(
    create_samplers: Callable[..., object],
    *args: object,
    **kwargs: object,
) -> object:
    """Call their ``create_samplers`` without ``val_lengths``."""
    return create_samplers(*args, **(kwargs | {"val_lengths": None}))


class _Pins:
    """Pinned masks for their network's training draws.

    ``uniform`` returns 0.5 everywhere and ``bernoulli(p)`` returns
    ``0.5 < p``, whatever the key; the parity script pins torch's ``rand``
    to 0.5 the same way.
    """

    def __init__(self, jnp: object) -> None:
        self.jnp = cast(_Jnp, jnp)
        self.uniform_calls = 0
        self.bernoulli_calls = 0

    def uniform(
        self,
        key: object,
        shape: Sequence[int] = (),
        *args: object,
        **kwargs: object,
    ) -> object:
        """Return 0.5 of ``shape``."""
        del key, args, kwargs
        self.uniform_calls += 1
        return self.jnp.full(tuple(shape), 0.5, dtype="float32")

    def bernoulli(
        self,
        key: object,
        p: float = 0.5,
        shape: Sequence[int] = (),
    ) -> object:
        """Return ``0.5 < p`` of ``shape``."""
        del key
        self.bernoulli_calls += 1
        return self.jnp.full(tuple(shape), p > 0.5)


class _Jnp(Protocol):
    asarray: Callable[[object], object]
    full: Callable[..., object]


class _RandomModule(Protocol):
    RandomState: type[object]


class _Clrs(Protocol):
    evaluate: Callable[..., object]


class _Models(Protocol):
    BaselineModel: type[object]


class _Run(Protocol):
    FLAGS: object
    main: Callable[[list[str]], None]
    create_samplers: Callable[..., object]


class _Recorder:
    """Their ``BaselineModel``'s interface: records each batch, trains nothing."""

    events: list[tuple[str, dict[str, np.ndarray]]] = []  # noqa: RUF012 -- One log for the run, read after it.
    """Each batch drawn, labelled ``dummy``, ``train``, ``predict``, or ``evaluate``."""

    def __init__(self, *, dummy_trajectory: list[_Feedback], **kwargs: object) -> None:
        del kwargs
        for feedback in dummy_trajectory:
            _Recorder.events.append(("dummy", feedback_record(feedback)))
        self.params: object = None

    def init(self, features: object, seed: int) -> None:
        """Build nothing."""
        del features, seed

    def feedback(
        self,
        rng_key: object,
        feedback: _Feedback,
        algorithm_index: int,
    ) -> float:
        """Record a training batch; return a zero loss."""
        del rng_key, algorithm_index
        _Recorder.events.append(("train", feedback_record(feedback)))
        return 0.0

    def predict(
        self,
        rng_key: object,
        features: _Features,
        algorithm_index: int,
    ) -> tuple[dict[str, object], None]:
        """Record an evaluation batch's features; predict nothing."""
        del rng_key, algorithm_index
        _Recorder.events.append(("predict", features_record(features)))
        return {}, None

    def save_model(self, file_name: str) -> None:
        """Save nothing."""
        del file_name

    def restore_model(self, file_name: str, *, only_load_processor: bool) -> None:
        """Restore nothing."""
        del file_name, only_load_processor


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    if command == "data":
        mode, algorithm, out, dataset_path, validation = arguments
        data(mode, algorithm, Path(out), Path(dataset_path), validation)
    elif command == "model":
        algorithm, out, dataset_path = arguments
        model(algorithm, Path(out), Path(dataset_path))
    elif command == "ties":
        out, seeds, *names = arguments
        ties(Path(out), int(seeds), names)
