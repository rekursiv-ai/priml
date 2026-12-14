"""Unit tests of the reference RUNNER, not of Long Range Arena.

The runner executes the real clone under JAX, Flax and TensorFlow, which the
monorepo does not have. Here fake packages, written to ``tmp_path`` with the
module and attribute names the runner reaches (``jax._src.random``,
``flax.deprecated.nn``, ``tensorflow.data``, ``absl.flags``,
``lra_benchmarks``), stand in for them, so these tests show only that the
runner pins what it says, drives their functions, and saves what the parity
script reads.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from importlib import util
from types import FrameType, FunctionType
from typing import TYPE_CHECKING, Final, Protocol, cast

import sys
import traceback

from treekle import json_loads

import numpy as np
import pytest

from priml.baselines.long_range_arena.generator import seeded
from priml.baselines.long_range_arena.scripts import lra_reference


if TYPE_CHECKING:
    from collections.abc import Generator, Iterator
    from pathlib import Path


_FAKE: Final = {
    "absl/__init__.py": "",
    "absl/flags.py": """
class _Flags:
    def __init__(self):
        self.argv = []

    def __call__(self, argv):
        self.argv = list(argv)
        return argv

    def value(self, name):
        prefix = f"--{name}="
        return next(a[len(prefix):] for a in self.argv if a.startswith(prefix))


FLAGS = _Flags()
""",
    "jax/__init__.py": """
from jax import numpy, random


class _Config:
    def __init__(self):
        self.values = {}

    def update(self, name, value):
        self.values[name] = value


config = _Config()
JITS = []
PMAPS = []
VMAPS = []
DISABLED = []


class _DisableJit:
    def __enter__(self):
        DISABLED.append(True)

    def __exit__(self, *exc):
        DISABLED.append(False)


def disable_jit():
    return _DisableJit()


def jit(fun, static_argnums=None, **kwargs):
    JITS.append((static_argnums, kwargs))
    return fun


def pmap(fun, axis_name=None):
    PMAPS.append(axis_name)
    return fun


def vmap(fun, axis_name=None):
    VMAPS.append(axis_name)
    return fun
""",
    "jax/numpy.py": """
import numpy as np

asarray = np.asarray
float32 = np.float32
float64 = np.float64
""",
    "jax/_src/__init__.py": "",
    "jax/_src/random.py": """
import functools

import numpy as np


class NamedShape:
    def __init__(self, shape):
        self.positional = tuple(shape)


def _random_bits(key, bit_width, shape):
    raise AssertionError("unpinned")


def _jitted(fun):
    @functools.wraps(fun)
    def jitted(*args, **kwargs):
        raise AssertionError("still wrapped")

    return jitted


@_jitted
def _uniform(key, shape, dtype, minval, maxval):
    return np.asarray(_random_bits(key, 32, tuple(shape))) / 2.0**32


@_jitted
def _bernoulli(key, p, shape):
    return _uniform(key, shape, None, 0.0, 1.0) < p


@_jitted
def _normal_real(key, shape, dtype):
    return np.asarray(_random_bits(key, 32, NamedShape(shape))) / 2.0**31 - 1


@_jitted
def _normal(key, shape, dtype):
    return _normal_real(key, shape, dtype)


@_jitted
def _truncated_normal(key, lower, upper, shape, dtype):
    return _normal(key, shape, dtype)
""",
    "jax/random.py": """
from jax._src import random as _random

KEYS = []


def PRNGKey(seed):
    KEYS.append(seed)
    return seed


def split(key):
    return key, key + 1


def bernoulli(key, p, shape):
    assert key == 0 and p == 0.9
    return _random._bernoulli(key, p, tuple(shape))


def normal(key, shape):
    return _random._normal(key, tuple(shape), None)
""",
    "flax/__init__.py": "",
    "flax/metrics/__init__.py": "",
    "flax/metrics/tensorboard.py": """
class SummaryWriter:
    def __init__(self, directory):
        raise AssertionError("their writer is replaced")
""",
    "flax/deprecated/__init__.py": "",
    "flax/deprecated/nn/__init__.py": """
from .stochastic import dropout, stochastic
""",
    "flax/deprecated/nn/stochastic.py": """
import contextlib

import numpy as np
from jax import random

RNGS = []


@contextlib.contextmanager
def stochastic(rng):
    RNGS.append(rng)
    yield


def dropout(x, rate):
    keep = random.bernoulli(0, 1.0 - rate, np.shape(x))
    return np.where(keep, x / (1.0 - rate), 0.0)
""",
    "flax/deprecated/nn/base.py": """
from jax import random


def param(shape):
    return random.normal(0, shape)
""",
    "tensorflow/__init__.py": """
from tensorflow import data
""",
    "tensorflow/data.py": """
class Dataset:
    def shuffle(self, buffer_size):
        raise AssertionError("their shuffle is pinned")


CALLS = []


class experimental:
    @staticmethod
    def make_csv_dataset(path, batch_size, shuffle=True):
        CALLS.append((path, shuffle))
        return path
""",
    "lra_benchmarks/__init__.py": "",
    "lra_benchmarks/data/__init__.py": "",
    "lra_benchmarks/data/listops.py": """
import random

from absl import flags

FLAGS = flags.FLAGS


def main(argv):
    assert argv == ["listops"]
    data = set()
    while len(data) < 4:
        data.add(random.randint(0, 9))
    rows = [str(v) for v in data]
    if random.random() < 2.0:
        rows.append(str(random.choice([7, 8])))
    out = FLAGS.value("output_dir")
    for split in ("train", "val", "test"):
        with open(f"{out}/basic_{split}.tsv", "w") as f:
            f.write("Source\\tTarget\\n" + "\\n".join(f"{r}\\t1" for r in rows) + "\\n")
""",
    "lra_benchmarks/listops/__init__.py": "",
    "lra_benchmarks/listops/input_pipeline.py": """
import numpy as np
import tensorflow as tf

GETS = []


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def numpy(self):
        return self.value


class Batches:
    def __init__(self, batches, *, repeated=False):
        self.batches, self.repeated = batches, repeated

    def repeat(self):
        return Batches(self.batches, repeated=True)

    def __iter__(self):
        while True:
            for inputs, targets in self.batches:
                yield {"inputs": Tensor(inputs), "targets": Tensor(targets)}
            if not self.repeated:
                return


class Encoder:
    def __init__(self, tokens):
        self.tokens, self.vocab_size = tokens, len(tokens) + 2


def get_datasets(n_devices, task_name, data_dir, batch_size, max_length):
    GETS.append(
        {
            "n_devices": n_devices,
            "task_name": task_name,
            "data_dir": data_dir,
            "batch_size": batch_size,
            "max_length": max_length,
        }
    )
    tf.data.experimental.make_csv_dataset(f"{data_dir}{task_name}_train.tsv", batch_size)
    assert tf.data.Dataset().shuffle(9) is not None
    vocab = set()
    vocab.update([5, 3, 5, 9, 1])
    tokens = list(set(vocab))
    full = (
        np.arange(batch_size * max_length).reshape(batch_size, max_length) % 5,
        np.arange(batch_size),
    )
    short = (np.ones((1, max_length), dtype=np.int32), np.zeros(1, dtype=np.int32))
    train = Batches([full, short])
    return train, Batches([full, full]), Batches([short]), Encoder(tokens)
""",
    "lra_benchmarks/utils/__init__.py": "",
    "lra_benchmarks/utils/train_utils.py": """
import numpy as np

BASES = []


def create_learning_rate_scheduler(base_learning_rate):
    BASES.append(base_learning_rate)

    def rate(step):
        assert np.asarray(step).dtype == np.int32
        return np.asarray(step, dtype=np.float32) * np.float32(base_learning_rate)

    return rate
""",
    "lra_benchmarks/listops/train.py": """
import dataclasses
import functools
import itertools

import jax
import numpy as np
from flax.deprecated import nn
from flax.deprecated.nn import base
from flax.metrics import tensorboard


class Model(dict):
    def __call__(self, inputs, train):
        assert train is True or train is False
        x = np.asarray(inputs, dtype=np.float32) * self["w"]
        assert x.ndim == 2
        # Three times, as their blocks draw several masks of one shape per update.
        return nn.dropout(nn.dropout(nn.dropout(x, 0.1), 0.1), 0.1) if train else x


@dataclasses.dataclass
class ParamState:
    grad_ema: object
    grad_sq_ema: object
    note: str = dataclasses.field(default="", metadata={"pytree_node": False})


@dataclasses.dataclass
class State:
    step: int
    param_states: dict


@dataclasses.dataclass
class Optimizer:
    target: Model
    state: State


def compute_metrics(logits, labels, weights):
    assert weights is None
    return {"loss": np.float32(np.sum(logits)), "denominator": np.float32(len(labels))}


def train_step(optimizer, batch, learning_rate_fn, *, dropout_rng):
    assert dropout_rng == 0
    logits = optimizer.target(batch["inputs"], train=True)
    w = optimizer.target["w"] + 1
    state = State(optimizer.state.step + 1, {"w": ParamState(w, w * w)})
    metrics = {"loss": np.float32(np.sum(logits)), "learning_rate": learning_rate_fn(1)}
    return Optimizer(Model(w=w), state), metrics, dropout_rng


def eval_step(model, batch):
    return compute_metrics(model(batch["inputs"], train=False), batch["targets"], None)


def main(argv):
    assert argv == ["train"]
    writer = tensorboard.SummaryWriter("summary")
    init = jax.jit(lambda: Model(w=np.float32(2.0), b=base.param((2,))), (), backend="cpu")()
    optimizer = Optimizer(init, State(0, {"w": ParamState(np.float32(0.0), np.float32(0.0))}))
    rate = lambda step: np.float32(step)
    jax.pmap(lambda x: x, "batch")(np.float32(0.0))
    p_train_step = jax.pmap(functools.partial(train_step, learning_rate_fn=rate), axis_name="batch")
    p_eval_step = jax.pmap(eval_step, axis_name="batch")
    for width in (3, 4, 5):
        batch = {"inputs": np.ones((2, width), dtype=np.int32), "targets": np.zeros(2, dtype=np.int32)}
        optimizer, metrics, _ = p_train_step(optimizer, batch, dropout_rng=0)

    def run_eval(eval_ds, num_eval_steps=-1):
        total = np.float32(0.0)
        for _, eval_batch in zip(itertools.count(), eval_ds):
            batch = {"targets": eval_batch["targets"].numpy()[None]}
            total += p_eval_step(optimizer.target, batch)["loss"]
        return {"loss": total}

    p_eval_step(optimizer.target, batch)
    writer.scalar("eval_loss", np.float32(1.5), 1)
    writer.flush()
""",
}


@pytest.fixture
def clone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Path]:
    """Write the fake checkout and stack; drop every module they loaded afterwards."""
    root = tmp_path / "clone"
    for name, text in _FAKE.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    roots = ("absl", "jax", "flax", "tensorflow", "lra_benchmarks")
    for module in [m for m in sys.modules if m.split(".")[0] in roots]:
        monkeypatch.delitem(sys.modules, module)
    # A copy, not the clone: each stage must put its ``clone`` on the path itself.
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    yield root
    for module in [m for m in sys.modules if m.split(".")[0] in roots]:
        del sys.modules[module]


class _Argv(Protocol):
    argv: list[str]


@pytest.mark.parametrize("width", [32, 64])
def test_pinned_bits_follow_their_formula_modulo_the_width(width: int) -> None:
    bits = lra_reference.pinned_bits((4, 16), 5, width)
    assert bits.dtype == (np.uint32 if width == 32 else np.uint64)
    assert bits.shape == (4, 16)
    expected = [
        (
            (i + 1) * lra_reference.PIN_STEP
            + 5 * lra_reference.PIN_SALT
            + lra_reference.PIN_OFFSET
        )
        % (1 << width)
        for i in range(64)
    ]
    assert cast(list[int], bits.reshape(-1).tolist()) == expected


def test_the_set_keeps_insertion_order_and_dedupes() -> None:
    items = lra_reference.InsertionOrderedSet(["b", "a"])
    items.add("b")
    items.update(["c", "a"])
    assert list(items) == ["b", "a", "c"]
    assert len(items) == 3
    assert "c" in items
    assert "d" not in items


def test_draws_are_seeded_and_counted_by_line() -> None:
    shim = lra_reference.CountedRandom(5)
    draws = [shim.random(), shim.choice([1, 2, 3]), shim.randint(1, 4)]
    reference = seeded(5)
    assert draws == [
        reference.random(),
        reference.choice([1, 2, 3]),
        reference.randint(1, 4),
    ]
    assert sum(shim.sites.values()) == 3
    assert {s.split(":")[0] for s in shim.sites} == {"scripts/lra_reference_test.py"}


def test_a_draw_through_an_installed_wrapper_counts_at_its_caller(
    tmp_path: Path,
) -> None:
    """A wrapper living in site-packages (a profiler, a mutation tool) is skipped."""
    wrap = cast(
        Callable[[Callable[[], float]], float],
        _function(tmp_path / "site-packages" / "wrapper.py", "wrap"),
    )
    shim = lra_reference.CountedRandom(5)
    wrap(shim.random)
    assert [s.split(":")[0] for s in shim.sites] == ["scripts/lra_reference_test.py"]


def test_generation_runs_their_main_under_the_pins(clone: Path, tmp_path: Path) -> None:
    out = tmp_path / "runs" / "out"
    target = out / "generated_small"
    lra_reference.dump(clone, out, "generate_small")
    first = (target / "basic_train.tsv").read_text()
    # A second run writes into the directories the first made.
    lra_reference.dump(clone, out, "generate_small")
    text = (target / "basic_train.tsv").read_text()
    assert text == first
    assert sys.path[0] == str(clone)
    # Their draws, replayed: distinct digits in the order drawn, then one choice.
    replay = seeded(lra_reference.GENERATOR_SEED)
    digits: list[int] = []
    randints = 0
    while len(digits) < 4:
        randints += 1
        digit = replay.randint(0, 9)
        if digit not in digits:
            digits.append(digit)
    replay.random()
    rows = [*map(str, digits), str(replay.choice([7, 8]))]
    assert text == "Source\tTarget\n" + "".join(f"{r}\t1\n" for r in rows)
    sites = json_loads((target / "sites.json").read_text(), dict[str, dict[str, int]])[
        "sites"
    ]
    assert {s.split(":")[0] for s in sites} == {"data/listops.py"}
    assert sorted(sites.values()) == sorted([randints, 1, 1])
    flags = cast(_Argv, vars(sys.modules["absl.flags"])["FLAGS"])
    assert flags.argv == [
        "listops",
        f"--output_dir={target}",
        "--task=basic",
        *(f"--{k}={v}" for k, v in lra_reference.SMALL.items()),
    ]
    lra_reference.dump(clone, out, "generate_full")
    assert flags.argv[3:] == [f"--{k}={v}" for k, v in lra_reference.FULL.items()]


@pytest.mark.parametrize(
    ("rows", "sizes"),
    [(8, [4, 1, 4, 1]), (9, [4, 1, 4, 1, 4, 1])],
)
def test_the_pipeline_reads_every_split_unshuffled(
    clone: Path,
    tmp_path: Path,
    rows: int,
    sizes: list[int],
) -> None:
    """Two passes of the training split: ``ceil(rows / 4)`` batches each."""
    out = tmp_path / "out"
    data = out / "generated_small"
    data.mkdir(parents=True)
    (data / "basic_train.tsv").write_text("Source\tTarget\n" + "a\t1\n" * rows)
    lra_reference.dump(clone, out, "pipeline_small")
    record = cast(Mapping[str, np.ndarray], np.load(out / "pipeline_small.npz"))
    max_length, batch_size = lra_reference.PIPELINES["small"]
    assert cast(
        list[object],
        vars(sys.modules["lra_benchmarks.listops.input_pipeline"])["GETS"],
    ) == [
        {
            "n_devices": 1,
            "task_name": "basic",
            "data_dir": f"{data}/",
            "batch_size": batch_size,
            "max_length": max_length,
        },
    ]
    # Insertion order: a builtin set of these ints iterates as 1, 3, 5, 9.
    assert np.array_equal(record["tokens"], [5, 3, 9, 1])
    assert int(record["vocab_size"]) == 6
    # The fake serves a full batch and a short one each pass, whatever the file.
    assert np.array_equal(record["train_sizes"], sizes)
    assert record["train_inputs"].dtype == np.uint8
    assert record["train_inputs"].shape == (sum(sizes), max_length)
    assert np.array_equal(record["val_sizes"], [4, 4])
    assert np.array_equal(record["test_targets"], [0])
    assert cast(list[object], vars(sys.modules["tensorflow.data"])["CALLS"]) == [
        (f"{data}/basic_train.tsv", False),
    ]
    assert sys.path[0] == str(clone)


class _Tensor:
    def __init__(self, value: np.ndarray) -> None:
        self.value = value

    def numpy(self) -> np.ndarray:
        return self.value


class _Data:
    def __init__(self, ids: int) -> None:
        self.ids = ids

    def repeat(self) -> _Data:
        return self

    def __iter__(self) -> Generator[dict[str, _Tensor]]:
        yield {
            "inputs": _Tensor(np.array([[self.ids]])),
            "targets": _Tensor(np.array([0])),
        }


def test_ids_up_to_255_fit_a_byte_and_past_it_are_refused() -> None:
    record = lra_reference._batches("train", _Data(255), None)
    assert record["train_inputs"].tolist() == [[255]]
    with pytest.raises(ValueError, match="above 255"):
        lra_reference._batches("train", _Data(256), None)


def test_a_training_run_records_each_update_its_forward_and_masks(
    clone: Path,
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    (out / "generated_small").mkdir(parents=True)
    (out / "train_smoke_model").mkdir()
    lra_reference.dump(clone, out, "train_smoke")
    record = cast(Mapping[str, np.ndarray], np.load(out / "train_smoke.npz"))
    per_update = [
        "params/w",
        "moments/w/grad_ema",
        "moments/w/grad_sq_ema",
        "batch/inputs",
        "batch/targets",
        "metrics/loss",
        "metrics/learning_rate",
        "step",
    ]
    assert sorted(record) == sorted(
        [
            "init/w",
            "init/b",
            "forward/eval",
            "forward/train",
            *(f"update{i}/{key}" for i in range(3) for key in per_update),
            "eval0/metrics/loss",
            "eval0/metrics/denominator",
            "eval0/batch/inputs",
            "eval0/batch/targets",
            "scalars",
            "draws",
            "sites",
            "mask0",
            "mask1",
            "mask2",
        ],
    )
    assert record["init/w"] == 2.0
    assert record["init/b"].shape == (2,)
    assert np.array_equal(record["forward/eval"], [[2.0] * 3] * 2)
    for i, width in enumerate((3, 4, 5)):
        prefix = f"update{i}/"
        assert record[f"{prefix}params/w"] == 3.0 + i
        assert record[f"{prefix}moments/w/grad_ema"] == 3.0 + i
        assert record[f"{prefix}moments/w/grad_sq_ema"] == (3.0 + i) ** 2
        assert record[f"{prefix}batch/inputs"].shape == (2, width)
        assert record[f"{prefix}metrics/learning_rate"] == 1.0
        assert record[f"{prefix}step"] == i + 1
    assert record["eval0/batch/inputs"].shape == (2, 5)
    assert record["eval0/metrics/denominator"] == 2.0
    # Calls: the init (1), a lambda (2), each update's eval and train forward
    # before it (3, 4, only the first), the updates (5-7), the evaluation (8).
    draws = json_loads(str(record["draws"]), list[tuple[list[int], int, int, str, int]])
    # Three dropouts of one shape per call: ordinals 0-2, restarting each call.
    assert [
        (shape, width, ordinal, call) for shape, width, ordinal, _, call in draws
    ] == [
        ([2], 32, 0, 1),
        *(
            (shape, 32, ordinal, call)
            for shape, call in (([2, 3], 4), ([2, 3], 5), ([2, 4], 6), ([2, 5], 7))
            for ordinal in (0, 1, 2)
        ),
    ]
    assert [d[3].split(":")[0] for d in draws] == [
        "nn/base.py",
        *["nn/stochastic.py"] * 12,
    ]
    sites = json_loads(str(record["sites"]), dict[str, int])
    assert sorted((s.split(":")[0], n) for s, n in sites.items()) == [
        ("nn/base.py", 1),
        ("nn/stochastic.py", 12),
    ]
    # The last update's masks, replayed from their key 0.
    for ordinal in (0, 1, 2):
        keep = lra_reference.pinned_bits((2, 5), ordinal, 32) / 2.0**32 < 0.9
        assert record[f"mask{ordinal}"].dtype == np.uint8
        assert np.array_equal(record[f"mask{ordinal}"], keep.astype(np.uint8))
    assert cast(list[object], vars(sys.modules["jax.random"])["KEYS"]) == [0]
    assert cast(
        list[object],
        vars(sys.modules["flax.deprecated.nn.stochastic"])["RNGS"],
    ) == [0]
    assert cast(list[object], vars(sys.modules["jax"])["JITS"]) == [
        ((), {"backend": "cpu"}),
    ]
    # Every pmap of their run became a vmap of the same axis name, under disable_jit.
    assert cast(list[object], vars(sys.modules["jax"])["PMAPS"]) == []
    assert cast(list[object], vars(sys.modules["jax"])["VMAPS"]) == ["batch"] * 5
    assert cast(list[object], vars(sys.modules["jax"])["DISABLED"]) == [True, False]
    assert json_loads(str(record["scalars"]), list[tuple[str, float, int]]) == [
        ("eval_loss", 1.5, 1),
    ]
    assert sys.argv == [
        "train",
        f"--config={clone}/lra_benchmarks/listops/configs/transformer_base.py",
        f"--model_dir={out / 'train_smoke_model'}",
        f"--data_dir={out / 'generated_small'}/",
        f"--config.num_train_steps={lra_reference.STEPS}",
        f"--config.eval_frequency={lra_reference.STEPS - 1}",
        f"--config.num_eval_steps={lra_reference.EVAL_BATCHES}",
        "--config.save_checkpoints=False",
        *(f"--config.{k}={v}" for k, v in lra_reference.SMOKE.items()),
    ]
    assert sys.path[0] == str(clone)
    jax = vars(sys.modules["jax"])
    assert [
        cast(Callable[..., object], jax[n]).__module__ for n in ("jit", "pmap")
    ] == ["jax", "jax"]
    writer = cast(type, vars(sys.modules["flax.metrics.tensorboard"])["SummaryWriter"])
    assert writer.__module__ == "flax.metrics.tensorboard"


def test_a_wide_run_keeps_their_widths_in_one_layer(
    clone: Path,
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    (out / "generated_small").mkdir(parents=True)
    lra_reference.dump(clone, out, "train_wide")
    assert f"--data_dir={out / 'generated_small'}/" in sys.argv
    assert sys.argv[-3:] == [
        "--config.batch_size=3",
        "--config.max_length=8",
        "--config.num_layers=1",
    ]
    assert (out / "train_wide.npz").is_file()


def test_the_metric_runs_their_nested_run_eval(clone: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    data = out / "generated_full"
    data.mkdir(parents=True)
    lra_reference.dump(clone, out, "metric_full")
    record = cast(Mapping[str, np.ndarray], np.load(out / "metric_full.npz"))
    batch_size = lra_reference.PIPELINES["full"][1]
    assert cast(
        list[object],
        vars(sys.modules["lra_benchmarks.listops.input_pipeline"])["GETS"],
    ) == [
        {
            "n_devices": 1,
            "task_name": "basic",
            "data_dir": f"{data}/",
            "batch_size": batch_size,
            "max_length": 2000,
        },
    ]
    rng = np.random.RandomState(lra_reference.METRIC_SEED)
    logits = [
        (3 * rng.standard_normal((1, 32, 10))).astype(np.float32) for _ in range(2)
    ]
    assert sorted(record) == sorted(
        [
            *(f"{k}{i}" for i in range(2) for k in ("logits", "targets")),
            *(f"metrics{i}/{k}" for i in range(2) for k in ("loss", "denominator")),
            "summary/loss",
        ],
    )
    for i in range(2):
        assert np.array_equal(record[f"logits{i}"], logits[i].reshape(32, 10))
        assert np.array_equal(record[f"targets{i}"], np.arange(32))
        assert float(record[f"metrics{i}/loss"]) == float(np.sum(logits[i]))
    total = np.float32(np.sum(logits[0])) + np.float32(np.sum(logits[1]))
    assert float(record["summary/loss"]) == float(total)
    assert cast(list[object], vars(sys.modules["jax"])["PMAPS"]) == ["batch"]
    assert cast(list[object], vars(sys.modules["tensorflow.data"])["CALLS"]) == [
        (f"{data}/basic_train.tsv", False),
    ]


def test_a_nested_function_compiles_from_their_file(tmp_path: Path) -> None:
    path = tmp_path / "train.py"
    path.write_text("def main():\n    def run_eval():\n        return 7\n")
    run_eval = lra_reference._nested_function(path, "main", "run_eval", {})
    assert run_eval() == 7
    assert cast(FunctionType, run_eval).__code__.co_filename == str(path)


def test_a_function_missing_from_their_main_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "train.py"
    path.write_text("def main():\n    pass\n")
    with pytest.raises(ValueError, match="not enough values"):
        lra_reference._nested_function(path, "main", "run_eval", {})


def test_the_schedule_is_their_rate_under_pmap(clone: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    lra_reference.dump(clone, out, "schedule")
    rates = cast(np.ndarray, np.load(out / "schedule.npy"))
    assert rates.dtype == np.float32
    assert rates.shape == (lra_reference.SCHEDULE_STEPS,)
    assert rates[3] == np.float32(3) * np.float32(0.05)
    assert cast(
        list[object],
        vars(sys.modules["lra_benchmarks.utils.train_utils"])["BASES"],
    ) == [0.05]
    assert cast(list[object], vars(sys.modules["jax"])["PMAPS"]) == [None]
    assert sys.path[0] == str(clone)


def test_an_unknown_stage_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown stage 'bogus'"):
        lra_reference.dump(tmp_path, tmp_path / "out", "bogus")


def test_saved_arrays_load_as_an_npz(tmp_path: Path) -> None:
    path = tmp_path / "x.npz"
    lra_reference.save_arrays(path, {"a/b": np.arange(3), "t": np.array("text")})
    loaded = cast(Mapping[str, np.ndarray], np.load(path))
    assert np.array_equal(loaded["a/b"], [0, 1, 2])
    assert str(loaded["t"]) == "text"


def test_a_call_site_is_the_frame_that_called_into_the_package(tmp_path: Path) -> None:
    """Frames before the package (a callback here) and inside it are passed."""
    call = cast(
        Callable[[Callable[[], str]], str],
        _function(tmp_path / "pkg" / "calls.py", "wrap"),
    )
    site = call(lambda: lra_reference._call_site("pkg"))
    assert site.startswith("scripts/lra_reference_test.py:")
    with pytest.raises(ValueError, match="No frame is in 'nowhere'"):
        lra_reference._call_site("nowhere")


def test_the_call_site_walk_starts_at_its_own_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not where ``walk_stack(None)`` starts, which is frames up on 3.12."""
    starts: list[FrameType | None] = []
    walk = partial(_walk_noting, starts, traceback.walk_stack)
    monkeypatch.setattr(traceback, "walk_stack", walk)
    with pytest.raises(ValueError, match="No frame is in 'nowhere'"):
        lra_reference._call_site("nowhere")
    assert [start and start.f_code.co_filename for start in starts] == [
        lra_reference.__file__,
    ]


def _function(path: Path, name: str) -> object:
    """Write ``def name(f): return f()`` to ``path``, import it from there, return it."""
    path.parent.mkdir()
    path.write_text(f"def {name}(f):\n    return f()\n")
    spec = util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(object, vars(module)[name])


def _walk_noting(
    starts: list[FrameType | None],
    walk: Callable[[FrameType | None], Iterator[tuple[FrameType, int]]],
    start: FrameType | None,
) -> Iterator[tuple[FrameType, int]]:
    """Walk as ``walk_stack`` does, noting in ``starts`` the frame it starts at."""
    starts.append(start)
    return walk(start)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
