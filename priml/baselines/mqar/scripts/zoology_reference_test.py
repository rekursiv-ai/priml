"""Unit tests of the reference RUNNER, not of Zoology.

The runner executes the real Zoology clone in its own environment, which CI
does not have. Here a fake ``zoology`` package, written to ``tmp_path`` with
the module and attribute names the runner reaches, stands in for it, so these
tests show only that the runner drives what it says (their ``prepare_data``,
``LanguageModel``, ``Trainer.fit``, ``compute_metrics``, scheduler) and saves
what the parity script reads.
"""

from __future__ import annotations

from functools import partial
from importlib import machinery
from typing import TYPE_CHECKING, Final, cast

import contextlib
import sys
import traceback
import types

from torch import Tensor, nn
from torch.nn import functional

import pytest
import torch

from priml.baselines.mqar.scripts import zoology_reference
from priml.baselines.mqar.scripts.zoology_reference import (
    PAPER_RUN,
    CpuForCuda,
    DrawLog,
    PinnedDraws,
)
from priml.testing.imports import import_isolation


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator
    from pathlib import Path


_FAKE: Final = {
    "zoology/__init__.py": "",
    "zoology/data/__init__.py": "",
    "zoology/config.py": """
import copy


class _Config:
    def __init__(self, **fields):
        self.__dict__.update(self.defaults())
        self.__dict__.update(fields)

    def defaults(self):
        return {}

    def model_copy(self, *, update=None, deep=False):
        copied = copy.deepcopy(self) if deep else copy.copy(self)
        copied.__dict__.update(update or {})
        return copied


class DataConfig(_Config):
    def defaults(self):
        return {"seed": 123, "cache_dir": "/cache"}


class ModelConfig(_Config):
    def defaults(self):
        return {"d_model": 3}


class TrainConfig(_Config):
    def defaults(self):
        return {
            "run_id": "default",
            "seed": 123,
            "max_epochs": 4,
            "learning_rate": 4e-3,
            "weight_decay": 0.1,
            "early_stopping_metric": "valid/accuracy",
            "early_stopping_threshold": 0.99,
            "slice_keys": [],
            "loss_type": "ce",
            "input_type": "discrete",
        }
""",
    "zoology/data/multiquery_ar.py": """
import types

import torch

from zoology.config import _Config


class MQARConfig(_Config):
    pass


CALLS = []


def multiquery_ar(**fields):
    CALLS.append(fields)
    shape = (fields["num_examples"], fields["input_seq_len"])
    inputs = torch.randint(fields["vocab_size"], shape)
    return types.SimpleNamespace(inputs=inputs, labels=inputs + 1)
""",
    "zoology/data/utils.py": """
import torch


CALLS = []


def prepare_data(config):
    CALLS.append(config)
    batch = (torch.arange(6).reshape(3, 2), torch.ones(3, 2, dtype=torch.long))
    slices = [{"num_kv_pairs": 2}] * 3
    count = 2 if hasattr(config, "train_configs") else 6
    train = [((batch[0] + i) % 7, batch[1], slices) for i in range(count)]
    test = [(batch[0], batch[1] * 2, slices), (batch[0][:1], batch[1][:1], slices[:1])]
    return train, test
""",
    "zoology/model.py": """
import torch
from torch import nn


class LanguageModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        config.d_model = -1
        self.table = nn.Embedding(7, 3, device="cuda")
        self.head = nn.Linear(3, 7)
        self.drop = nn.Dropout(0.5)

    def forward(self, ids):
        return self.head(self.drop(self.table(ids)))
""",
    "zoology/train.py": """
import torch
from torch.nn import functional


class Trainer:
    def __init__(self, **fields):
        self.fields = fields
        self.__dict__.update(fields)

    def fit(self):
        len(self.train_dataloader)  # Their tqdm reads the length.
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        for epoch in range(self.max_epochs):
            self.model.train()
            for inputs, targets, slices in self.train_dataloader:
                seed = torch.initial_seed()
                self.optimizer.zero_grad()
                logits = self.model(inputs)
                loss = functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
                loss.backward()
                self.optimizer.step()
                self.logger.log({"train/loss": loss.item(), "seed": seed})
            for inputs, targets, slices in self.test_dataloader:
                pass
            accuracy = 0.5 * epoch
            self.logger.log({"valid/loss": 1.0, "valid/accuracy": accuracy})
            if accuracy > self.early_stopping_threshold:
                break


def compute_metrics(preds, targets, slices):
    return [
        {"accuracy": (p == t).to(float).mean().item(), **s}
        for p, t, s in zip(preds, targets, slices)
    ]
""",
    "zoology/utils.py": """
import torch


def set_determinism(seed):
    torch.manual_seed(seed)
""",
    "zoology/experiments/paper_configs/iclr24_zoology_figure2/configs.py": f"""
from zoology.config import DataConfig, ModelConfig, TrainConfig

configs = [
    TrainConfig(run_id="other", data=DataConfig(), model=ModelConfig()),
    TrainConfig(run_id="{PAPER_RUN}", data=DataConfig(), model=ModelConfig()),
]
""",
}


_CALLERS: Final = frozenset({"zoology_reference_test.py", "trampoline.py"})
"""The innermost frame outside torch and the runner: this test, or, under
mutation testing, mutmut's ``trampoline.py`` wrapping the runner's functions."""


class _Series:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def mean(self) -> float:
        return sum(self.values) / len(self.values)


class _DataFrame:
    """pandas' ``DataFrame`` as their ``test`` reads it: one column's mean."""

    def __init__(self, rows: list[dict[str, float]]) -> None:
        self.rows = rows

    def __getitem__(self, key: str) -> _Series:
        return _Series([row[key] for row in self.rows])


@contextlib.contextmanager
def _fake_checkout(root: Path) -> Generator[Path]:
    """Write the fake checkout and stub pandas; undo every import on exit."""
    for name, text in _FAKE.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    with import_isolation():
        pandas = types.ModuleType("pandas")
        pandas.__spec__ = machinery.ModuleSpec("pandas", None)
        pandas.__dict__["DataFrame"] = _DataFrame
        sys.modules["pandas"] = pandas
        yield root


@pytest.fixture
def clone(tmp_path: Path) -> Generator[Path]:
    """Yield the fake checkout; drop its modules and path entries afterwards."""
    with _fake_checkout(tmp_path / "clone") as root:
        yield root


def test_the_clone_s_modules_and_path_are_gone_afterwards(tmp_path: Path) -> None:
    path = list(sys.path)
    names = {"zoology", "pandas"}
    before = {m: sys.modules[m] for m in sys.modules if m.split(".")[0] in names}
    with _fake_checkout(tmp_path / "clone") as root:
        sys.path.insert(0, str(root))
        zoology_reference._Zoology().paper_config()
        assert sys.modules["zoology"].__file__ == str(root / "zoology" / "__init__.py")
    after = {m: sys.modules[m] for m in sys.modules if m.split(".")[0] in names}
    assert after == before
    assert sys.path == path


def test_dump_saves_every_measurement_from_their_code(
    clone: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One dump, every measurement: the clone comes first on ``sys.path``.

    A decoy ``zoology`` that refuses to import sits at the front of the path, so
    the clone must be inserted ahead of it; ``out`` is nested and already
    exists, so the directory is made with its parents and tolerates itself.
    """
    decoy = tmp_path / "decoy" / "zoology"
    decoy.mkdir(parents=True)
    (decoy / "__init__.py").write_text("raise ImportError('decoy')\n")
    sys.path.insert(0, str(decoy.parent))
    monkeypatch.setattr(zoology_reference, "SCHEDULE_EPOCHS", 5)
    out = tmp_path / "nested" / "out"
    out.mkdir(parents=True)
    zoology_reference.dump(clone, out)
    measured = {p.stem: torch.load(p, weights_only=False) for p in out.iterdir()}
    _check_inputs(clone, measured)
    _check_updates(measured)
    _check_integration(measured)
    assert sorted(measured) == [
        "data",
        "forward",
        "init",
        "integration",
        "metric",
        "schedule",
        "seeded",
        "updates",
        "variant",
    ]


def _check_inputs(clone: Path, measured: dict[str, object]) -> None:
    """Check the data, the generator call, the init records, and the forward rows."""
    data = cast(dict[str, Tensor], measured["data"])
    assert data["train_sizes"].tolist() == [3] * 6
    assert data["test_sizes"].tolist() == [3, 1]
    assert torch.equal(data["train_inputs"][3:6], torch.arange(6).reshape(3, 2) + 1)
    assert data["test_labels"].tolist() == [[2, 2], [2, 2], [2, 2], [1, 1]]
    mqar = sys.modules["zoology.data.multiquery_ar"]
    assert mqar.__dict__["CALLS"] == [
        {
            "vocab_size": 64,
            "num_examples": 7,
            "input_seq_len": 16,
            "seed": 11,
            "num_kv_pairs": 3,
            "random_non_queries": True,
        },
    ]
    torch.manual_seed(5)
    expected = torch.randint(64, (7, 16))
    variant = cast(dict[str, Tensor], measured["variant"])
    assert torch.equal(variant["inputs"], expected)
    assert torch.equal(variant["labels"], expected + 1)
    prepared = cast(list[object], vars(sys.modules["zoology.data.utils"])["CALLS"])
    assert cast(dict[str, object], vars(prepared[0]))["cache_dir"] is None
    init = cast(dict[str, object], measured["init"])
    assert sorted(init) == ["draws", "moved", "sites", "state"]
    assert init["moved"] == 1
    assert [d[0] for d in cast(list[tuple[str]], init["draws"])] == [
        "normal_",
        "uniform_",
        "uniform_",
    ]
    assert sum(cast(dict[str, int], init["sites"]).values()) == 3
    names = ["table.weight", "head.weight", "head.bias"]
    assert list(cast(dict[str, Tensor], init["state"])) == names
    assert list(cast(dict[str, Tensor], measured["seeded"])) == names
    forward = cast(dict[str, Tensor], measured["forward"])
    assert torch.equal(forward["inputs"], torch.arange(6).reshape(3, 2))
    assert not torch.equal(forward["eval"], forward["train"])
    del clone


def _check_updates(measured: dict[str, object]) -> None:
    """Five updates, each after its own reseed, their test, the metric, the rates."""
    updates = cast(dict[str, object], measured["updates"])
    assert sorted(updates) == ["draws", "logged", "sites", "states"]
    states = cast(list[dict[str, Tensor]], updates["states"])
    assert len(states) == zoology_reference.UPDATES
    assert [int(s["head.weight[step]"]) for s in states] == [1, 2, 3, 4, 5]
    assert all(s["lr"].tolist() == [4e-3] for s in states)
    logged = cast(list[dict[str, float]], updates["logged"])
    seeds = [entry["seed"] for entry in logged if "seed" in entry]
    first = zoology_reference.STEP_SEED
    assert seeds == list(range(first, first + zoology_reference.UPDATES))
    assert sorted(logged[-1]) == ["valid/accuracy", "valid/loss"]
    draws = cast(list[tuple[str, tuple[int, ...]]], updates["draws"])
    assert {d[0] for d in draws} == {"bernoulli_"}
    assert sum(cast(dict[str, int], updates["sites"]).values()) == len(draws)
    metric = cast(dict[str, object], measured["metric"])
    preds = cast(Tensor, metric["preds"])
    assert preds.reshape(-1)[:3].tolist() == [2, -1, -1]
    # Rows [2, -1], [-1, 2], [-1, -1], [1, -1] against [2, 2], [2, 2], [2, 2], [1, 1].
    assert metric["accuracy"] == (0.5 + 0.5 + 0.0 + 0.5) / 4
    # The fake run's four epochs: from its rate down to exactly 0 at the fourth.
    schedule = cast(Tensor, measured["schedule"])
    assert schedule.dtype == torch.float64
    rates = [float(rate) for rate in schedule]
    assert len(rates) == zoology_reference.SCHEDULE_EPOCHS
    assert rates[0] == 4e-3
    assert rates[0] > rates[1] > rates[2] > rates[3] > rates[4] == 0.0


def _check_integration(measured: dict[str, object]) -> None:
    """Their ``train`` to the end, and stopped by its first test."""
    runs = cast(dict[str, dict[str, object]], measured["integration"])
    assert sorted(runs["full"]) == ["draws", "logged", "sites", "state"]
    tests = {
        name: sum("valid/loss" in e for e in cast(list[dict[str, float]], r["logged"]))
        for name, r in runs.items()
    }
    # The fake's accuracy is 0.5 per epoch: never above 0.99 in 3 epochs; above -1 at once.
    assert tests == {"full": 3, "stopped": 1}
    # Their tiny data config gives two training batches an epoch.
    updates = {
        name: sum("train/loss" in e for e in cast(list[dict[str, float]], r["logged"]))
        for name, r in runs.items()
    }
    assert updates == {"full": 6, "stopped": 2}
    prepared = cast(list[object], vars(sys.modules["zoology.data.utils"])["CALLS"])
    # The first call is the paper run's; the next two are the integration runs'.
    batch_sizes = [cast(dict[str, object], vars(c))["batch_size"] for c in prepared[1:]]
    assert batch_sizes == [4, 4]
    draws = cast(list[tuple[str, tuple[int, ...]]], runs["full"]["draws"])
    assert sum(cast(dict[str, int], runs["full"]["sites"]).values()) == len(draws)
    assert sorted(cast(dict[str, Tensor], runs["full"]["state"])) == [
        "head.bias",
        "head.weight",
        "table.weight",
    ]


def test_their_paper_config_is_picked_by_run_id_with_the_cache_off(clone: Path) -> None:
    sys.path.insert(0, str(clone))
    config = zoology_reference._Zoology().paper_config()
    assert config.run_id == PAPER_RUN
    assert cast(dict[str, object], vars(config.data))["cache_dir"] is None


def test_the_tiny_config_holds_exp000_s_recipe_at_tiny_sizes(clone: Path) -> None:
    sys.path.insert(0, str(clone))
    config = zoology_reference._Zoology().tiny_config(0.5)
    tiny = zoology_reference.TINY
    assert (
        config.learning_rate,
        config.max_epochs,
        config.early_stopping_threshold,
    ) == (tiny["learning_rate"], tiny["max_epochs"], 0.5)
    assert vars(config.model) == {
        "d_model": tiny["d_model"],
        "n_layers": 2,
        "block_type": "TransformerBlock",
        "max_position_embeddings": tiny["input_seq_len"],
        "vocab_size": tiny["vocab_size"],
        "sequence_mixer": {
            "name": "zoology.mixers.attention.MHA",
            "kwargs": {"dropout": 0.1, "num_heads": 1},
        },
        "state_mixer": {"name": "torch.nn.Identity", "kwargs": {}},
    }
    data = cast(dict[str, object], vars(config.data))
    assert data["batch_size"] == tiny["batch_size"]
    segments = {
        split: cast(list[object], data[f"{split}_configs"])
        for split in ("train", "test")
    }
    for split, examples in (("train", "train_examples"), ("test", "test_examples")):
        (segment,) = segments[split]
        assert vars(segment) == {
            "num_examples": tiny[examples],
            "vocab_size": tiny["vocab_size"],
            "input_seq_len": tiny["input_seq_len"],
            "num_kv_pairs": tiny["num_kv_pairs"],
            "random_non_queries": False,
        }


def test_their_trainer_gets_every_field_train_hands_it(clone: Path) -> None:
    """As their ``train`` builds it, but on the CPU and logging to the recorder."""
    sys.path.insert(0, str(clone))
    zoo = zoology_reference._Zoology()
    config = zoo.paper_config()
    model, train, test = nn.Linear(2, 3), object(), object()
    recorder = zoology_reference._Recorder()
    trainer = zoo.trainer(config, model, train, test, recorder)
    fields = cast(dict[str, object], vars(trainer)["fields"])
    assert fields == {
        "model": model,
        "train_dataloader": train,
        "test_dataloader": test,
        "input_type": "discrete",
        "max_epochs": 4,
        "learning_rate": 4e-3,
        "weight_decay": 0.1,
        "early_stopping_metric": "valid/accuracy",
        "early_stopping_threshold": 0.99,
        "slice_keys": [],
        "loss_type": "ce",
        "device": "cpu",
        "logger": recorder,
    }


def test_a_state_is_recorded_only_with_a_trainer() -> None:
    steps = zoology_reference._Steps([], nn.Linear(2, 3))
    assert len(steps) == 0
    with pytest.raises(ValueError, match="trainer"):
        steps._record()


def test_pinned_draws_fill_one_formula_and_log_each_draw() -> None:
    first, second = torch.empty(2, 3), torch.empty(4)
    with PinnedDraws() as pins:
        nn.init.normal_(first, mean=1.0, std=2.0)
        nn.init.uniform_(second, a=-1.0, b=3.0)
        nn.init.normal_(second)
    u = torch.arange(14, dtype=torch.float64) % 97 / 97
    assert torch.equal(first, (1.0 + 2.0 * (u[:6] - 0.5)).float().reshape(2, 3))
    assert pins.draws == [
        ("normal_", (2, 3), (1.0, 2.0)),
        ("uniform_", (4,), (-1.0, 3.0)),
        ("normal_", (4,), (0.0, 1.0)),
    ]
    assert torch.equal(second, (u[10:14] - 0.5).float())
    third = torch.empty(5)
    with PinnedDraws():
        nn.init.uniform_(third, a=-1.0, b=3.0)
    assert torch.equal(third, (-1.0 + 4.0 * u[:5]).float())
    assert sum(pins.sites.values()) == 3
    assert {site.split(":")[0] for site in pins.sites} <= _CALLERS, pins.sites


def test_an_unpinned_draw_is_refused_and_other_ops_run() -> None:
    with PinnedDraws():
        assert torch.equal(torch.ones(2) + 1, torch.full((2,), 2.0))
        with pytest.raises(AssertionError, match="Unpinned random primitive"):
            torch.empty(3).bernoulli_(0.5)


def test_the_draw_log_runs_draws_natively_and_logs_them() -> None:
    torch.manual_seed(0)
    expected = torch.empty(3).uniform_()
    torch.manual_seed(0)
    with DrawLog() as log:
        drawn = torch.empty(3).uniform_()
        torch.ones(2).add_(1)
    assert torch.equal(drawn, expected)
    assert log.draws == [("uniform_", (3,))]
    assert list(log.sites.values()) == [1]


def test_the_draw_log_skips_only_a_dropout_that_does_not_drop() -> None:
    """Under ``inference_mode``: off in eval, off at rate 0, logged when it drops."""
    with DrawLog() as log, torch.inference_mode():
        functional.dropout(torch.ones(2), 0.5, training=False)
        functional.dropout(torch.ones(3), 0.0, training=True)
        functional.dropout(torch.ones(4), 0.5, training=True)
    assert log.draws == [("dropout", (4,))]


def test_cuda_factories_build_on_the_cpu_and_are_counted() -> None:
    with CpuForCuda() as devices:
        moved = torch.zeros(2, device="cuda")
        named = torch.zeros(2, device=torch.device("cuda", 0))
        kept = torch.zeros(2, device="cpu")
        plain = torch.zeros(2)
    assert {t.device.type for t in (moved, named, kept, plain)} == {"cpu"}
    assert devices.moved == 2


def test_a_call_site_outside_torch_is_named_by_file_and_line() -> None:
    file, line = zoology_reference._call_site().split(":")
    assert file in _CALLERS
    assert int(line) > 0


def test_the_call_site_walk_starts_at_its_own_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not where ``walk_stack(None)`` starts, which is frames up on 3.12."""
    starts: list[types.FrameType | None] = []
    walk = partial(_walk_noting, starts, traceback.walk_stack)
    monkeypatch.setattr(traceback, "walk_stack", walk)
    _ = zoology_reference._call_site()
    assert [start and start.f_code.co_filename for start in starts] == [
        zoology_reference.__file__,
    ]


def _walk_noting(
    starts: list[types.FrameType | None],
    walk: Callable[[types.FrameType | None], Iterator[tuple[types.FrameType, int]]],
    start: types.FrameType | None,
) -> Iterator[tuple[types.FrameType, int]]:
    """Walk as ``walk_stack`` does, noting in ``starts`` the frame it starts at."""
    starts.append(start)
    return walk(start)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
