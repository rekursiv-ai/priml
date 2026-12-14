"""Unit tests of the reference RUNNER, not of their code.

The runner executes the real recurrent-pretraining clone in its own
environment, which CI does not have. Here a fake ``recpre`` package and
``train.py``, written to ``tmp_path`` with the module and attribute names the
runner reaches, stand in for it, so these tests show only that the runner
drives what it says (their settings, loaders, ``get_lr``, sampler, model,
groups, ``train_step``, and ``validate``) and saves what the parity script
reads.
"""

from __future__ import annotations

from importlib import machinery
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import contextlib
import importlib
import json
import os
import sys
import traceback
import types

from torch import Tensor, nn
from torch.nn import functional

import pytest
import torch
import torch.distributed as dist

from priml.baselines.recurrent_depth.scripts import recpre_reference
from priml.baselines.recurrent_depth.scripts.recpre_reference import PARITY, DrawLog
from priml.testing.imports import import_isolation


if TYPE_CHECKING:
    from collections.abc import Generator


_LAUNCH: Final = {
    "seed": 5,
    "max_tokens": 4 * 4_096 * 3,
    "block_size": 4,
    "eval_iters": 1,
    "partial_depth_eval": [1],
    "optimizer": "Adam",
    "optim_config": {"lr": 0.5},
    "no_weight_decay_for_bias_and_norm_params": True,
    "gradient_checkpointing": True,
    "fabric": {"optim_sharding": True},
    "model_overwrite": {"attn_impl": "tridao"},
    "data_config": {
        "train_data": [{"type": "pqds-pure", "prefix": ""}],
        "val_data": [{"type": "pqds-pure", "prefix": ""}],
    },
}
"""Their launch config's fields the runner and the fake read."""

_FAKE: Final = {
    "recpre/__init__.py": "SEEN = []\n",
    "recpre/settings.py": """
import os


class DataEntry:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class FabricConfig:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class ModelConfig:
    mean_recurrence = 3
    mup_model_scaling_factor = 4

    def __init__(self, overwrite):
        self.overwrite = overwrite

    def construct_model(self, **kwargs):
        from recpre.model import Model

        return Model(self, **kwargs)


class CLISettings:
    def __init__(self, **fields):
        self.__dict__.update(fields)
        assert os.path.isdir(self.tokenizer_path), self.tokenizer_path
        assert os.path.isdir(self.out_dir), self.out_dir
        assert os.path.basename(self.out_dir).startswith("recpre-reference-")
        self.world = int(os.environ["SLURM_NTASKS_PER_NODE"])
        self.nodes = int(os.environ["SLURM_JOB_NUM_NODES"])
        self.loader_block_size = self.block_size + 1
        self.max_steps = None
        self.label_smoothing = 0.0
        self.z_regularization = 0.0
        self.model_config = ModelConfig(self.model_overwrite)
""",
    "recpre/model.py": """
import torch
from torch import nn

import recpre
from recpre.utils import chunked_cross_entropy


class Model(nn.Module):
    def __init__(self, config, objective=None, gradient_checkpointing=False):
        super().__init__()
        summary = {
            key: "chunked" if value is chunked_cross_entropy else value
            for key, value in objective.items()
        }
        recpre.SEEN.append(("model", summary, gradient_checkpointing))
        self.config = config
        self.objective = objective
        self.gradient_checkpointing = gradient_checkpointing
        self.wte = nn.Embedding(7, 3)
        self.norm = nn.Linear(3, 7, bias=False)
        self.step = 0

    def randomized_iteration_sampler(self):
        torch.rand((1,))
        if not self.training:
            return torch.as_tensor(3), torch.as_tensor(0)
        return torch.tensor([self.step % 2]), torch.tensor([1])

    def forward(self, input_ids, labels=None, return_logits=False, num_steps_pair=None):
        if num_steps_pair is None:
            n, k = self.randomized_iteration_sampler()
        else:
            n, k = num_steps_pair[0], num_steps_pair[1]
        noise = torch.randn(7)
        logits = self.norm(self.wte(input_ids)) + noise + (n + 10 * k) * torch.arange(7)
        if labels is None:
            return {"logits": logits if return_logits else None, "loss": None}
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
        return {"logits": logits if return_logits else None, "loss": loss}
""",
    "recpre/optim.py": """
import torch

import recpre


def get_param_groups(named_parameters, no_wd, weight_lr_scale=1.0):
    named = list(named_parameters)
    recpre.SEEN.append(("groups", no_wd, weight_lr_scale))
    if no_wd is not True:
        return [{"params": [p for _, p in named], "base_lr": weight_lr_scale}]
    return [
        {"params": [p for n, p in named if "norm" in n], "base_lr": weight_lr_scale},
        {"params": [p for n, p in named if "wte" in n], "base_lr": 1.0},
    ]


def get_optimizer(name, model, sharding, *, allow_fusion):
    recpre.SEEN.append(
        ("optimizer", name, isinstance(model, torch.nn.Module), sharding, allow_fusion)
    )

    def build(groups, **settings):
        recpre.SEEN.append(("settings", settings))
        return torch.optim.Adam(groups, **settings)

    return build
""",
    "recpre/utils.py": """
import torch

import recpre


chunked_cross_entropy = object()


class SimpleFabric:
    @property
    def device(self):
        return self.local_device

    def seed_everything(self, seed):
        torch.manual_seed(seed)
        return seed

    def setup(self, model, *, compile):
        recpre.SEEN.append(("setup", compile, model.step))
        if not self.use_dumb_allreduce:
            raise NotImplementedError("their DDP wrapper")
        return model.to(self.device)
""",
    "recpre/tokenizer.py": """
import os


class Tokenizer:
    def __init__(self, path):
        assert os.path.isdir(path), path
        self.path = path
        self.bos_id, self.eos_id, self.pad_id = 1, 2, 3
        self.processor = object()
""",
    "train.py": """
import torch

import recpre

# Their import-time health check; the runner must report one device here.
COUNT = torch.cuda._device_count_nvml()
SEEN = recpre.SEEN


class Loader:
    def __init__(self, rows, size, *, fail):
        self.rows, self.size, self.fail = rows, size, fail

    def __iter__(self):
        torch.empty((), dtype=torch.int64).random_()
        for offset in range(0, len(self.rows) - self.size + 1, self.size):
            batch = self.rows[offset : offset + self.size]
            yield batch[:, :-1], batch[:, 1:], None
        if self.fail:
            raise IndexError("their stream names the file after the last")


def create_dataloaders(batch_size, block_size, fabric, seed, *, cfg, tokenizer):
    assert block_size == cfg.loader_block_size
    rank = fabric.global_rank_for_creating_dataloader
    SEEN.append(("loaders", rank, fabric.world_size, cfg.world, seed, tokenizer.pad_id))
    fabric.print("Creating dataloaders")
    rows = torch.arange(2 * 8 * block_size).reshape(-1, block_size) % 7
    rows = rows + fabric.global_rank_for_creating_dataloader + fabric.world_size
    rows = rows % 7
    train = Loader(rows, batch_size, fail=False)
    val = Loader(rows[:5], batch_size, fail=True)
    return train, val, None


def get_lr(step, max_steps, cfg):
    return cfg.optim_config["lr"] * step / max_steps


def train_step(input_ids, labels, fabric, state, running_loss, running_ppl, cfg):
    if state["microbatch_step"] == 0:
        flags = {
            key: value
            for key, value in state.items()
            if key not in ("model", "optimizer", "tokenizer", "metrics")
        }
        windows = (running_loss.window, running_ppl.window)
        SEEN.append(("start", flags, dict(state["metrics"]), windows, repr(cfg.max_steps)))
    state["microbatch_step"] += 1
    SEEN.append(("step", fabric.rank, fabric.world_size, state["tokenizer"].pad_id))
    model = state["model"]
    model.step = state["microbatch_step"]
    outputs = model(input_ids, labels=labels)
    outputs["loss"].backward()
    metrics = state["metrics"]
    metrics["mbs_loss"] = outputs["loss"].detach()
    running_loss.update(outputs["loss"])
    running_ppl.update(outputs["loss"].exp())
    lr = get_lr(state["microbatch_step"], cfg.max_steps, cfg)
    for group in state["optimizer"].param_groups:
        group["lr"] = torch.as_tensor(lr * group["base_lr"])
    metrics["grad_norm"] = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    state["optimizer"].step()
    state["optimizer"].zero_grad()
    metrics["lr"] = lr


def validate(fabric, model, val_loader, tokenizer, cfg):
    SEEN.append(("validate", fabric.rank, fabric.world_size, tokenizer.pad_id))
    model.eval()
    losses = []
    for index, (input_ids, labels, _) in enumerate(val_loader):
        if index >= cfg.eval_iters:
            break
        out = model(input_ids, return_logits=True, num_steps_pair=torch.as_tensor([1, 0]))
        losses.append(out["logits"].mean())
    model.train()
    return {"val_loss": torch.stack(losses).mean()}
""",
}


class _RunningMean:
    """torchmetrics' ``RunningMean`` as their ``train_step`` uses it."""

    def __init__(self, window: int) -> None:
        self.window = window
        self.values: list[Tensor] = []

    def update(self, value: Tensor) -> None:
        self.values.append(value)


_ROWS: Final = (torch.arange(16 * 5).reshape(16, 5) + 1) % 7
"""The fake's rows for rank 0 of one: tokens shifted by the world size."""

_CALLERS: Final = frozenset({"recpre_reference_test.py", "trampoline.py", "model.py"})


_OURS: Final = frozenset({"recpre", "train", recpre_reference.TRAIN_MODULE})
"""Top-level module names a load of the checkout touches."""


@contextlib.contextmanager
def _fake_checkout(root: Path) -> Generator[Path]:
    """Write the fake checkout and their two libraries; restore imports afterwards."""
    for name, text in _FAKE.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    launch = root / recpre_reference.LAUNCH_CONFIG
    launch.parent.mkdir(parents=True)
    launch.write_text(json.dumps(_LAUNCH))
    with import_isolation():
        for name, attribute, value in (
            ("jsonargparse._loaders_dumpers", "yaml_load", json.loads),
            ("torchmetrics.aggregation", "RunningMean", _RunningMean),
        ):
            module = types.ModuleType(name)
            module.__spec__ = machinery.ModuleSpec(name, None)
            module.__dict__[attribute] = value
            sys.modules[name] = module
        # Modules of these names from before are set aside, then put back.
        for name in [m for m in sys.modules if m.split(".")[0] in _OURS]:
            del sys.modules[name]
        # Another test's module named ``train`` stays imported: the runner must
        # load theirs from the clone regardless.
        sys.modules["train"] = types.ModuleType("train")
        yield root


@pytest.fixture
def clone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Path]:
    """Yield the fake checkout, with their launch's two node counts in the environment."""
    for name in ("SLURM_NTASKS_PER_NODE", "SLURM_JOB_NUM_NODES"):
        monkeypatch.setenv(name, os.environ.get(name, "0"))
    with _fake_checkout(tmp_path / "clone") as root:
        yield root


def test_loading_the_checkout_leaves_no_module_or_path_behind(tmp_path: Path) -> None:
    def ours() -> dict[str, object]:
        return {m: sys.modules[m] for m in sys.modules if m.split(".")[0] in _OURS}

    modules, path = ours(), list(sys.path)
    with _fake_checkout(tmp_path / "clone") as root:
        recpre_reference.Recpre(root)
        assert recpre_reference.TRAIN_MODULE in sys.modules
        assert str(root) in sys.path
    assert (ours(), sys.path) == (modules, path)


def test_dump_saves_every_measurement_from_their_code(
    clone: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    groups: list[object] = []

    def init_process_group(backend: str, rank: int, world_size: int) -> None:
        groups.append((backend, rank, world_size))

    def destroy_process_group() -> None:
        groups.append("destroyed")

    monkeypatch.setattr(dist, "init_process_group", init_process_group)
    monkeypatch.setattr(dist, "destroy_process_group", destroy_process_group)
    # One more than the fake's eight training batches: the stream runs out.
    monkeypatch.setattr(recpre_reference, "TRAIN_BATCHES", 9)
    monkeypatch.setattr(recpre_reference, "SAMPLED_STEPS", 4)
    monkeypatch.setattr(recpre_reference, "UPDATES", 2)
    threads: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", threads.append)
    monkeypatch.delenv("MASTER_ADDR", raising=False)
    monkeypatch.delenv("MASTER_PORT", raising=False)
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "tokenizer").mkdir()
    count = cast(object, torch.cuda.__dict__["_device_count_nvml"])
    recpre_reference.dump(clone, tmp_path / "data", tmp_path / "tokenizer", out)
    assert torch.cuda.__dict__["_device_count_nvml"] is count
    assert threads == [1]
    train = sys.modules[recpre_reference.TRAIN_MODULE]
    assert train.__dict__["COUNT"] == 1
    assert train.__file__ == str(clone / "train.py")
    assert "create_dataloaders" not in vars(sys.modules["train"])
    single = ("loaders", 0, 1, 1, 5, 3)
    worlds = [
        ("loaders", rank, world, world, 5 + rank, 3)
        for world, ranks in recpre_reference.WORLDS
        for rank in ranks
    ]
    objective = {
        "op": "chunked",
        "label_smoothing": 0.0,
        "ignore_index": 3,
        "z_regularization": 0.0,
    }
    flags = {
        "data_scheduler": None,
        "microbatch_step": 0,
        "optimizer_step": 0,
        "is_accumulating": False,
        "should_exit_training": False,
    }
    metrics = {"lr": 0.0, "grad_norm": 0.0, "current_batch_size": 0}
    step = ("step", 0, 1, 3)
    assert sys.modules["recpre"].__dict__["SEEN"] == [
        single,
        *worlds,
        ("model", {"ignore_index": -1, "z_regularization": 0.0}, False),
        single,
        ("model", objective, True),
        ("groups", True, 1.0),
        single,
        ("setup", False, 0),
        ("groups", True, 1 / 4),
        ("optimizer", "Adam", True, False, True),
        ("settings", {"lr": 0.5}),
        ("start", flags, metrics, (4, 4), repr(4 * 4_096 * 3 // (2 * 4))),
        step,
        step,
        ("validate", 0, 1, 3),
        step,
    ]
    measured = {p.stem: torch.load(p, weights_only=False) for p in out.iterdir()}
    assert sorted(measured) == [
        "eval",
        "forward",
        "init",
        "loader",
        "sampler",
        "schedule",
        "updates",
    ]
    assert groups == [("gloo", 0, 1), "destroyed"]
    assert (os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"]) == (
        "127.0.0.1",
        "29517",
    )
    _check_loader(cast(dict[str, object], measured["loader"]))
    _check_schedule_and_sampler(measured)
    _check_model(measured)
    _check_updates(measured)


def _check_loader(loader: dict[str, object]) -> None:
    """Rank 0's batches, the validation pass to their ``IndexError``, the worlds."""
    assert torch.equal(cast(Tensor, loader["tokens"]), torch.tensor([1, 2, 3]))
    train = cast(dict[str, Tensor], loader["train/1/0"])
    assert train["sizes"].tolist() == [2] * 8
    assert torch.equal(train["input_ids"], _ROWS[:, :-1])
    assert torch.equal(train["labels"], _ROWS[:, 1:])
    assert cast(dict[str, Tensor], loader["val/1/0"])["sizes"].tolist() == [2, 2]
    again = cast(dict[str, Tensor], loader["val/1/0/again"])
    assert again["sizes"].tolist() == [2, 2]
    assert torch.equal(again["labels"], _ROWS[:4, 1:])
    for world, ranks in recpre_reference.WORLDS:
        for rank in ranks:
            for split in ("train", "val"):
                record = cast(dict[str, Tensor], loader[f"{split}/{world}/{rank}"])
                assert record["input_ids"][0, 0] == (rank + world) % 7
                sizes = [2] * (
                    recpre_reference.SHARD_BATCHES if split == "train" else 2
                )
                assert record["sizes"].tolist() == sizes
    torch.manual_seed(0)
    for _ in range(3):
        torch.empty((), dtype=torch.int64).random_()
    assert torch.equal(cast(Tensor, loader["rng_iter"]), torch.get_rng_state())


def _check_schedule_and_sampler(measured: dict[str, object]) -> None:
    """Their ``get_lr`` over a 4,096-rank run, and the sampler per step."""
    schedule = cast(dict[str, Tensor], measured["schedule"])
    assert int(schedule["max_steps"]) == 3
    assert schedule["lr"].tolist() == [0.5 * s / 3 for s in range(5)]
    sampler = cast(dict[str, Tensor], measured["sampler"])
    assert sampler["n"].tolist() == [1, 0, 1, 0]
    assert sampler["k"].tolist() == [1, 1, 1, 1]
    assert sampler["eval"].tolist() == [3, 0]


def _check_model(measured: dict[str, object]) -> None:
    """Check the seeded init, its draws and groups, and the forward pair."""
    init = cast(dict[str, object], measured["init"])
    assert sorted(init) == ["draws", "groups", "rng", "sites", "state"]
    assert sum(cast(dict[str, int], init["sites"]).values()) == 2
    torch.manual_seed(5)
    nn.Embedding(7, 3)
    nn.Linear(3, 7, bias=False)
    assert torch.equal(cast(Tensor, init["rng"]), torch.get_rng_state())
    torch.manual_seed(5)
    table = nn.Embedding(7, 3).weight
    state = cast(dict[str, Tensor], init["state"])
    assert torch.equal(state["wte.weight"], table)
    assert init["groups"] == [["norm.weight"], ["wte.weight"]]
    assert [d[0] for d in cast(list[tuple[str]], init["draws"])] == [
        "normal_",
        "uniform_",
    ]
    forward = cast(dict[str, Tensor], measured["forward"])
    media, label = _ROWS[:2, :-1], _ROWS[:2, 1:]
    assert torch.equal(forward["input_ids"], media)
    assert torch.equal(forward["labels"], label)
    torch.manual_seed(5)
    embed, head = nn.Embedding(7, 3), nn.Linear(3, 7, bias=False)
    with torch.no_grad():
        # The fake adds its depths: step 1 draws n = 1, k = 1; eval runs [3, 0].
        torch.manual_seed(1)
        torch.rand((1,))
        classes = torch.arange(7)
        logits = head(embed(media)) + torch.randn(7) + (1 + 10 * 1) * classes
        loss = functional.cross_entropy(logits.flatten(0, 1), label.flatten())
        torch.manual_seed(2)
        evaluated = head(embed(media)) + torch.randn(7) + (3 + 10 * 0) * classes
    assert torch.equal(forward["loss"], loss)
    assert torch.equal(forward["logits"], evaluated)


def _check_updates(measured: dict[str, object]) -> None:
    """Their steps through ``train_step``: per step state, and validate after."""
    updates = cast(dict[str, object], measured["updates"])
    steps = cast(list[dict[str, object]], updates["steps"])
    assert len(steps) == 3
    fields = ["grad_norm", "group_lr", "k", "loss", "lr", "moments", "n", "state"]
    assert all(sorted(s) == fields for s in steps)
    assert [cast(Tensor, s["k"]).tolist() for s in steps] == [[1], [1], [1]]
    assert all(cast(Tensor, s["loss"]).shape == () for s in steps)
    assert all(cast(Tensor, s["grad_norm"]).shape == () for s in steps)
    assert [cast(Tensor, s["lr"]).item() for s in steps] == [
        0.5 * step / (4 * 4_096 * 3 // (PARITY["micro_batch_size"] * 4))
        for step in (1, 2, 3)
    ]
    assert [cast(Tensor, s["n"]).tolist() for s in steps] == [[1], [0], [1]]
    assert all(cast(Tensor, s["group_lr"]).shape == (2,) for s in steps)
    moments = cast(dict[str, Tensor], steps[-1]["moments"])
    assert sorted(moments) == [
        f"{name}[{key}]"
        for name in ("norm.weight", "wte.weight")
        for key in ("exp_avg", "exp_avg_sq", "step")
    ]
    assert int(moments["wte.weight[step]"]) == 3
    assert sorted(cast(dict[str, Tensor], steps[0]["state"])) == [
        "norm.weight",
        "wte.weight",
    ]
    sites = cast(dict[str, int], updates["sites"])
    assert sum(sites.values()) == len(cast(list[object], updates["draws"]))
    evaluation = cast(dict[str, object], measured["eval"])
    assert sorted(cast(dict[str, Tensor], evaluation["metrics"])) == ["val_loss"]
    assert cast(Tensor, evaluation["rng"]).dtype == torch.uint8


def test_their_settings_read_the_launch_config_at_parity_sizes(clone: Path) -> None:
    their = recpre_reference.Recpre(clone)
    (clone / "tok").mkdir()
    cfg = their.settings(clone / "data", clone / "tok", world=9)
    fields = vars(cfg)
    assert (fields["world"], fields["nodes"]) == (9, 1)
    assert fields["micro_batch_size"] == PARITY["micro_batch_size"]
    assert fields["world_batch_size"] == PARITY["micro_batch_size"] * 9
    assert fields["tokenizer_path"] == str(clone / "tok")
    assert vars(cast(object, fields["fabric"])) == {"optim_sharding": True}
    sections = cast(dict[str, list[object]], fields["data_config"])
    assert [vars(e)["data_dir"] for e in sections["train_data"]] == [
        str(clone / "data" / "train"),
    ]
    assert [vars(e)["data_dir"] for e in sections["val_data"]] == [
        str(clone / "data" / "validation"),
    ]
    assert fields["model_overwrite"] == {
        "attn_impl": "sdpa",
        "n_embd": PARITY["n_embd"],
        "num_attention_heads": PARITY["num_attention_heads"],
        "num_key_value_heads": PARITY["num_attention_heads"],
        "intermediate_size": PARITY["intermediate_size"],
    }


def test_the_shims_stand_in_without_changing_torch_s_functions(
    clone: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A package of the same name later on the path must not shadow the clone.
    decoy = tmp_path / "decoy" / "recpre"
    decoy.mkdir(parents=True)
    (decoy / "__init__.py").write_text("raise ImportError('not the clone')\n")
    sys.path.insert(0, str(decoy.parent))
    codecache = importlib.import_module("torch._inductor.codecache")
    monkeypatch.delattr(codecache, "_reload_python_module_in_subproc", raising=False)
    count = cast(object, torch.cuda.__dict__["_device_count_nvml"])
    recpre_reference.Recpre(clone)
    assert torch.cuda.__dict__["_device_count_nvml"] is count
    patch = sys.modules["recpre.checkpoint_patch"]
    assert patch.__name__ == "recpre.checkpoint_patch"
    checkpoint = sys.modules["torch.utils.checkpoint"]
    assert (
        patch.__dict__["_checkpoint_without_reentrant_generator"]
        is checkpoint.__dict__["_checkpoint_without_reentrant_generator"]
    )
    with pytest.raises(
        RuntimeError,
        match=r"^Their inductor cache retry is disabled; this never runs\.$",
    ):
        codecache.__dict__["_reload_python_module_in_subproc"]()
    # Torch's own helper, where it exists, is left in place.
    monkeypatch.setattr(
        codecache,
        "_reload_python_module_in_subproc",
        len,
        raising=False,
    )
    recpre_reference.Recpre(clone)
    assert codecache.__dict__["_reload_python_module_in_subproc"] is len
    assert recpre_reference._one() == 1


def test_the_cpu_fabric_prints_on_rank_zero_and_reduces_to_itself(
    clone: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    their = recpre_reference.Recpre(clone)
    zero = their.fabric(rank=0, world=2)
    one = their.fabric(rank=1, world=3)
    assert type(zero).__name__ == "CpuFabric"
    assert isinstance(
        zero,
        cast(type, sys.modules["recpre.utils"].__dict__["SimpleFabric"]),
    )
    printed: list[tuple[object, bool]] = []

    def record(msg: object, *, flush: bool) -> None:
        printed.append((msg, flush))

    monkeypatch.setattr(recpre_reference, "print", record, raising=False)
    for name, fabric in (("zero", zero), ("one", one)):
        cast(recpre_reference.CpuFabric, fabric).print(name)
    assert printed == [("zero", True)]
    data = torch.ones(2)
    assert (
        cast(recpre_reference.CpuFabric, zero).all_reduce(data, reduce_op="sum") is data
    )
    assert zero.device == torch.device("cpu")
    assert torch.get_default_dtype() == torch.float32
    state = dict(cast(dict[str, object], vars(one)))
    del state["local_device"]
    assert state == {
        "precision": "bf16-mixed",
        "rank": 1,
        "_loggers": [],
        "dtype": torch.float32,
        "global_rank_for_creating_dataloader": 1,
        "world_size": 3,
        "local_devices": 3,
        "local_rank": 1,
        "strategy_name": "SimpleDDP",
        "use_dumb_allreduce": True,
        "no_sync": False,
    }


def test_the_draw_log_skips_attention_without_dropout() -> None:
    q = torch.ones(2, 3, 5, 4)
    torch.manual_seed(0)
    expected = torch.empty(3).uniform_()
    torch.manual_seed(0)
    with DrawLog() as log:
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        drawn = torch.empty(3).uniform_()
        torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q, q, q, 0.0, True)
    assert torch.equal(drawn, expected)
    assert log.draws == [("uniform_", (3,))]
    with DrawLog() as dropping:
        torch.nn.functional.scaled_dot_product_attention(q, q, q, dropout_p=0.5)
    assert len(dropping.draws) == 1
    flash = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
    # Dispatch drops a default rate; a set one is logged before the kernel refuses it.
    with DrawLog() as defaults:
        flash(q, q, q)
        with pytest.raises(RuntimeError, match="dropout"):
            flash(q, q, q, 0.5)
    assert defaults.draws == [
        ("_scaled_dot_product_flash_attention_for_cpu", (2, 3, 5, 4)),
    ]
    assert {site.split(":")[0] for site in log.sites} <= _CALLERS, log.sites


class _Code:
    def __init__(self, filename: str) -> None:
        self.co_filename = filename


class _Frame:
    def __init__(self, filename: str) -> None:
        self.f_code = _Code(filename)


def test_a_draw_is_sited_at_its_innermost_caller_outside_torch_and_the_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_dir = Path(torch.__file__).parent
    stack = [
        (_Frame(recpre_reference.__file__), 1),
        (_Frame(str(torch_dir / "nn" / "init.py")), 2),
        (_Frame(str(Path("/theirs/model.py"))), 3),
        (_Frame(str(Path("/theirs/train.py"))), 4),
    ]

    def walk_stack(start: types.FrameType) -> list[tuple[_Frame, int]]:
        # Its own frame, not where ``walk_stack(None)`` starts on 3.12.
        assert start.f_code.co_filename == recpre_reference.__file__
        return stack

    monkeypatch.setattr(traceback, "walk_stack", walk_stack)
    assert recpre_reference._call_site() == "model.py:3"


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
