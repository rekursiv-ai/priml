"""Run seal-rg/recurrent-pretraining's own code and save what the parity proofs compare.

The reference is https://github.com/seal-rg/recurrent-pretraining at commit
1ea7220ec7eb42d13e89db0663df254d0bcdc28e (Apache-2.0). This module runs under
the reference's own interpreter, an isolated environment beside the clone with
the clone on ``PYTHONPATH``; ``recpre_parity.py`` starts it and compares what it
saves. It imports torch, jsonargparse, and their ``recpre`` and ``train``,
never ``loop``, so the reference runs as its authors' code runs. The parity
script imports :class:`DrawLog` and the size constants below; no priml library
module and no golden imports this file.

What runs is their ``train.py`` functions (``create_dataloaders``,
``train_step``, ``validate``, ``get_lr``), their ``RecurrentGPT``, their
``ELLISAdam`` and parameter groups, and their ``ParquetStreamPure`` and
``generic_collate_fn``, configured from their
``launch_configs/frontier_nebel_512_nodes.yaml`` with only the sizes below
changed. Four things are supplied around them, each because their code cannot
run on this host otherwise; none changes an operation they perform:

- ``recpre/checkpoint_patch.py`` copies a torch 2.5 internal that torch 2.15
  no longer has (``_NoopSaveInputs``); its docstring says it patches a bug "in
  Pytorch 2.5 and lower". It is replaced by torch's own generator, so their
  ``config_dynamic`` reassigns torch's function to itself.
- ``torch._inductor.codecache._reload_python_module_in_subproc``, which
  ``recpre/utils.py`` imports for an inductor-cache retry that
  ``RETRY_CACHE_INDUCTOR = False`` never installs, is given a stand-in that
  raises if called.
- ``train.py`` refuses to import without a GPU (``_device_count_nvml``); the
  count is reported as one.
- ``SimpleFabric`` builds an NCCL group on a GPU. :class:`CpuFabric` is their
  class with a CPU constructor; its ``backward`` and ``clip_gradients`` are
  theirs and run over a one-process gloo group, and ``all_reduce`` of one
  process is the identity.

Two deviations follow their configuration, not this host: ``attn_impl`` is
``sdpa`` (their ``tridao`` is a ROCm FlashAttention build), and the optimizer is
built unsharded (their ``SimpleZeroRedundancyOptimizer`` asserts more than one
local device; it partitions parameter groups across ranks, and each parameter's
update is ELLISAdam's either way). ``train.py``'s ``startup`` passes
``tokenizer=`` to ``construct_model``, which ``RecurrentGPT`` does not accept,
so the model is constructed with the arguments it does accept.

Run-hook (``recpre_parity.py`` runs it)::

    <venv>/bin/python -P recpre_reference.py <clone> <data> <tokenizer> <out>
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from importlib import machinery
from pathlib import Path
from typing import Final, Protocol, TypedDict, cast, override
from unittest import mock

import contextlib
import importlib
import inspect
import math
import os
import sys
import tempfile
import traceback
import types

from torch import Tensor, nn
from torch._ops import OpOverload
from torch.utils._python_dispatch import TorchDispatchMode

import torch
import torch.distributed as dist


LAUNCH_CONFIG: Final = "launch_configs/frontier_nebel_512_nodes.yaml"
"""The paper's run: ``nebel-raven-3.5b`` on 512 Frontier nodes."""

TRAIN_MODULE: Final = "recpre_reference_train"
"""The module name their ``train.py`` is loaded under."""


class Sizes(TypedDict):
    """The model widths and batch the parity runs at; every other value is theirs."""

    n_embd: int
    num_attention_heads: int
    intermediate_size: int
    micro_batch_size: int


PARITY: Final[Sizes] = {
    "n_embd": 12,
    "num_attention_heads": 2,
    "intermediate_size": 20,
    "micro_batch_size": 2,
}
"""Their recipe at a width a CPU trains in seconds; heads of 6 channels."""

UPDATES: Final = 6
"""Training steps compared; their first skips the optimizer, so five update."""

TRAIN_BATCHES: Final = 2_051
"""Training batches recorded: 4,102 rows, past the first 4,096-row group."""

SHARD_BATCHES: Final = 3
"""Batches recorded for each rank of each sharded world."""

WORLDS: Final = ((2, (0, 1)), (9, (0, 1)))
"""Sharded worlds and the ranks recorded; two files are staged, so ranks 0-1."""

SAMPLED_STEPS: Final = 4_000
"""Steps of their recurrence sampler recorded."""

EXP000_WORLD: Final = 4_096
"""Ranks of their run; ``max_steps`` follows from it."""


def dump(clone: Path, data: Path, tokenizer: Path, out: Path) -> None:
    """Run every reference measurement and save each to ``out``.

    Args:
      clone: The pinned checkout.
      data: Directory holding ``train/`` and ``validation/`` shards.
      tokenizer: Directory holding the huginn-0125 tokenizer files.
      out: Existing directory receiving ``loader.pt``, ``init.pt``,
        ``forward.pt``, ``updates.pt``, ``eval.pt``, ``schedule.pt``,
        ``sampler.pt``.

    """
    torch.set_num_threads(1)
    their = Recpre(clone)
    cfg = their.settings(data, tokenizer, world=1)
    tok = their.tokenizer(tokenizer)
    torch.save(their.loaders(data, tokenizer, tok), out / "loader.pt")
    torch.save(their.schedule(cfg), out / "schedule.pt")
    torch.save(their.sampler(cfg), out / "sampler.pt")
    train_loader, val_loader = their.dataloaders(cfg, tok, rank=0, world=1)
    _gloo()
    try:
        fabric = their.fabric(rank=0, world=1)
        log = DrawLog()
        with log:
            fabric.seed_everything(cfg.seed)
            model = their.model(cfg, tok)
        init = {
            "state": _state(model),
            "groups": their.group_names(model, cfg),
            "draws": log.draws,
            "sites": dict(log.sites),
            "rng": torch.get_rng_state(),
        }
        torch.save(init, out / "init.pt")
        # A loader of its own: theirs is stateful, and a batch read here would
        # be missing from the updates' stream.
        first, _ = their.dataloaders(cfg, tok, rank=0, world=1)
        torch.save(their.forward(model, first, cfg), out / "forward.pt")
        updates, evaluation = their.train(
            fabric,
            model,
            cfg=cfg,
            tok=tok,
            train_loader=train_loader,
            val_loader=val_loader,
        )
        torch.save(updates, out / "updates.pt")
        torch.save(evaluation, out / "eval.pt")
    finally:
        dist.destroy_process_group()


class DrawLog(TorchDispatchMode):
    """Run every op natively; log each one that draws, with its call site.

    An op tagged random whose dropout rate is zero (attention without dropout)
    draws nothing, and is not logged: under ``no_grad`` their attention reaches
    dispatch as its CPU kernel, under ``inference_mode`` as the composite op,
    and neither touches a generator.
    """

    def __init__(self) -> None:
        super().__init__()
        self.draws: list[tuple[str, tuple[int, ...]]] = []
        """Each random op and the shape of its first tensor argument."""
        self.sites: Counter[str] = Counter()
        """Random ops per call site, ``file:line`` of the first frame outside torch."""

    @override
    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        del types
        kwargs = kwargs or {}
        op = cast(OpOverload, func)
        if torch.Tag.nondeterministic_seeded in op.tags and not _idle(op, args):
            first = args[0] if args else None
            shape = tuple(first.shape) if isinstance(first, Tensor) else ()
            self.draws.append((str(func).split(".")[1], shape))
            self.sites[_call_site()] += 1
        return func(*args, **kwargs)


class _Settings(Protocol):
    seed: int
    eval_iters: int
    max_steps: int | None
    max_tokens: int
    micro_batch_size: int
    block_size: int
    loader_block_size: int
    no_weight_decay_for_bias_and_norm_params: bool
    optimizer: str
    optim_config: dict[str, object]
    gradient_checkpointing: bool
    z_regularization: float
    label_smoothing: float
    partial_depth_eval: list[int]
    model_config: _ModelConfig


class _ModelConfig(Protocol):
    mean_recurrence: int
    mup_model_scaling_factor: int

    def construct_model(self, **kwargs: object) -> nn.Module: ...


class _Tokenizer(Protocol):
    bos_id: int
    eos_id: int
    pad_id: int
    processor: object


class _Fabric(Protocol):
    device: torch.device

    def seed_everything(self, seed: int) -> int: ...

    def setup(self, model: nn.Module, compile: bool = False) -> nn.Module: ...


type _Batch = tuple[Tensor, Tensor, list[object]]


class _Loader(Protocol):
    def __iter__(self) -> Iterator[_Batch]: ...


class Recpre:
    """Their modules, imported from the clone with the shims the module doc names."""

    def __init__(self, clone: Path) -> None:
        _install_shims()
        sys.path.insert(0, str(clone))
        self.clone = clone
        self.settings_module = importlib.import_module("recpre.settings")
        self.optim = importlib.import_module("recpre.optim")
        self.get_param_groups = cast(
            Callable[..., list[dict[str, object]]],
            self.optim.get_param_groups,
        )
        """Their ``get_param_groups``: each group's parameters and settings."""
        self.utils = importlib.import_module("recpre.utils")
        self.tokenizer_module = importlib.import_module("recpre.tokenizer")
        # Their script is loaded from its path under a name of its own: a bare
        # ``train`` is any module of that name already imported, not theirs.
        loader = machinery.SourceFileLoader(TRAIN_MODULE, str(clone / "train.py"))
        self.train_module = types.ModuleType(TRAIN_MODULE)
        self.train_module.__file__ = loader.path
        sys.modules[TRAIN_MODULE] = self.train_module
        # Only for the import: torch's ``is_available`` reads the same count, and
        # reporting a GPU afterwards would make their loaders pin memory.
        with mock.patch.object(torch.cuda, "_device_count_nvml", _one):
            loader.exec_module(self.train_module)

    def settings(self, data: Path, tokenizer: Path, *, world: int) -> _Settings:
        """Return their ``CLISettings`` from the launch config, at :data:`PARITY` sizes.

        Args:
          data: Directory holding ``train/`` and ``validation/``.
          tokenizer: The tokenizer directory.
          world: Ranks the settings describe (``SLURM_NTASKS_PER_NODE``).

        Returns:
          cfg: Their settings object.

        """
        # jsonargparse's loader, as ``main`` reads the file: plain YAML 1.1 reads
        # ``lr: 4e-5`` as a string.
        load = cast(
            Callable[[str], dict[str, object]],
            importlib.import_module("jsonargparse._loaders_dumpers").yaml_load,
        )
        raw = load((self.clone / LAUNCH_CONFIG).read_text())
        entry = cast(Callable[..., object], self.settings_module.DataEntry)
        sections = cast(dict[str, list[dict[str, object]]], raw["data_config"])
        directories = {"train_data": data / "train", "val_data": data / "validation"}
        raw["data_config"] = {
            key: [
                entry(**(spec | {"data_dir": str(directories[key])})) for spec in specs
            ]
            for key, specs in sections.items()
        }
        # Jsonargparse, which ``main`` parses the file with, builds this section's
        # dataclass from its keys over the class defaults.
        fabric = cast(Callable[..., object], self.settings_module.FabricConfig)
        raw["fabric"] = fabric(**cast(dict[str, object], raw["fabric"]))
        overwrite = cast(dict[str, object], raw["model_overwrite"])
        overwrite |= {
            "attn_impl": "sdpa",
            "n_embd": PARITY["n_embd"],
            "num_attention_heads": PARITY["num_attention_heads"],
            "num_key_value_heads": PARITY["num_attention_heads"],
            "intermediate_size": PARITY["intermediate_size"],
        }
        raw["micro_batch_size"] = PARITY["micro_batch_size"]
        raw["world_batch_size"] = PARITY["micro_batch_size"] * world
        raw["out_dir"] = tempfile.mkdtemp(prefix="recpre-reference-")
        raw["tokenizer_path"] = str(tokenizer)
        os.environ["SLURM_NTASKS_PER_NODE"] = str(world)
        os.environ["SLURM_JOB_NUM_NODES"] = "1"
        build = cast(Callable[..., _Settings], self.settings_module.CLISettings)
        return build(**raw)

    def tokenizer(self, path: Path) -> _Tokenizer:
        """Their ``Tokenizer``; its pad id is set, so ``startup``'s fallback is idle."""
        build = cast(Callable[[Path], _Tokenizer], self.tokenizer_module.Tokenizer)
        return build(path)

    def fabric(self, *, rank: int, world: int) -> _Fabric:
        """Their ``SimpleFabric`` on the CPU at ``rank`` of ``world``."""
        theirs = cast(type, self.utils.SimpleFabric)
        cls = types.new_class("CpuFabric", (CpuFabric, theirs))  # ty: ignore[unsupported-dynamic-base] -- Their class exists only at runtime, imported from the clone; ty accepts only a class literal as a base.
        return cast(_Fabric, cls(rank=rank, world=world))

    def dataloaders(
        self,
        cfg: _Settings,
        tok: _Tokenizer,
        *,
        rank: int,
        world: int,
    ) -> tuple[_Loader, _Loader]:
        """Their ``create_dataloaders`` for one rank, seeded as ``startup`` seeds it.

        Args:
          cfg: Their settings.
          tok: Their tokenizer.
          rank: The rank whose shard is read.
          world: Ranks in all.

        Returns:
          train: The training loader.
          val: The validation loader.

        """
        create = cast(
            Callable[..., tuple[_Loader, _Loader, object]],
            self.train_module.create_dataloaders,
        )
        train, val, _ = create(
            batch_size=cfg.micro_batch_size,
            block_size=cfg.loader_block_size,
            fabric=self.fabric(rank=rank, world=world),
            seed=cfg.seed + rank,
            cfg=cfg,
            tokenizer=tok,
        )
        return train, val

    def loaders(
        self,
        data: Path,
        tokenizer: Path,
        tok: _Tokenizer,
    ) -> dict[str, object]:
        """Record their batches: one rank's long stream, and each sharded world.

        Args:
          data: The shard directory.
          tokenizer: The tokenizer directory.
          tok: Their tokenizer.

        Returns:
          record: ``tokens`` (bos, eos, pad), and per ``split/world/rank`` the
            concatenated ``input_ids``, ``labels``, and batch ``sizes``; and
            ``rng_iter``, torch's generator after one train and one val
            ``iter``.

        """
        record: dict[str, object] = {
            "tokens": torch.tensor([tok.bos_id, tok.eos_id, tok.pad_id]),
        }
        cfg = self.settings(data, tokenizer, world=1)
        train, val = self.dataloaders(cfg, tok, rank=0, world=1)
        torch.manual_seed(0)
        record["train/1/0"] = _batches(iter(train), TRAIN_BATCHES)
        record["val/1/0"] = _batches(iter(val), math.inf)
        record["val/1/0/again"] = _batches(iter(val), SHARD_BATCHES)
        record["rng_iter"] = torch.get_rng_state()
        for world, ranks in WORLDS:
            cfg = self.settings(data, tokenizer, world=world)
            for rank in ranks:
                train, val = self.dataloaders(cfg, tok, rank=rank, world=world)
                for split, loader in (("train", train), ("val", val)):
                    record[f"{split}/{world}/{rank}"] = _batches(
                        iter(loader),
                        SHARD_BATCHES,
                    )
        return record

    def schedule(self, cfg: _Settings) -> dict[str, Tensor]:
        """Their ``get_lr`` at every step of their 4,096-rank run, and one past.

        Args:
          cfg: Their settings; only the token budget and row length are read.

        Returns:
          record: ``max_steps`` as ``startup`` derives it at 4,096 ranks of one
            4,096-token row, and ``lr`` at steps ``0..max_steps + 1`` (float64).

        """
        # As ``startup``: max_tokens // world_size // (micro_batch * block_size).
        max_steps = cfg.max_tokens // EXP000_WORLD // (1 * cfg.block_size)
        get_lr = cast(Callable[..., float], self.train_module.get_lr)
        rates = [
            get_lr(step=step, max_steps=max_steps, cfg=cfg)
            for step in range(max_steps + 2)
        ]
        return {
            "max_steps": torch.tensor(max_steps),
            "lr": torch.tensor(rates, dtype=torch.float64),
        }

    def sampler(self, cfg: _Settings) -> dict[str, Tensor]:
        """Their recurrence sampler at steps ``1..SAMPLED_STEPS``, and in eval mode.

        The sampler reads only the config and the step, and draws on
        generators of its own; the model it lives on is built and discarded.

        Args:
          cfg: Their settings.

        Returns:
          record: ``n`` and ``k`` per step in training, and ``eval`` in eval mode.

        """
        objective = {"ignore_index": -1, "z_regularization": 0.0}
        model = cfg.model_config.construct_model(objective=objective)
        recurrent = cast(_Recurrent, model)
        pairs: list[tuple[Tensor, Tensor]] = []
        for step in range(1, SAMPLED_STEPS + 1):
            recurrent.step = step
            pairs.append(recurrent.randomized_iteration_sampler())
        model.eval()
        n, k = recurrent.randomized_iteration_sampler()
        return {
            "n": torch.stack([n.reshape(()) for n, _ in pairs]),
            "k": torch.stack([k.reshape(()) for _, k in pairs]),
            "eval": torch.stack([n.reshape(()), k.reshape(())]),
        }

    def model(self, cfg: _Settings, tok: _Tokenizer) -> nn.Module:
        """Their ``RecurrentGPT`` as ``startup`` builds it, minus ``tokenizer=``.

        Args:
          cfg: Their settings.
          tok: Their tokenizer, whose pad id the loss ignores.

        Returns:
          model: Their model, initialized from torch's generator.

        """
        objective = {
            "op": cast(object, self.utils.chunked_cross_entropy),
            "label_smoothing": cfg.label_smoothing,
            "ignore_index": tok.pad_id,
            "z_regularization": cfg.z_regularization,
        }
        return cfg.model_config.construct_model(
            objective=objective,
            gradient_checkpointing=cfg.gradient_checkpointing,
        )

    def group_names(self, model: nn.Module, cfg: _Settings) -> list[list[str]]:
        """Their parameter groups, as names in order.

        Args:
          model: Their model.
          cfg: Their settings.

        Returns:
          groups: Each group's parameter names.

        """
        names = {id(p): n for n, p in model.named_parameters()}
        groups = self.get_param_groups(
            model.named_parameters(),
            cfg.no_weight_decay_for_bias_and_norm_params,
        )
        return [[names[id(p)] for p in cast(list[Tensor], g["params"])] for g in groups]

    def forward(
        self,
        model: nn.Module,
        loader: _Loader,
        cfg: _Settings,
    ) -> dict[str, Tensor]:
        """Their forward on the first training batch: train loss, then eval logits.

        Torch's generator is saved and restored around it, so the updates that
        follow draw as their run draws.

        Args:
          model: Their model, as initialized.
          loader: A fresh training loader, read once.
          cfg: Their settings.

        Returns:
          record: ``input_ids``, ``labels``, the train ``loss`` at step 1, and
            the eval ``logits`` at mean depth.

        """
        state = torch.get_rng_state()
        input_ids, labels, _ = next(iter(loader))
        recurrent = cast(_Recurrent, model)
        recurrent.step = 1
        model.train()
        torch.manual_seed(1)
        outputs = cast(dict[str, Tensor], model(input_ids, labels=labels))
        model.eval()
        torch.manual_seed(2)
        with torch.no_grad():
            logits = cast(
                dict[str, Tensor],
                model(
                    input_ids,
                    return_logits=True,
                    num_steps_pair=torch.as_tensor(
                        [cfg.model_config.mean_recurrence, 0],
                    ),
                ),
            )["logits"]
        model.train()
        recurrent.step = 0
        torch.set_rng_state(state)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "loss": outputs["loss"].detach(),
            "logits": logits,
        }

    def train(
        self,
        fabric: _Fabric,
        model: nn.Module,
        *,
        cfg: _Settings,
        tok: _Tokenizer,
        train_loader: _Loader,
        val_loader: _Loader,
    ) -> tuple[dict[str, object], dict[str, object]]:
        """Their ``startup`` tail and ``train`` loop body: steps, validate, one more step.

        Args:
          fabric: Their fabric on the CPU.
          model: Their model, as initialized.
          cfg: Their settings.
          tok: Their tokenizer.
          train_loader: The training loader.
          val_loader: The validation loader.

        Returns:
          updates: Per step, its ``loss``, ``lr``, ``grad_norm``,
            the recurrence ``n``/``k`` drawn, the weights and optimizer state
            after it; and the random ``draws`` and their ``sites``.
          evaluation: Their ``validate``'s metrics after :data:`UPDATES`
            steps, and torch's generator after it.

        """
        wrapped = fabric.setup(model, compile=False)
        if cfg.max_steps is None:
            cfg.max_steps = (
                cfg.max_tokens // 1 // (cfg.micro_batch_size * cfg.block_size)
            )
        groups = self.get_param_groups(
            wrapped.named_parameters(),
            cfg.no_weight_decay_for_bias_and_norm_params,
            weight_lr_scale=1 / cfg.model_config.mup_model_scaling_factor,
        )
        build = cast(
            Callable[..., Callable[..., torch.optim.Optimizer]],
            self.optim.get_optimizer,
        )
        optimizer = build(cfg.optimizer, wrapped, False, allow_fusion=True)(
            groups,
            **cfg.optim_config,
        )
        # ``train_step`` writes into this dict and never replaces it; their
        # ``log_step``, which does, is not run here.
        metrics: dict[str, object] = {
            "lr": 0.0,
            "grad_norm": 0.0,
            "current_batch_size": 0,
        }
        state: dict[str, object] = {
            "model": wrapped,
            "optimizer": optimizer,
            "tokenizer": tok,
            "data_scheduler": None,
            "microbatch_step": 0,
            "optimizer_step": 0,
            "is_accumulating": False,
            "metrics": metrics,
            "should_exit_training": False,
        }
        running = cast(
            Callable[..., object],
            importlib.import_module("torchmetrics.aggregation").RunningMean,
        )
        running_loss, running_ppl = running(window=4), running(window=4)
        train_step = cast(Callable[..., None], self.train_module.train_step)
        validate = cast(Callable[..., dict[str, Tensor]], self.train_module.validate)
        recurrent = cast(_Recurrent, model)
        sampled: list[tuple[Tensor, Tensor]] = []
        sampler = recurrent.randomized_iteration_sampler

        def recording() -> tuple[Tensor, Tensor]:
            pair = sampler()
            sampled.append(pair)
            return pair

        model.__dict__["randomized_iteration_sampler"] = recording
        log = DrawLog()
        steps: list[dict[str, object]] = []
        evaluation: dict[str, object] = {}
        with log:
            batches = iter(train_loader)
            for index in range(UPDATES + 1):
                input_ids, labels, _ = next(batches)
                train_step(
                    input_ids,
                    labels,
                    fabric,
                    state,
                    running_loss,
                    running_ppl,
                    cfg,
                )
                steps.append(_step_record(model, optimizer, metrics, sampled[-1]))
                if index == UPDATES - 1:
                    evaluation["metrics"] = validate(
                        fabric,
                        wrapped,
                        val_loader,
                        tok,
                        cfg,
                    )
                    evaluation["rng"] = torch.get_rng_state()
        return (
            {"steps": steps, "draws": log.draws, "sites": dict(log.sites)},
            evaluation,
        )


class CpuFabric:
    """Their ``SimpleFabric`` constructed on the CPU, at a given rank of a world."""

    def __init__(self, *, rank: int, world: int) -> None:
        self.precision = "bf16-mixed"
        self.rank = rank
        self.local_device = torch.device("cpu")
        self._loggers: list[object] = []
        # As theirs for bf16-mixed: float32 parameters, bf16 autocast on CUDA.
        self.dtype = torch.float32
        torch.set_default_dtype(self.dtype)
        self.global_rank_for_creating_dataloader = rank
        self.world_size = world
        self.local_devices = world
        self.local_rank = rank
        self.strategy_name = "SimpleDDP"
        self.use_dumb_allreduce = True
        self.no_sync = False

    def print(self, msg: object, ranks: tuple[int, ...] = (0,)) -> None:
        """Print on rank 0, without a process group."""
        if self.rank in ranks:
            print(msg, flush=True)

    def all_reduce(self, data: Tensor, **op: object) -> Tensor:
        """Reduce over one process by any ``reduce_op``: the identity, as one rank's is."""
        del op
        return data


def _install_shims() -> None:
    """Install the three stand-ins the module doc names, before their imports."""
    codecache = importlib.import_module("torch._inductor.codecache")
    if not hasattr(codecache, "_reload_python_module_in_subproc"):
        codecache.__dict__["_reload_python_module_in_subproc"] = _never
    checkpoint = importlib.import_module("torch.utils.checkpoint")
    patch = types.ModuleType("recpre.checkpoint_patch")
    patch.__dict__["_checkpoint_without_reentrant_generator"] = checkpoint.__dict__[
        "_checkpoint_without_reentrant_generator"
    ]
    sys.modules["recpre.checkpoint_patch"] = patch


def _never(*args: object, **kwargs: object) -> None:
    """Stand in for an inductor helper their disabled cache retry would call."""
    del args, kwargs
    raise RuntimeError("Their inductor cache retry is disabled; this never runs.")


def _one() -> int:
    """Report one device to ``train.py``'s import-time health check."""
    return 1


def _gloo() -> None:
    """Start a one-process gloo group for their fabric's gradient all-reduce."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29517"
    dist.init_process_group("gloo", rank=0, world_size=1)


# Their stream does not stop at the end of its last file: it raises ``IndexError``
# naming the next file (``huggingface_dataset.py:207``). The batches before it are
# recorded either way.
def _batches(batches: Iterator[_Batch], limit: float) -> dict[str, Tensor]:
    """Concatenate up to ``limit`` batches' ids and labels, and record each size."""
    inputs: list[Tensor] = []
    labels: list[Tensor] = []
    with contextlib.suppress(StopIteration, IndexError):
        while len(inputs) < limit:
            x, y, _ = next(batches)
            inputs.append(x)
            labels.append(y)
    return {
        "input_ids": torch.cat(inputs),
        "labels": torch.cat(labels),
        "sizes": torch.tensor([len(x) for x in inputs]),
    }


def _step_record(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    metrics: dict[str, object],
    pair: tuple[Tensor, Tensor],
) -> dict[str, object]:
    """One step's loss, rate, norm, draws, weights, and optimizer state."""
    record: dict[str, object] = {
        "loss": cast(Tensor, metrics["mbs_loss"]).clone(),
        "lr": torch.tensor(cast(float, metrics["lr"]), dtype=torch.float64),
        "grad_norm": cast(Tensor, metrics["grad_norm"]).clone(),
        "n": pair[0].clone(),
        "k": pair[1].clone(),
        "state": _state(model),
    }
    names = {id(p): n for n, p in model.named_parameters()}
    moments: dict[str, Tensor] = {}
    for parameter, slots in cast(
        dict[Tensor, dict[str, Tensor]],
        optimizer.state,
    ).items():
        for key in ("exp_avg", "exp_avg_sq", "step"):
            moments[f"{names[id(parameter)]}[{key}]"] = slots[key].detach().clone()
    record["moments"] = moments
    record["group_lr"] = torch.stack(
        [cast(Tensor, g["lr"]).clone() for g in optimizer.param_groups],
    )
    return record


def _state(model: nn.Module) -> dict[str, Tensor]:
    """Every parameter, detached and copied, under its name."""
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def _call_site() -> str:
    """``file:line`` of the innermost caller outside torch and this file."""
    # Strings, not resolved Paths: this runs for every frame of every random op,
    # and a frame names its module by the path it was imported from.
    torch_root = torch.__file__.rpartition(os.sep)[0] + os.sep
    # Not ``walk_stack(None)``: on 3.12, the export's floor, it starts frames up.
    return next(
        f"{name.rpartition(os.sep)[2]}:{line}"
        for frame, line in traceback.walk_stack(inspect.currentframe())
        if (name := frame.f_code.co_filename) != __file__
        and not name.startswith(torch_root)
    )


class _Recurrent(Protocol):
    step: int
    training: bool

    def randomized_iteration_sampler(self) -> tuple[Tensor, Tensor]: ...


# Dispatch passes ``dropout_p`` positionally and drops it when it is the schema's
# default of zero.
def _idle(op: OpOverload, args: tuple[object, ...]) -> bool:
    """Whether a random-tagged op is told to drop nothing, so draws nothing."""
    names = [argument.name for argument in op._schema.arguments]  # noqa: SLF001 -- An op's schema is only reachable here.
    if "dropout_p" not in names:
        return False
    index = names.index("dropout_p")
    return index >= len(args) or args[index] == 0.0


if __name__ == "__main__":
    dump(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
