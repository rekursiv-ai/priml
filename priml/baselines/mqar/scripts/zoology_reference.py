"""Run HazyResearch/zoology's own code and save what the MQAR parity proofs compare.

The reference is https://github.com/HazyResearch/zoology at commit
1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb (Apache-2.0). This module runs
under the reference's own interpreter, an isolated environment beside the
clone with the clone on ``PYTHONPATH``; ``zoology_parity.py`` starts it and
compares what it saves. It imports torch, numpy, pandas, and zoology, never
``loop``, so the reference runs exactly as its authors' code runs. The parity
script imports the two dispatch modes below to run our side under the same
pins; no priml library module and no golden imports this file.

Their ``TokenEmbeddings`` builds its tables with ``device='cuda'`` hard-coded,
so their model cannot be built on a host without a GPU. :class:`CpuForCuda`
moves those factories to the CPU, and nothing else; :class:`PinnedDraws`
replaces every random fill with one fixed formula, so their initialization
ALGORITHM (which tensor is filled from which distribution, in which order) is
compared exactly, independent of the generator that would have drawn on a GPU.

Run-hook (``zoology_parity.py`` runs it)::

    <venv>/bin/python -P zoology_reference.py <clone> <out>
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final, Protocol, Self, TypedDict, cast, override

import importlib
import inspect
import sys
import traceback

from torch import Tensor, nn
from torch._ops import OpOverload
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

import torch


_THIS: Final[Path] = Path(__file__).resolve()

PAPER_RUN: Final = "attention-seqlen256-dmodel512-lr0.0001-kv16"
"""The ``run_id`` of exp000 in ``iclr24_zoology_figure2/configs.py``."""

FORWARD_ROWS: Final = 4
"""Rows of the first training batch whose logits are compared."""

UPDATES: Final = 5
"""Training updates compared, on the first training batches in order."""

STEP_SEED: Final = 100
"""Update ``i`` reseeds torch with ``STEP_SEED + i`` before its forward."""

FORWARD_SEED: Final = 7
"""Seed before the train-mode forward, so both sides draw one dropout mask."""

SCHEDULE_EPOCHS: Final = 65
"""Epochs of their cosine scheduler recorded: the 64 of the recipe and one past."""


class Tiny(TypedDict):
    """Sizes and rate of the integration run, named as their configs name them."""

    vocab_size: int
    input_seq_len: int
    num_kv_pairs: int
    train_examples: int
    test_examples: int
    batch_size: int
    d_model: int
    learning_rate: float
    max_epochs: int


TINY: Final[Tiny] = {
    "vocab_size": 20,
    "input_seq_len": 8,
    "num_kv_pairs": 2,
    "train_examples": 10,
    "test_examples": 6,
    "batch_size": 4,
    "d_model": 6,
    "learning_rate": 1e-2,
    "max_epochs": 3,
}
"""The integration run: exp000's recipe at a size whose whole ``fit`` runs in seconds."""

INTEGRATION_RUNS: Final = {"full": 0.99, "stopped": -1.0}
"""Each integration run's early-stopping threshold: never met in its three
epochs, and met by the first test."""

_PINNED: Final = frozenset({"normal_", "uniform_"})


class PinnedDraws(TorchDispatchMode):
    """Fill every ``normal_`` and ``uniform_`` from one formula; refuse other draws.

    Draw ``k`` of ``n`` elements fills ``u = ((offset + arange(n)) % 97) / 97``
    in float64, ``offset`` being the elements drawn before it, then maps it to
    ``mean + std * (u - 0.5)`` or ``low + (high - low) * u`` and rounds once
    into the tensor. Each draw is logged with its arguments and call site.
    """

    def __init__(self) -> None:
        super().__init__()
        self.offset = 0
        self.draws: list[tuple[str, tuple[int, ...], tuple[float, float]]] = []
        """Each draw: the op, the tensor's shape, and its two parameters."""
        self.sites: Counter[str] = Counter()
        """Draws per call site, ``file:line`` of the first frame outside torch."""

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
        name = _op_name(func)
        if name not in _PINNED:
            if _is_random(func):
                raise AssertionError(f"Unpinned random primitive: {func}.")
            return func(*args, **kwargs)
        tensor = args[0]
        assert isinstance(tensor, Tensor)
        first, second = _parameters(args)
        count = tensor.numel()
        u = (
            (torch.arange(count, dtype=torch.float64) + self.offset) % 97 / 97
        ).reshape(tensor.shape)
        self.offset += count
        value = (
            first + second * (u - 0.5)
            if name == "normal_"
            else first + (second - first) * u
        )
        self.draws.append((name, tuple(tensor.shape), (first, second)))
        self.sites[_call_site()] += 1
        with torch.no_grad():
            return tensor.copy_(value)


class DrawLog(TorchDispatchMode):
    """Run every op natively; log each random one with its call site."""

    def __init__(self) -> None:
        super().__init__()
        self.draws: list[tuple[str, tuple[int, ...]]] = []
        """Each random op and the shape of its first tensor argument."""
        self.sites: Counter[str] = Counter()
        """Random ops per call site."""

    @override
    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        del types
        if _is_random(func) and not _is_idle_dropout(func, args):
            first = args[0]
            shape = tuple(first.shape) if isinstance(first, Tensor) else ()
            self.draws.append((_op_name(func), shape))
            self.sites[_call_site()] += 1
        return func(*args, **(kwargs or {}))


class CpuForCuda(TorchFunctionMode):
    """Build on the CPU every tensor a factory is told to build on CUDA."""

    def __init__(self) -> None:
        super().__init__()
        self.moved = 0
        """Factory calls moved to the CPU."""

    @override
    def __torch_function__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        del types
        kwargs = dict(kwargs or {})
        device = kwargs.get("device")
        if (
            isinstance(device, (str, torch.device))
            and torch.device(device).type == "cuda"
        ):
            kwargs["device"] = "cpu"
            self.moved += 1
        return func(*args, **kwargs)


def dump(clone: Path, out: Path) -> None:
    """Run every reference measurement and save each to ``out``.

    Args:
      clone: The pinned zoology checkout.
      out: Existing directory receiving ``data.pt``, ``init.pt``, ``forward.pt``,
        ``updates.pt``, ``metric.pt``, ``schedule.pt``, ``variant.pt``,
        ``integration.pt``.

    """
    sys.path.insert(0, str(clone))
    zoo = _Zoology()
    config = zoo.paper_config()
    train, test = zoo.loaders(config)
    torch.save(_data_record(train, test), out / "data.pt")
    torch.save(zoo.variant(), out / "variant.pt")
    torch.save(zoo.pinned_init(config), out / "init.pt")
    with CpuForCuda():
        torch.manual_seed(config.seed)
        model = zoo.model(config)
        torch.save(_state(model), out / "seeded.pt")
        rows = train[0][0][:FORWARD_ROWS].clone()
        torch.save(_forward(model, rows), out / "forward.pt")
        torch.save(zoo.updates(config, model, train, test), out / "updates.pt")
    torch.save(zoo.metric(test), out / "metric.pt")
    torch.save(zoo.schedule(config), out / "schedule.pt")
    torch.save(
        {
            name: zoo.integration(early_stopping_threshold=threshold)
            for name, threshold in INTEGRATION_RUNS.items()
        },
        out / "integration.pt",
    )


class _Pydantic(Protocol):
    def model_copy(
        self,
        *,
        update: dict[str, object] | None = None,
        deep: bool = False,
    ) -> Self: ...


class _DataConfig(_Pydantic, Protocol):
    seed: int


class _TrainConfig(_Pydantic, Protocol):
    run_id: str
    seed: int
    model: _Pydantic
    data: _DataConfig
    max_epochs: int
    learning_rate: float
    weight_decay: float
    early_stopping_metric: str
    early_stopping_threshold: float
    slice_keys: list[str]
    loss_type: str
    input_type: str


type _Batch = tuple[Tensor, Tensor, list[dict[str, object]]]


class _Loader(Protocol):
    def __iter__(self) -> Iterator[_Batch]: ...

    def __len__(self) -> int: ...


class _Series(Protocol):
    def mean(self) -> float: ...


class _Frame(Protocol):
    def __getitem__(self, key: str) -> _Series: ...


class _Trainer(Protocol):
    optimizer: torch.optim.Optimizer

    def fit(self) -> None: ...


class _Recorder:
    """Their logger's interface: keeps every logged dict."""

    def __init__(self) -> None:
        self.logged: list[dict[str, object]] = []

    def log(self, metrics: dict[str, object]) -> None:
        self.logged.append(dict(metrics))


class _StopFitError(Exception):
    """Raised by :class:`_Steps` when ``fit`` starts its second epoch."""


class _Steps:
    """A one-epoch loader: each batch after a reseed, each update's state recorded."""

    def __init__(self, batches: list[_Batch], model: nn.Module) -> None:
        self.batches = batches
        self.model = model
        self.trainer: _Trainer | None = None
        self.states: list[dict[str, Tensor]] = []
        self.passes = 0

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self) -> Iterator[_Batch]:
        self.passes += 1
        if self.passes > 1:
            raise _StopFitError
        for index, batch in enumerate(self.batches):
            if index:
                self.states.append(self._record())
            torch.manual_seed(STEP_SEED + index)
            yield batch
        self.states.append(self._record())

    def _record(self) -> dict[str, Tensor]:
        if self.trainer is None:
            raise ValueError(
                "Expected self.trainer is not None.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
            )
        record = _state(self.model)
        names = {id(p): n for n, p in self.model.named_parameters()}
        state = cast(dict[Tensor, dict[str, Tensor]], self.trainer.optimizer.state)
        for parameter, moments in state.items():
            for key in ("exp_avg", "exp_avg_sq", "step"):
                record[f"{names[id(parameter)]}[{key}]"] = moments[key].detach().clone()
        record["lr"] = torch.tensor(
            [float(cast(float, g["lr"])) for g in self.trainer.optimizer.param_groups],
            dtype=torch.float64,
        )
        return record


class _Zoology:
    """Their modules, imported from the clone on ``sys.path``."""

    def __init__(self) -> None:
        self.config = importlib.import_module("zoology.config")
        self.model_module = importlib.import_module("zoology.model")
        self.train_module = importlib.import_module("zoology.train")
        self.utils = importlib.import_module("zoology.data.utils")
        self.mqar = importlib.import_module("zoology.data.multiquery_ar")

    def paper_config(self) -> _TrainConfig:
        """Return their exp000 run, data cache off, every other field as set there.

        Returns:
          config: The ``TrainConfig`` whose ``run_id`` is :data:`PAPER_RUN`.

        """
        module = importlib.import_module(
            "zoology.experiments.paper_configs.iclr24_zoology_figure2.configs",
        )
        configs = cast(list[_TrainConfig], module.configs)
        (config,) = [c for c in configs if c.run_id == PAPER_RUN]
        data = config.data.model_copy(update={"cache_dir": None})
        return config.model_copy(update={"data": data})

    def loaders(self, config: _TrainConfig) -> tuple[list[_Batch], list[_Batch]]:
        """Return their ``prepare_data``'s two loaders, each read through once.

        Args:
          config: Their run.

        Returns:
          train: Every training batch, in order.
          test: Every test batch, in order.

        """
        prepare = cast(
            Callable[[_DataConfig], tuple[_Loader, _Loader]],
            self.utils.prepare_data,
        )
        train, test = prepare(config.data)
        return list(train), list(test)

    def model(self, config: _TrainConfig) -> nn.Module:
        """Build their ``LanguageModel`` from a copy, since it rewrites its config.

        Args:
          config: Their run.

        Returns:
          model: Their model.

        """
        build = cast(Callable[[_Pydantic], nn.Module], self.model_module.LanguageModel)
        # A shallow copy suffices: their model only reassigns the config's scalars.
        return build(config.model.model_copy())

    def pinned_init(self, config: _TrainConfig) -> dict[str, object]:
        """Build their model under :class:`PinnedDraws` and :class:`CpuForCuda`.

        Args:
          config: Their run.

        Returns:
          record: ``state``, the pinned ``draws`` and their ``sites``, and the
            count of factories ``moved`` off CUDA.

        """
        with CpuForCuda() as devices, PinnedDraws() as pins:
            model = self.model(config)
        return {
            "state": _state(model),
            "draws": pins.draws,
            "sites": dict(pins.sites),
            "moved": devices.moved,
        }

    def variant(self) -> dict[str, Tensor]:
        """Run their generator with ``random_non_queries``, which exp000 leaves off.

        Returns:
          segment: Its ``inputs`` and ``labels``.

        """
        generate = cast(Callable[..., object], self.mqar.multiquery_ar)
        torch.manual_seed(5)
        segment = generate(
            vocab_size=64,
            num_examples=7,
            input_seq_len=16,
            seed=11,
            num_kv_pairs=3,
            random_non_queries=True,
        )
        return {
            "inputs": cast(Tensor, getattr(segment, "inputs")),  # noqa: B009 -- Their DataSegment is reached through importlib, untyped.
            "labels": cast(Tensor, getattr(segment, "labels")),  # noqa: B009 -- As above.
        }

    def updates(
        self,
        config: _TrainConfig,
        model: nn.Module,
        train: list[_Batch],
        test: list[_Batch],
    ) -> dict[str, object]:
        """Run their ``fit`` for one epoch of ``UPDATES`` batches, then its ``test``.

        Args:
          config: Their run.
          model: Their model, trained in place.
          train: Their training batches, in order.
          test: Their test batches.

        Returns:
          record: The ``states`` after each update, everything ``logged``, and
            the random ``draws`` and their ``sites``.

        """
        steps = _Steps(train[:UPDATES], model)
        recorder = _Recorder()
        trainer = self.trainer(config, model, steps, test, recorder)
        steps.trainer = trainer
        log = DrawLog()
        try:
            with log:
                trainer.fit()
        except _StopFitError:
            pass
        return {
            "states": steps.states,
            "logged": recorder.logged,
            "draws": log.draws,
            "sites": dict(log.sites),
        }

    def trainer(
        self,
        config: _TrainConfig,
        model: nn.Module,
        train: object,
        test: object,
        recorder: _Recorder,
    ) -> _Trainer:
        """Build their ``Trainer`` as ``train`` does, on the CPU, logging to ``recorder``.

        Args:
          config: Their run.
          model: Their model.
          train: The training loader.
          test: The test loader.
          recorder: Receives every logged dict.

        Returns:
          trainer: Their trainer.

        """
        build = cast(Callable[..., _Trainer], self.train_module.Trainer)
        return build(
            model=model,
            train_dataloader=train,
            test_dataloader=test,
            input_type=config.input_type,
            max_epochs=config.max_epochs,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            early_stopping_metric=config.early_stopping_metric,
            early_stopping_threshold=config.early_stopping_threshold,
            slice_keys=config.slice_keys,
            loss_type=config.loss_type,
            device="cpu",
            logger=recorder,
        )

    def metric(self, test: list[_Batch]) -> dict[str, object]:
        """Score fixed predictions their way: every third flat position correct.

        Args:
          test: Their test batches.

        Returns:
          record: The ``preds`` and their ``accuracy``.

        """
        targets = torch.cat([b[1] for b in test])
        flat = torch.arange(targets.numel()).reshape(targets.shape)
        preds = torch.where(flat % 3 == 0, targets, -1)
        compute = cast(
            Callable[[Tensor, Tensor, list[dict[str, object]]], list[dict[str, float]]],
            self.train_module.compute_metrics,
        )
        slices = [slc for b in test for slc in b[2]]
        frame = cast(
            Callable[[list[dict[str, float]]], _Frame],
            importlib.import_module("pandas").DataFrame,
        )
        accuracy = frame(compute(preds, targets, slices))["accuracy"].mean()
        return {"preds": preds, "accuracy": float(accuracy)}

    def schedule(self, config: _TrainConfig) -> Tensor:
        """Record their scheduler's rate at each epoch, as ``fit`` steps it.

        Args:
          config: Their run.

        Returns:
          rates: The rate at epochs ``0`` to ``SCHEDULE_EPOCHS - 1``, float64.

        """
        # The rate is the scheduler's alone: their AdamW's weight decay, and the
        # tensor it holds, do not enter it.
        optimizer = torch.optim.AdamW(
            [torch.tensor(config.learning_rate)],
            lr=config.learning_rate,
        )
        # ``eta_min`` is their 0.0, the scheduler's default.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.max_epochs,
        )
        rates: list[float] = []
        for _ in range(SCHEDULE_EPOCHS):
            rates.append(float(cast(float, optimizer.param_groups[0]["lr"])))
            optimizer.step()
            scheduler.step()
        return torch.tensor(rates, dtype=torch.float64)

    def integration(self, *, early_stopping_threshold: float) -> dict[str, object]:
        """Run their whole ``train`` at :data:`TINY`, minus wandb: seed, model, data, fit.

        Args:
          early_stopping_threshold: Their accuracy threshold.

        Returns:
          record: The final ``state``, everything ``logged``, and the random
            ``draws`` and their ``sites``.

        """
        config = self.tiny_config(early_stopping_threshold)
        set_determinism = cast(
            Callable[[int], None],
            importlib.import_module("zoology.utils").set_determinism,
        )
        recorder = _Recorder()
        log = DrawLog()
        with CpuForCuda(), log:
            set_determinism(config.seed)
            model = self.model(config)
            prepare = cast(
                Callable[[_DataConfig], tuple[_Loader, _Loader]],
                self.utils.prepare_data,
            )
            train, test = prepare(config.data)
            self.trainer(config, model, train, test, recorder).fit()
        return {
            "state": _state(model),
            "logged": recorder.logged,
            "draws": log.draws,
            "sites": dict(log.sites),
        }

    def tiny_config(self, early_stopping_threshold: float) -> _TrainConfig:
        """Build exp000's recipe at :data:`TINY` with their config classes.

        Args:
          early_stopping_threshold: Their accuracy threshold.

        Returns:
          config: Their ``TrainConfig``.

        """
        segment = cast(Callable[..., _Pydantic], self.mqar.MQARConfig)
        data = cast(Callable[..., _DataConfig], self.config.DataConfig)
        model = cast(Callable[..., _Pydantic], self.config.ModelConfig)
        train_config = cast(Callable[..., _TrainConfig], self.config.TrainConfig)
        common = {
            "vocab_size": TINY["vocab_size"],
            "input_seq_len": TINY["input_seq_len"],
            "num_kv_pairs": TINY["num_kv_pairs"],
            "random_non_queries": False,
        }
        return train_config(
            data=data(
                train_configs=[segment(num_examples=TINY["train_examples"], **common)],
                test_configs=[segment(num_examples=TINY["test_examples"], **common)],
                batch_size=TINY["batch_size"],
            ),
            model=model(
                d_model=TINY["d_model"],
                n_layers=2,
                block_type="TransformerBlock",
                max_position_embeddings=TINY["input_seq_len"],
                vocab_size=TINY["vocab_size"],
                sequence_mixer={
                    "name": "zoology.mixers.attention.MHA",
                    "kwargs": {"dropout": 0.1, "num_heads": 1},
                },
                state_mixer={"name": "torch.nn.Identity", "kwargs": {}},
            ),
            learning_rate=TINY["learning_rate"],
            max_epochs=TINY["max_epochs"],
            early_stopping_threshold=early_stopping_threshold,
        )


def _data_record(train: list[_Batch], test: list[_Batch]) -> dict[str, Tensor]:
    """Every example, label, and batch size of both loaders, in their order."""
    record: dict[str, Tensor] = {}
    for split, batches in (("train", train), ("test", test)):
        record[f"{split}_inputs"] = torch.cat([b[0] for b in batches])
        record[f"{split}_labels"] = torch.cat([b[1] for b in batches])
        record[f"{split}_sizes"] = torch.tensor([len(b[0]) for b in batches])
    return record


def _forward(model: nn.Module, inputs: Tensor) -> dict[str, Tensor]:
    """Their logits in eval mode, then in train mode after one reseed."""
    record: dict[str, Tensor] = {"inputs": inputs}
    with torch.no_grad():
        model.eval()
        record["eval"] = cast(Tensor, model(inputs))
        model.train()
        torch.manual_seed(FORWARD_SEED)
        record["train"] = cast(Tensor, model(inputs))
    return record


def _state(model: nn.Module) -> dict[str, Tensor]:
    """Every parameter, detached and copied, under its name."""
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def _op_name(func: Callable[..., object]) -> str:
    """Return the aten op's packet name, ``normal_`` for ``aten.normal_.default``."""
    return str(func).split(".")[1]


def _is_random(func: Callable[..., object]) -> bool:
    """Whether an aten op draws from a generator."""
    return torch.Tag.nondeterministic_seeded in cast(OpOverload, func).tags


# Under ``inference_mode`` a ``nn.Dropout`` reaches dispatch as ``aten.dropout(x,
# p, train)``, tagged random; at ``train=False`` or ``p=0`` it leaves the generator
# untouched (measured). Under ``no_grad`` neither case reaches dispatch at all.
def _is_idle_dropout(func: Callable[..., object], args: tuple[object, ...]) -> bool:
    """Whether an op is ``aten.dropout`` told not to drop, so drawing nothing."""
    return _op_name(func) == "dropout" and (args[2] is False or args[1] == 0.0)


# Dispatch passes ``mean, std`` and ``from, to`` positionally, omitting trailing
# defaults, and never as keywords (measured on torch 2.15).
def _parameters(args: tuple[object, ...]) -> tuple[float, float]:
    """Return a draw's ``(mean, std)`` or ``(low, high)``; both default to 0 and 1."""
    given = [float(cast(float, value)) for value in args[1:]]
    first, second = given + [0.0, 1.0][len(given) :]
    return first, second


def _call_site() -> str:
    """``file:line`` of the innermost caller outside torch and this file."""
    torch_root = Path(torch.__file__).resolve().parent
    # Not ``walk_stack(None)``: on 3.12, the export's floor, it starts frames up.
    return next(
        f"{path.name}:{line}"
        for frame, line in traceback.walk_stack(inspect.currentframe())
        if (path := Path(frame.f_code.co_filename).resolve()) != _THIS
        and not path.is_relative_to(torch_root)
    )


if __name__ == "__main__":
    dump(Path(sys.argv[1]), Path(sys.argv[2]))
