#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script; a report printed by main.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Prove ``exp000`` bit-identical to karpathy/nanoGPT at the pinned commit.

Clones nanoGPT at ``UPSTREAM_COMMIT`` and runs ITS code unmodified: ``GPT``
and ``configure_optimizers`` from its ``model.py``, and ``get_batch``,
``get_lr``, and ``estimate_loss`` executed from the source text of its
``train.py`` against its own defaults overlaid by
``config/train_shakespeare_char.py``. Five proofs, every tensor compared with
``torch.equal``:

1. MODEL: one seed builds both models; their initializations are compared as
   values; theirs is then copied into ours, and the same ids give the same
   logits and loss, in eval mode and in train mode with dropout drawn from one
   reseeded generator on each side.
2. DATALOADER: our ids equal their ``train.bin`` and ``val.bin``; one seed
   gives the same batches as their ``get_batch`` for ``--draws`` draws.
3. UPDATES: from the copied weights, both sides take ``--steps`` updates on
   their ``get_batch`` batches: their loop body (``train.py`` lines 300-324)
   against our ``NanoGptTrainStep.train_step``. Loss, gradients' effect,
   weights, and AdamW moments are compared after every update.
4. EVAL-LOSS: their ``estimate_loss`` on the copied weights, its batches
   recorded; our ``NanoGptLoop.eval`` scores those same batches. Each split's
   loss is compared.
5. EVAL-ROUTINE: from one generator state, their ``estimate_loss`` on torch's
   global generator and our ``NanoGptLoop.eval`` on the dataset's, each
   drawing its own batches. Each split's loss, the generator state after, and
   the next training batch are compared.

What is not the reference's is declared: the batch holds ``--batch`` windows
(an input both sides share, not the recipe), both run eager rather than
compiled (a compiled graph fuses reductions differently, which would measure
inductor rather than the port), and SDPA is pinned to its math backend on
both sides, whose backward is deterministic.

Examples:
  nanogpt_parity.py
  nanogpt_parity.py --device cuda --dtype bfloat16 --steps 5

'''
# fmt: on

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final, Protocol, cast, override

import argparse
import ast
import contextlib
import importlib
import pickle
import sys

from configgle import PartialConfig
from torch import Tensor, nn
from torch.nn import functional
from torch.nn.attention import SDPBackend, sdpa_kernel

import numpy as np
import torch

from priml.baselines.nanochat.scripts.karpathy_upstream import clone_upstream
from priml.baselines.shakespeare_char.data import (
    Batch,
    RandomWindows,
    ShakespeareChar,
    windows,
)
from priml.baselines.shakespeare_char.experiments import NanoGptLoop, exp000
from priml.baselines.shakespeare_char.train_step import NanoGptTrainStep
from priml.optimizers.composite import CompositeOptimizer
from priml.runtime import SingleProcess
from priml.train.parallelism import NoParallel


UPSTREAM_URL: Final = "https://github.com/karpathy/nanoGPT.git"
"""Repository the reference is cloned from."""

UPSTREAM_COMMIT: Final = "3adf61e154c3fe3fca428ad6bc3818b27a3b8291"
"""Revision every comparison is against."""


class _GptConfigClass(Protocol):
    def __call__(self, **kwargs: object) -> object: ...


class _Gpt(Protocol):
    def __call__(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]: ...

    def named_parameters(self) -> Iterator[tuple[str, nn.Parameter]]: ...

    def parameters(self) -> Iterator[nn.Parameter]: ...

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: tuple[float, float],
        device_type: str,
    ) -> torch.optim.Optimizer: ...

    def to(self, device: str) -> _Gpt: ...

    def train(self, mode: bool = True) -> _Gpt: ...

    def eval(self) -> _Gpt: ...


class ReferenceSide(Protocol):
    """What a proof reads of the reference."""

    settings: dict[str, object]

    def get_batch(self, split: str) -> tuple[Tensor, Tensor]:
        """Draw a batch as their ``get_batch``."""
        ...

    def get_lr(self, it: int) -> float:
        """Return the rate their ``get_lr`` sets at iteration ``it``."""
        ...

    def model(self) -> _Gpt:
        """Build their model."""
        ...

    def estimate_loss(
        self,
        model: _Gpt,
        ctx: contextlib.AbstractContextManager[object],
        eval_iters: int,
    ) -> tuple[dict[str, Tensor], dict[str, list[tuple[Tensor, Tensor]]]]:
        """Run their ``estimate_loss``; return its losses and the batches it drew."""
        ...


class Reference:
    """The reference's own objects and settings, read from its files."""

    def __init__(self, root: Path, data: Path, *, batch: int, device: str) -> None:
        sys.path.insert(0, str(root))
        self.module = cast(_ModelModule, importlib.import_module("model"))
        self.settings = _their_settings(root)
        self.settings |= {
            "batch_size": batch,
            "device": device,
            "device_type": "cuda" if "cuda" in device else "cpu",
            "data_dir": str(data),
            "os": importlib.import_module("os"),
            "np": np,
            "torch": torch,
        }
        # Their own prepare.py wrote it, on this machine, from the pinned clone.
        self.meta = cast(
            dict[str, object],
            pickle.loads((data / "meta.pkl").read_bytes()),  # noqa: S301 -- See above.
        )
        _bind(
            root / "train.py",
            ("get_batch", "get_lr", "estimate_loss"),
            self.settings,
        )

    def get_batch(self, split: str) -> tuple[Tensor, Tensor]:
        """Their ``get_batch``."""
        return cast(Callable[[str], tuple[Tensor, Tensor]], self.settings["get_batch"])(
            split,
        )

    def get_lr(self, it: int) -> float:
        """Their ``get_lr``."""
        return cast(Callable[[int], float], self.settings["get_lr"])(it)

    def model(self) -> _Gpt:
        """Build their ``GPT`` as ``train.py`` builds it from scratch.

        Returns:
          model: Their model, on the CPU.

        """
        s = self.settings
        config = self.module.GPTConfig(
            n_layer=s["n_layer"],
            n_head=s["n_head"],
            n_embd=s["n_embd"],
            block_size=s["block_size"],
            bias=s["bias"],
            vocab_size=self.meta["vocab_size"],
            dropout=s["dropout"],
        )
        return self.module.GPT(config)

    def estimate_loss(
        self,
        model: _Gpt,
        ctx: contextlib.AbstractContextManager[object],
        eval_iters: int,
    ) -> tuple[dict[str, Tensor], dict[str, list[tuple[Tensor, Tensor]]]]:
        """Their ``estimate_loss``, run on ``model`` under ``ctx``.

        Its globals are this namespace, so ``model``, ``ctx``, ``eval_iters``,
        and a recording ``get_batch`` are set there for the call.

        Args:
          model: Their model, on the device.
          ctx: Their autocast context (``ctx``).
          eval_iters: Batches per split (``eval_iters``).

        Returns:
          losses: Their per-split losses, float32 scalars.
          batches: Every batch it drew, per split, in order.

        """
        s = self.settings
        their_get_batch = cast(Callable[[str], tuple[Tensor, Tensor]], s["get_batch"])
        batches: dict[str, list[tuple[Tensor, Tensor]]] = {"train": [], "val": []}

        def recording(split: str) -> tuple[Tensor, Tensor]:
            batch = their_get_batch(split)
            batches[split].append(batch)
            return batch

        s |= {"model": model, "ctx": ctx, "eval_iters": eval_iters}
        s["get_batch"] = recording
        try:
            run = cast(Callable[[], dict[str, Tensor]], s["estimate_loss"])
            return run(), batches
        finally:
            s["get_batch"] = their_get_batch


def name_map(layers: int) -> dict[str, str]:
    """Map our parameter names to the reference's.

    Args:
      layers: Depth of the stack.

    Returns:
      mapping: Our name to theirs, for every parameter.

    """
    mapping: dict[str, str] = {
        "embed.weight": "transformer.wte.weight",
        "positions.weight": "transformer.wpe.weight",
        "norm_out.weight": "transformer.ln_f.weight",
    }
    for i in range(layers):
        ours, them = f"blocks.{i}", f"transformer.h.{i}"
        mapping |= {
            f"{ours}.norm1.weight": f"{them}.ln_1.weight",
            f"{ours}.attn.proj_qkv.weight": f"{them}.attn.c_attn.weight",
            f"{ours}.attn.proj_out.weight": f"{them}.attn.c_proj.weight",
            f"{ours}.norm2.weight": f"{them}.ln_2.weight",
            f"{ours}.ffn.proj_in.weight": f"{them}.mlp.c_fc.weight",
            f"{ours}.ffn.proj_out.weight": f"{them}.mlp.c_proj.weight",
        }
    return mapping


def compare(label: str, theirs: Tensor, ours: Tensor) -> str | None:
    """Describe how two tensors differ, or None when they are identical.

    Args:
      label: Name reported with a difference.
      theirs: The reference's tensor.
      ours: Ours.

    Returns:
      problem: A description, or None.

    """
    if theirs.shape != ours.shape:
        return f"{label}: SHAPE {tuple(theirs.shape)} vs {tuple(ours.shape)}"
    if theirs.dtype != ours.dtype:
        return f"{label}: DTYPE {theirs.dtype} vs {ours.dtype}"
    if torch.equal(theirs, ours):
        return None
    differ = (theirs != ours).sum().item()
    gap = (theirs.double() - ours.double()).abs().max().item()
    return f"{label}: DIFFERS in {differ} of {theirs.numel()}, max_abs={gap:.3e}"


def compare_parameters(
    theirs: _Gpt,
    ours: nn.Module,
    mapping: dict[str, str],
    tag: str,
) -> list[str]:
    """Compare every mapped parameter, and require the map to cover both sides.

    Args:
      theirs: The reference model.
      ours: Our model.
      mapping: Our names to theirs.
      tag: Prefix of each reported difference.

    Returns:
      problems: One description per difference or unmapped name.

    """
    src = dict(theirs.named_parameters())
    dst = dict(ours.named_parameters())
    problems = [f"{tag}: unmapped ours {k}" for k in dst if k not in mapping]
    problems += [
        f"{tag}: unmapped theirs {k}" for k in src if k not in mapping.values()
    ]
    for our_name, their_name in mapping.items():
        found = compare(
            f"{tag} {our_name}",
            src[their_name].detach(),
            dst[our_name].detach(),
        )
        if found is not None:
            problems.append(found)
    return problems


def prove_model(
    reference: ReferenceSide,
    flags: Flags,
    experiment: NanoGptLoop.Config,
) -> list[str]:
    """Prove the models equal: same seed, same init; copied weights, same outputs.

    Args:
      reference: The reference's objects.
      flags: The comparison's settings.
      experiment: Our side's recipe.

    Returns:
      problems: Every difference found.

    """
    torch.manual_seed(flags.seed)
    theirs = reference.model()
    torch.manual_seed(flags.seed)
    ours = experiment.step.model.copy_tree().make()
    mapping = name_map(cast(int, reference.settings["n_layer"]))
    problems = compare_parameters(theirs, ours, mapping, "init")
    _copy(theirs, ours, mapping)
    theirs = theirs.to(flags.device)
    ours = ours.to(flags.device)
    x, y = reference.get_batch("val")
    for mode in ("eval", "train"):
        for model in (theirs, ours):
            model.train(mode == "train")
        torch.manual_seed(flags.seed + 1)
        with _autocast(flags):
            their_logits, their_loss = theirs(x, y)
        torch.manual_seed(flags.seed + 1)
        with _autocast(flags):
            our_logits = cast(Tensor, ours(x))
            our_loss = functional.cross_entropy(
                our_logits.view(-1, our_logits.size(-1)),
                y.view(-1),
                ignore_index=-1,
            )
        for label, a, b in (
            (f"{mode} logits", their_logits, our_logits),
            (f"{mode} loss", their_loss, our_loss),
        ):
            found = compare(label, a.detach(), b.detach())
            if found is not None:
                problems.append(found)
    return problems


def prove_data(
    reference: ReferenceSide,
    flags: Flags,
    experiment: NanoGptLoop.Config,
) -> list[str]:
    """Prove the data equal: their files' ids; one seed, their ``get_batch``'s batches.

    Args:
      reference: The reference's objects.
      flags: The comparison's settings.
      experiment: Our side's recipe.

    Returns:
      problems: Every difference found.

    """
    config = experiment.dataset.copy_tree()
    config.working_dir = flags.text
    ours = ShakespeareChar(config.finalize())
    data = Path(cast(str, reference.settings["data_dir"]))
    problems: list[str] = []
    for split, ids in ours.splits.items():
        theirs = torch.from_numpy(
            np.fromfile(data / f"{split}.bin", dtype=np.uint16).astype(np.int64),
        )
        found = compare(f"{split} ids", theirs, ids)
        if found is not None:
            problems.append(found)
        torch.manual_seed(flags.seed)
        their_batches = [reference.get_batch(split) for _ in range(flags.draws)]
        torch.manual_seed(flags.seed)
        for draw, (x, y) in enumerate(their_batches):
            batch = windows(
                ids,
                batch_size=x.size(0),
                max_seq_len=x.size(1),
                generator=None,
            )
            for label, a, b in (("x", x, batch["media"]), ("y", y, batch["label"])):
                found = compare(f"{split} draw {draw} {label}", a.cpu(), b)
                if found is not None:
                    problems.append(found)
    return problems


def prove_updates(
    reference: ReferenceSide,
    flags: Flags,
    experiment: NanoGptLoop.Config,
) -> list[str]:
    """Prove ``--steps`` updates equal from one init on one batch stream.

    Args:
      reference: The reference's objects.
      flags: The comparison's settings.
      experiment: Our side's recipe.

    Returns:
      problems: Every difference found.

    """
    s = reference.settings
    torch.manual_seed(flags.seed)
    theirs = reference.model().to(flags.device)
    their_optimizer = theirs.configure_optimizers(
        cast(float, s["weight_decay"]),
        cast(float, s["learning_rate"]),
        (cast(float, s["beta1"]), cast(float, s["beta2"])),
        cast(str, s["device_type"]),
    )
    ours = _step(experiment, flags).make()
    mapping = name_map(cast(int, s["n_layer"]))
    _copy(theirs, ours.model, mapping)
    torch.manual_seed(flags.seed + 2)
    batches = [reference.get_batch("train") for _ in range(flags.steps)]
    problems: list[str] = []
    for it, (x, y) in enumerate(batches):
        # Their loop body, train.py:300-324, at gradient_accumulation_steps 1
        # and a disabled scaler (bfloat16 and float32 never scale).
        lr = reference.get_lr(it)
        for group in their_optimizer.param_groups:
            group["lr"] = lr
        theirs.train()
        torch.manual_seed(flags.seed + 10 + it)
        with _autocast(flags):
            _, their_loss = theirs(x, y)
        their_loss.backward()
        torch.nn.utils.clip_grad_norm_(theirs.parameters(), cast(float, s["grad_clip"]))
        their_optimizer.step()
        their_optimizer.zero_grad(set_to_none=True)

        torch.manual_seed(flags.seed + 10 + it)
        result = ours.train_step(media=x, label=y)
        step = [
            found
            for found in (
                compare(
                    f"step {it} loss",
                    their_loss.detach(),
                    result["loss"].reshape(()),
                ),
            )
            if found is not None
        ]
        step += compare_parameters(theirs, ours.model, mapping, f"step {it} weight")
        step += _compare_moments(theirs, their_optimizer, ours, mapping, it)
        rates = {cast(float, g["lr"]) for g in ours.optimizer.param_groups}
        if rates != {lr}:
            step.append(f"step {it} lr: theirs {lr!r} ours {sorted(rates)!r}")
        print(f"  update {it}: loss {their_loss.item():.6f}, {len(step)} differ")
        problems += step
    return problems


def prove_eval_loss(
    reference: ReferenceSide,
    flags: Flags,
    experiment: NanoGptLoop.Config,
) -> list[str]:
    """Prove our evaluation scores their ``estimate_loss``'s own batches as it does.

    Args:
      reference: The reference's objects.
      flags: The comparison's settings.
      experiment: Our side's recipe.

    Returns:
      problems: Every difference found.

    """
    config = _evaluation_config(experiment, flags)
    replayed = _Replayed(config.dataset)
    theirs, loop = _evaluation_pair(reference, flags, config, replayed)
    try:
        torch.manual_seed(flags.seed + 3)
        their_losses, replayed.batches = reference.estimate_loss(
            theirs,
            _autocast(flags),
            flags.eval_iters,
        )
        return _compare_losses(their_losses, loop.eval())
    finally:
        loop.close()


def prove_eval_routine(
    reference: ReferenceSide,
    flags: Flags,
    experiment: NanoGptLoop.Config,
) -> list[str]:
    """Prove the whole evaluation equal: its draws, its losses, the generator after.

    Args:
      reference: The reference's objects.
      flags: The comparison's settings.
      experiment: Our side's recipe.

    Returns:
      problems: Every difference found.

    """
    config = _evaluation_config(experiment, flags)
    data = ShakespeareChar(config.dataset)
    theirs, loop = _evaluation_pair(reference, flags, config, data)
    try:
        torch.manual_seed(flags.seed + 4)
        data.generator.set_state(torch.get_rng_state())
        their_losses, _ = reference.estimate_loss(
            theirs,
            _autocast(flags),
            flags.eval_iters,
        )
        their_after = torch.get_rng_state()
        their_next, _ = reference.get_batch("train")
        problems = _compare_losses(their_losses, loop.eval())
        for label, a, b in (
            ("generator after", their_after, data.generator.get_state()),
            (
                "next train x",
                their_next.cpu(),
                next(iter(data.train_dataloader()))["media"],
            ),
        ):
            found = compare(label, a, b)
            if found is not None:
                problems.append(found)
        return problems
    finally:
        loop.close()


def main() -> int:
    """Run the five proofs.

    Returns:
      result: Exit code, 0 when every tensor is identical.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    root = clone_upstream(flags.clone, url=UPSTREAM_URL, commit=UPSTREAM_COMMIT)
    reference = Reference(root, flags.data, batch=flags.batch, device=flags.device)
    print(f"reference {root} @ {UPSTREAM_COMMIT}; {flags.device}, {flags.dtype}")
    failures = 0
    with sdpa_kernel(SDPBackend.MATH):
        for name, proof in (
            ("MODEL", prove_model),
            ("DATALOADER", prove_data),
            ("UPDATES", prove_updates),
            ("EVAL-LOSS", prove_eval_loss),
            ("EVAL-ROUTINE", prove_eval_routine),
        ):
            problems = proof(reference, flags, exp000())
            verdict = f"{len(problems)} DIFFERENCE(S)" if problems else "BIT-IDENTICAL"
            print(f"[{name}] {verdict}")
            for line in problems[:12]:
                print(f"    {line}")
            failures += len(problems)
    return 1 if failures else 0


class Flags(Protocol):
    """Parsed command-line flags."""

    clone: Path
    data: Path
    text: Path
    device: str
    dtype: str
    batch: int
    steps: int
    draws: int
    eval_iters: int
    seed: int


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--clone",
        type=Path,
        default=Path("/opt/scratch/nanogpt-reference"),
        help="Where the reference is cloned.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("/opt/scratch/runs/nanogpt-reference/data/shakespeare_char"),
        help="Their prepare.py's output: train.bin, val.bin, meta.pkl.",
    )
    parser.add_argument(
        "--text",
        type=Path,
        default=Path("/opt/scratch/datasets/shakespeare_char"),
        help="Our input.txt's directory.",
    )
    parser.add_argument("--device", default="cuda", help="Device both sides run on.")
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="float32, or bfloat16 autocast as train.py runs on a bf16 GPU.",
    )
    parser.add_argument("--batch", type=int, default=8, help="Windows per batch.")
    parser.add_argument("--steps", type=int, default=5, help="Updates compared.")
    parser.add_argument("--draws", type=int, default=8, help="Batches compared.")
    parser.add_argument(
        "--eval-iters",
        type=int,
        default=4,
        help="Batches per split per evaluation (eval_iters).",
    )
    parser.add_argument("--seed", type=int, default=1337, help="Seed of both sides.")


# The defaults are the module-level assignments of constants at the top of ``train.py``,
# before its ``configurator.py`` call; the config file is executed over them, as
# ``configurator.py`` executes it.
def _their_settings(root: Path) -> dict[str, object]:
    """Their ``train.py`` defaults, overlaid by ``train_shakespeare_char.py``."""
    settings: dict[str, object] = {}
    tree = ast.parse((root / "train.py").read_text())
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
        ):
            settings[node.targets[0].id] = node.value.value
    exec(  # noqa: S102 -- The parity harness executes the pinned reference's config file.
        compile(
            (root / "config/train_shakespeare_char.py").read_text(),
            "config",
            "exec",
        ),
        {},
        settings,
    )
    return settings


def _bind(path: Path, names: tuple[str, ...], namespace: dict[str, object]) -> None:
    """Execute the named function definitions from ``path`` into ``namespace``."""
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    exec(compile(tree, str(path), "exec"), namespace)  # noqa: S102 -- The parity harness executes function definitions from the pinned reference clone.
    missing = set(names) - set(namespace)
    if missing:
        raise RuntimeError(f"{path} defines no {sorted(missing)}")


def _copy(theirs: _Gpt, ours: nn.Module, mapping: dict[str, str]) -> None:
    """Write the reference's weights into ours."""
    src = dict(theirs.named_parameters())
    dst = dict(ours.named_parameters())
    with torch.no_grad():
        for our_name, their_name in mapping.items():
            dst[our_name].copy_(src[their_name])


def _step(experiment: NanoGptLoop.Config, flags: Flags) -> NanoGptTrainStep.Config:
    """Our step as the proofs run it: eager, at ``--dtype``, on ``--device``."""
    config = experiment.step.copy_tree()
    config.compile = None
    config.dtype_autocast = torch.bfloat16 if flags.dtype == "bfloat16" else None
    config.parallelism = NoParallel.Config(device=flags.device)
    if "cuda" not in flags.device:
        # Theirs fuses AdamW only on CUDA (model.py, ``use_fused``).
        assert isinstance(config.optimizer, CompositeOptimizer.Config)
        for member in config.optimizer.optimizers:
            assert isinstance(member, PartialConfig)
            member.fused = False
    return config


# The text is ``--text`` itself, every batch is ``--batch`` windows (their ``get_batch``
# draws one size for both), ``--eval-iters`` per split, and nothing is saved. The
# runtime sets no matrix precision, so both sides run at the process's.
def _evaluation_config(
    experiment: NanoGptLoop.Config,
    flags: Flags,
) -> NanoGptLoop.Config:
    """Our loop as the evaluation proofs run it, finalized."""
    config = experiment.copy_tree()
    config.base_dir = None
    config.step = _step(experiment, flags)
    config.runtime = SingleProcess.Config(device=flags.device)
    config.checkpointer = None
    config.dataset.working_dir = flags.text
    config.dataset.batch_size = flags.batch
    config.dataset.eval_batch_size = flags.batch
    for scorer in config.dataset.scorers.values():
        assert isinstance(scorer, RandomWindows.Config)
        scorer.num_batches = flags.eval_iters
    return config.finalize()


def _evaluation_pair(
    reference: ReferenceSide,
    flags: Flags,
    config: NanoGptLoop.Config,
    data: ShakespeareChar,
) -> tuple[_Gpt, NanoGptLoop]:
    """Build their model and our loop on ``data``, holding their initial weights."""
    torch.manual_seed(flags.seed)
    theirs = reference.model()
    loop = NanoGptLoop(config, dataset=data)
    step = loop.step
    assert isinstance(step, NanoGptTrainStep)
    _copy(theirs, step.model, name_map(cast(int, reference.settings["n_layer"])))
    return theirs.to(flags.device), loop


def _compare_losses(theirs: dict[str, Tensor], ours: dict[str, object]) -> list[str]:
    """Compare each split's loss: theirs a float32 scalar, ours its value."""
    problems: list[str] = []
    for split, key in (("train", "train_loss"), ("val", "total_loss")):
        mine = torch.tensor(cast(float, ours[key]), dtype=torch.float32)
        print(f"  {split}: theirs {theirs[split].item()!r} ours {mine.item()!r}")
        found = compare(f"{split} loss", theirs[split], mine)
        if found is not None:
            problems.append(found)
    return problems


class _Replayed(ShakespeareChar):
    """Our data, serving the batches their ``estimate_loss`` drew."""

    def __init__(self, config: ShakespeareChar.Config) -> None:
        super().__init__(config)
        self.batches: dict[str, list[tuple[Tensor, Tensor]]] = {}
        """Their batches per split, in the order they drew them."""

    @override
    def eval_dataloader(self, split: str = "val") -> Iterator[Batch]:
        """Yield their batches of ``split``."""
        for media, label in self.batches[split]:
            yield {"media": media, "label": label}


def _autocast(flags: Flags) -> contextlib.AbstractContextManager[object]:
    """Autocast as their ``ctx`` does, or nothing in float32."""
    if flags.dtype == "float32":
        return contextlib.nullcontext()
    return torch.amp.autocast(
        device_type=flags.device.split(":")[0],
        dtype=torch.bfloat16,
    )


def _compare_moments(
    theirs: _Gpt,
    their_optimizer: torch.optim.Optimizer,
    ours: NanoGptTrainStep,
    mapping: dict[str, str],
    it: int,
) -> list[str]:
    """Compare every parameter's AdamW state on the two sides."""
    assert isinstance(ours.optimizer, CompositeOptimizer)
    src = dict(theirs.named_parameters())
    dst = dict(ours.model.named_parameters())
    their_state = cast(dict[Tensor, dict[str, Tensor]], their_optimizer.state)
    problems: list[str] = []
    for our_name, their_name in mapping.items():
        mine = next(
            cast(dict[Tensor, dict[str, Tensor]], member.state)[dst[our_name]]
            for member in ours.optimizer.optimizers
            if dst[our_name] in member.state
        )
        other = their_state[src[their_name]]
        for key in ("exp_avg", "exp_avg_sq", "step"):
            found = compare(f"step {it} {our_name}[{key}]", other[key], mine[key])
            if found is not None:
                problems.append(found)
    return problems


class _ModelModule(Protocol):
    GPT: Callable[[object], _Gpt]
    GPTConfig: _GptConfigClass


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
