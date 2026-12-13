"""Unit tests of the parity HARNESS, not of parity.

The proofs themselves run against the real nanoGPT at the pinned commit
(``nanogpt_parity.py``; outputs under ``/opt/scratch/artifacts/nanogpt/parity``)
and need its clone, which CI does not have. Here our own model plays the
reference under nanoGPT's parameter names, so these tests show only that the
harness compares what it says (a changed rate, changed ids, a shape mismatch,
an evaluation in another order or drawing more are each reported) and that
``main`` runs the five proofs. They prove nothing
about agreement with nanoGPT.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast, override

import argparse
import contextlib
import pickle
import sys

from torch import Tensor, nn
from torch.nn import functional

import numpy as np
import pytest
import torch

from priml.baselines.shakespeare_char.data import windows
from priml.baselines.shakespeare_char.experiments import NanoGptLoop, exp000
from priml.baselines.shakespeare_char.model_test import (
    LAYERS,
    LENGTH,
    VOCAB,
    tiny_model,
)
from priml.baselines.shakespeare_char.scripts import nanogpt_parity
from priml.baselines.shakespeare_char.train_step import NanoGptRate
from priml.baselines.shakespeare_char.train_step_test import tiny_step
from priml.testing.imports import import_isolation


if TYPE_CHECKING:
    from pathlib import Path

    from priml.baselines.shakespeare_char.model import NanoGpt


TEXT: Final = "abcdefg" * 6 + "gfedcba"
"""49 characters of a 7-character vocabulary: 44 train, 5 validate."""

BATCH: Final = 3


class _Attention(nn.Module):
    """Ours under the reference's names (``c_attn``, ``c_proj``)."""

    def __init__(self, attention: nn.Module) -> None:
        super().__init__()
        self.c_attn = attention.get_submodule("proj_qkv")
        self.c_proj = attention.get_submodule("proj_out")


class _Mlp(nn.Module):
    """Ours under the reference's names (``c_fc``, ``c_proj``)."""

    def __init__(self, ffn: nn.Module) -> None:
        super().__init__()
        self.c_fc = ffn.get_submodule("proj_in")
        self.c_proj = ffn.get_submodule("proj_out")


class _Block(nn.Module):
    """Ours under the reference's names (``ln_1``, ``attn``, ``ln_2``, ``mlp``)."""

    def __init__(self, block: nn.Module) -> None:
        super().__init__()
        self.ln_1 = block.get_submodule("norm1")
        self.attn = _Attention(block.get_submodule("attn"))
        self.ln_2 = block.get_submodule("norm2")
        self.mlp = _Mlp(block.get_submodule("ffn"))


class _Gpt(nn.Module):
    """Our model presented as the reference's ``GPT``: its names, its forward."""

    def __init__(self, ours: NanoGpt) -> None:
        super().__init__()
        self.transformer = nn.ModuleDict(
            {
                "wte": ours.embed,
                "wpe": ours.positions,
                "h": nn.ModuleList([_Block(b) for b in ours.blocks]),
                "ln_f": ours.norm_out,
            },
        )
        # Registered after ``transformer``, so every parameter keeps the
        # reference's name and this child adds none of its own.
        self.inner = ours

    @override
    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        logits = self.inner(idx)
        assert targets is not None
        loss = functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=-1,
        )
        return logits, loss

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: tuple[float, float],
        device_type: str,
    ) -> torch.optim.Optimizer:
        params = list(self.parameters())
        groups = [
            {
                "params": [p for p in params if p.dim() >= 2],
                "weight_decay": weight_decay,
            },
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ]
        # As the reference: fused only on CUDA.
        return torch.optim.AdamW(
            groups,
            lr=learning_rate,
            betas=betas,
            fused=device_type == "cuda",
        )


class _Reference:
    """The reference side, played by our own model under its names."""

    def __init__(
        self,
        data: Path,
        *,
        lr_offset: float = 0.0,
        splits: tuple[str, str] = ("train", "val"),
    ) -> None:
        self.splits = splits
        self.settings: dict[str, object] = {
            "n_layer": LAYERS,
            "weight_decay": 0.1,
            "learning_rate": 1e-3,
            "beta1": 0.9,
            "beta2": 0.99,
            "device_type": "cpu",
            "grad_clip": 1.0,
            "data_dir": str(data),
        }
        self.rate = NanoGptRate.Config().make()
        self.lr_offset = lr_offset
        self.ids = {
            split: torch.from_numpy(
                np.fromfile(data / f"{split}.bin", dtype=np.uint16).astype(np.int64),
            )
            for split in ("train", "val")
        }

    def get_batch(self, split: str) -> tuple[Tensor, Tensor]:
        batch = windows(
            self.ids[split],
            batch_size=BATCH,
            max_seq_len=LENGTH,
            generator=None,
        )
        return batch["media"], batch["label"]

    def get_lr(self, it: int) -> float:
        return self.rate.learning_rate(1e-3, step=it) + self.lr_offset

    def model(self) -> _Gpt:
        return _Gpt(tiny_model().make())

    @torch.no_grad()
    def estimate_loss(
        self,
        model: nanogpt_parity._Gpt,
        ctx: contextlib.AbstractContextManager[object],
        eval_iters: int,
    ) -> tuple[dict[str, Tensor], dict[str, list[tuple[Tensor, Tensor]]]]:
        """train.py's ``estimate_loss``, over ``splits`` in their order."""
        out: dict[str, Tensor] = {}
        batches: dict[str, list[tuple[Tensor, Tensor]]] = {"train": [], "val": []}
        model.eval()
        for split in self.splits:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                x, y = self.get_batch(split)
                batches[split].append((x, y))
                with ctx:
                    _, loss = model(x, y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out, batches


def _flags(tmp_path: Path, **overrides: object) -> nanogpt_parity.Flags:
    parser = argparse.ArgumentParser()
    nanogpt_parity._add_arguments(parser)
    flags = cast(
        nanogpt_parity.Flags,
        parser.parse_args(
            [
                "--device",
                "cpu",
                "--text",
                str(tmp_path),
                "--steps",
                "2",
                "--draws",
                "2",
                "--batch",
                str(BATCH),
                "--eval-iters",
                "2",
            ],
        ),
    )
    for name, value in overrides.items():
        setattr(flags, name, value)
    return flags


def _experiment() -> NanoGptLoop.Config:
    cfg = exp000()
    cfg.step = tiny_step()
    model = cfg.step.model = tiny_model()
    model.dropout = 0.2
    cfg.dataset.vocab_size = VOCAB
    return cfg


def _data(tmp_path: Path) -> Path:
    (tmp_path / "input.txt").write_text(TEXT)
    chars = sorted(set(TEXT))
    ids = np.array([chars.index(c) for c in TEXT], dtype=np.uint16)
    split = int(len(TEXT) * 0.9)
    ids[:split].tofile(tmp_path / "train.bin")
    ids[split:].tofile(tmp_path / "val.bin")
    return tmp_path


def test_a_port_compared_with_itself_is_bit_identical(tmp_path: Path) -> None:
    reference = _Reference(_data(tmp_path))
    flags = _flags(tmp_path)
    experiment = _experiment()
    assert nanogpt_parity.prove_model(reference, flags, experiment) == []
    assert nanogpt_parity.prove_data(reference, flags, experiment) == []
    assert nanogpt_parity.prove_updates(reference, flags, experiment) == []
    assert nanogpt_parity.prove_eval_loss(reference, flags, experiment) == []
    assert nanogpt_parity.prove_eval_routine(reference, flags, experiment) == []


def test_an_evaluation_in_another_split_order_is_reported(tmp_path: Path) -> None:
    reference = _Reference(_data(tmp_path), splits=("val", "train"))
    problems = nanogpt_parity.prove_eval_routine(
        reference,
        _flags(tmp_path),
        _experiment(),
    )
    # The 5-character validation text holds one window, so only training moves.
    assert [p.split(":")[0] for p in problems] == ["train loss"]
    # Scored on their own batches, the order no longer matters.
    assert (
        nanogpt_parity.prove_eval_loss(reference, _flags(tmp_path), _experiment()) == []
    )


class _DrawsOneMore(_Reference):
    """A reference whose evaluation draws one batch past its own."""

    @override
    def estimate_loss(
        self,
        model: nanogpt_parity._Gpt,
        ctx: contextlib.AbstractContextManager[object],
        eval_iters: int,
    ) -> tuple[dict[str, Tensor], dict[str, list[tuple[Tensor, Tensor]]]]:
        out = super().estimate_loss(model, ctx, eval_iters)
        self.get_batch("val")
        return out


def test_an_evaluation_drawing_more_is_reported(tmp_path: Path) -> None:
    problems = nanogpt_parity.prove_eval_routine(
        _DrawsOneMore(_data(tmp_path)),
        _flags(tmp_path),
        _experiment(),
    )
    assert [p.split(":")[0] for p in problems] == ["generator after", "next train x"]


def test_a_different_rate_is_reported_at_every_update(tmp_path: Path) -> None:
    reference = _Reference(_data(tmp_path), lr_offset=1e-4)
    problems = nanogpt_parity.prove_updates(reference, _flags(tmp_path), _experiment())
    assert any(p.startswith("step 0 lr: theirs") for p in problems)
    assert any("step 1 blocks.0.attn.proj_qkv.weight[exp_avg]" in p for p in problems)
    assert any(
        p.startswith("step 0 weight blocks.0.norm1.weight: DIFFERS") for p in problems
    )


def test_different_ids_and_a_different_init_are_reported(tmp_path: Path) -> None:
    data = _data(tmp_path)
    np.zeros(44, dtype=np.uint16).tofile(data / "train.bin")
    reference = _Reference(data)
    experiment = _experiment()
    problems = nanogpt_parity.prove_data(reference, _flags(tmp_path), experiment)
    assert problems[0] == "train ids: DIFFERS in 38 of 44, max_abs=6.000e+00"
    wider = experiment.step.model = tiny_model()
    wider.channels_in = 12
    with pytest.raises(RuntimeError, match="size"):
        nanogpt_parity.prove_model(reference, _flags(tmp_path), experiment)


def test_bfloat16_runs_under_autocast(tmp_path: Path) -> None:
    flags = _flags(tmp_path, dtype="bfloat16")
    with nanogpt_parity._autocast(flags):
        assert torch.get_autocast_dtype("cpu") == torch.bfloat16
        assert torch.is_autocast_enabled("cpu")
    with nanogpt_parity._autocast(_flags(tmp_path)):
        assert not torch.is_autocast_enabled("cpu")


def test_compare_reports_shape_dtype_and_values() -> None:
    a = torch.zeros(2, 3)
    assert nanogpt_parity.compare("x", a, a.clone()) is None
    assert (
        nanogpt_parity.compare("x", a, torch.zeros(3, 2)) == "x: SHAPE (2, 3) vs (3, 2)"
    )
    assert nanogpt_parity.compare("x", a, a.double()) == (
        "x: DTYPE torch.float32 vs torch.float64"
    )
    b = a.clone()
    b[1, 2] = 0.5
    assert (
        nanogpt_parity.compare("x", a, b) == "x: DIFFERS in 1 of 6, max_abs=5.000e-01"
    )


def test_the_name_map_covers_both_models() -> None:
    ours = tiny_model().make()
    theirs = _Gpt(ours)
    mapping = nanogpt_parity.name_map(LAYERS)
    assert set(mapping) == {n for n, _ in ours.named_parameters()}
    assert set(mapping.values()) == {n for n, _ in theirs.named_parameters()}
    assert nanogpt_parity.compare_parameters(theirs, ours, mapping, "t") == []
    del mapping["norm_out.weight"]
    assert nanogpt_parity.compare_parameters(theirs, ours, mapping, "t") == [
        "t: unmapped ours norm_out.weight",
        "t: unmapped theirs transformer.ln_f.weight",
    ]


def _reference_root(tmp_path: Path) -> Path:
    root = tmp_path / "nanogpt"
    (root / "config").mkdir(parents=True)
    (root / "model.py").write_text(
        "class GPTConfig:\n"
        "    def __init__(self, **kwargs):\n"
        "        self.kwargs = kwargs\n"
        "def GPT(config):\n"
        "    return config\n",
    )
    (root / "train.py").write_text(
        "n_layer = 12\nn_head = 12\nn_embd = 768\nblock_size = 1024\n"
        "dropout = 0.0\nlearning_rate = 6e-4\nbias = False\nname = 'x'\n"
        "a, b = 1, 2\n"
        "def get_lr(it):\n    return learning_rate * it\n"
        "def get_batch(split):\n    return split, batch_size\n"
        "def estimate_loss():\n"
        "    return {'val': get_batch('val'), 'iters': eval_iters, 'model': model}\n"
        "def unused():\n    return 0\n",
    )
    (root / "config" / "train_shakespeare_char.py").write_text("n_layer = 6\n")
    return root


def test_the_reference_reads_its_defaults_config_and_functions(tmp_path: Path) -> None:
    root = _reference_root(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "meta.pkl").write_bytes(pickle.dumps({"vocab_size": 65}))
    path, bare = list(sys.path), sys.modules.get("model")
    with import_isolation():
        sys.modules.pop("model", None)
        reference = nanogpt_parity.Reference(root, data, batch=4, device="cuda:1")
        assert sys.modules["model"].__file__ == str(root / "model.py")
        cpu = nanogpt_parity.Reference(root, data, batch=4, device="cpu")
    # Their ``model`` and clone path are gone; a later test imports its own.
    assert sys.path == path
    assert sys.modules.get("model") is bare
    assert cpu.settings["device_type"] == "cpu"
    settings = reference.settings
    assert (settings["n_layer"], settings["learning_rate"], settings["bias"]) == (
        6,
        6e-4,
        False,
    )
    assert "a" not in settings
    assert (settings["device_type"], settings["data_dir"]) == ("cuda", str(data))
    assert reference.get_lr(2) == 6e-4 * 2
    assert reference.get_batch("val") == ("val", 4)
    their_get_batch = settings["get_batch"]
    model = cast(nanogpt_parity._Gpt, object())
    out, batches = reference.estimate_loss(model, contextlib.nullcontext(), 3)
    assert out == {"val": ("val", 4), "iters": 3, "model": model}
    assert batches == {"train": [], "val": [("val", 4)]}
    assert settings["get_batch"] is their_get_batch
    assert "unused" not in settings
    built = cast(nanogpt_parity.ReferenceSide, reference).model()
    kwargs = cast(dict[str, object], getattr(built, "kwargs"))  # noqa: B009 -- The fake reference's config holds what GPTConfig was given.
    assert (kwargs["n_layer"], kwargs["vocab_size"], kwargs["bias"]) == (6, 65, False)


def test_a_reference_missing_a_function_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "train.py"
    path.write_text("def get_lr(it):\n    return it\n")
    with pytest.raises(RuntimeError, match=r"defines no \['get_batch'\]"):
        nanogpt_parity._bind(path, ("get_batch", "get_lr"), {})


@pytest.mark.parametrize("failures", [0, 2])
def test_main_runs_the_five_proofs_and_reports(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failures: int,
) -> None:
    seen: list[str] = []
    proofs = (
        "prove_model",
        "prove_data",
        "prove_updates",
        "prove_eval_loss",
        "prove_eval_routine",
    )

    def proof(name: str) -> object:
        def run(*args: object) -> list[str]:
            seen.append(name)
            assert isinstance(args[2], NanoGptLoop.Config)
            return [f"{name} differs"] * failures

        return run

    monkeypatch.setattr(nanogpt_parity, "clone_upstream", _clone)
    monkeypatch.setattr(nanogpt_parity, "Reference", _reference)
    for name in proofs:
        monkeypatch.setattr(nanogpt_parity, name, proof(name))
    monkeypatch.setattr(sys, "argv", ["nanogpt_parity", "--device", "cpu"])
    assert nanogpt_parity.main() == (1 if failures else 0)
    assert seen == list(proofs)
    out = capsys.readouterr().out
    verdict = f"{failures} DIFFERENCE(S)" if failures else "BIT-IDENTICAL"
    for label in ("UPDATES", "EVAL-LOSS", "EVAL-ROUTINE"):
        assert f"[{label}] {verdict}" in out


def _clone(root: Path, *, url: str, commit: str) -> Path:
    assert (url, commit) == (
        nanogpt_parity.UPSTREAM_URL,
        nanogpt_parity.UPSTREAM_COMMIT,
    )
    return root


def _reference(root: Path, data: Path, *, batch: int, device: str) -> object:
    del root, data
    assert (batch, device) == (8, "cpu")
    return object()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
