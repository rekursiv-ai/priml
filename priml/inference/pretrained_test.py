"""Tests for loading a Hugging Face checkpoint ready for the paged sampler.

Priml's own loaders are stood in for: each model's ``load`` is
tested where it is defined, so each stand-in returns a tiny model built from
its config, on the host, with every attention on the unpaged ``SdpaNaive``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, Self
from unittest.mock import Mock

from treekle import ReadError, json_dumps

import pytest
import torch

from priml import hub
from priml.inference.pretrained import load_sampled_transformer
from priml.model.attention.attention import Attention
from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.kernel import Sdpa, SdpaNaive
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.muse_glimmer import MuseGlimmer
from priml.model.transformer.qwen3 import Qwen3
from priml.model.transformer.qwen3_5 import Qwen35
from priml.model.transformer.transformer import Transformer
from priml.testing import qwen4
from priml.testing.muse_glimmer import CONDITIONAL_HF_CONFIG
from priml.testing.qwen3_5 import hf_config


if TYPE_CHECKING:
    from collections.abc import Sequence

    from priml.model.custom_types import ChannelsInOutConfig


QWEN3: Final[dict[str, object]] = {
    "model_type": "qwen3",
    "hidden_size": 16,
    "num_attention_heads": 6,
    "num_key_value_heads": 2,
    "head_dim": 4,
    "intermediate_size": 24,
    "vocab_size": 37,
    "num_hidden_layers": 2,
}
"""A tiny Qwen3's ``config.json``."""


@pytest.mark.parametrize(
    ("model_type", "loader"),
    [
        ("qwen3", "Qwen3"),
        ("qwen3_5", "Qwen35"),
        ("qwen3_5_text", "Qwen35"),
        ("muse_glimmer", "MuseGlimmer"),
    ],
)
def test_each_ported_architecture_loads_on_the_host_through_its_loader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    model_type: str,
    loader: str,
) -> None:
    """Loaded on the host, then placed: a model split across GPUs fits on none."""
    _checkpoint(tmp_path, model_type=model_type)
    loaders = _Loaders().patched(monkeypatch)
    model = load_sampled_transformer(
        tmp_path,
        devices=[torch.device("cpu")],
        dtype=torch.float16,
    )
    assert model is loaders.model
    assert loaders.calls == [
        (loader, tmp_path, {"device": "cpu", "dtype": torch.float16}),
    ]


@pytest.mark.parametrize(("model_type", "attentions"), [("qwen3", 2), ("qwen3_5", 1)])
def test_every_attention_reads_the_samplers_pages_and_the_model_evaluates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    model_type: str,
    attentions: int,
) -> None:
    _checkpoint(tmp_path, model_type=model_type)
    build = {"qwen3": _qwen3, "qwen3_5": _qwen35}[model_type]
    loaders = _Loaders(model=build()).patched(monkeypatch)
    assert loaders.model.training
    assert {type(kernel) for kernel in _kernels(loaders.model)} == {SdpaNaive}
    model = load_sampled_transformer(tmp_path, devices=[torch.device("cpu")])
    assert model is not None
    assert not model.training
    kernels = _kernels(model)
    assert len(kernels) == attentions
    assert all(isinstance(kernel, Sdpa) for kernel in kernels)


@pytest.mark.parametrize("model_type", ["llama", "qwen3_moe", "qwen4_moe_text"])
def test_an_architecture_priml_lacks_or_a_mixture_loads_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_type: str,
) -> None:
    """Its caller runs it some other way, as sagent does in transformers."""
    _checkpoint(tmp_path, model_type=model_type)
    loaders = _Loaders().patched(monkeypatch)
    assert load_sampled_transformer(tmp_path, devices=[torch.device("cpu")]) is None
    assert loaders.calls == []


def test_a_config_that_is_no_object_is_refused_as_it_is_read(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("[1, 2]")
    with pytest.raises(ReadError):
        load_sampled_transformer(tmp_path, devices=[torch.device("cpu")])


def test_a_repo_id_loads_from_its_snapshot_and_a_directory_in_place(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _checkpoint(tmp_path, model_type="qwen3")
    loaders = _Loaders().patched(monkeypatch)
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(hub, "snapshot_download", download)
    load_sampled_transformer("Org/M", devices=[torch.device("cpu")])
    assert download.call_args.args == ("Org/M",)
    load_sampled_transformer(str(tmp_path), devices=[torch.device("cpu")])
    assert download.call_count == 1
    assert [path for _, path, _ in loaders.calls] == [tmp_path, tmp_path]
    assert loaders.calls[0][2]["dtype"] is None


def test_blocks_split_in_order_by_weight_the_head_where_they_end(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The first block outweighs the other two, so by weight it holds a device alone."""
    _checkpoint(tmp_path, model_type="qwen3")
    loaders = _Loaders(model=_qwen3(ffn_widths=(96, 8, 8))).patched(monkeypatch)
    load_sampled_transformer(
        tmp_path,
        devices=[torch.device("cpu"), torch.device("meta")],
    )
    model = loaders.model
    assert [_device(block) for block in model.blocks] == ["cpu", "meta", "meta"]
    assert model.proj_in is not None
    assert model.proj_out is not None
    assert (_device(model.proj_in), _device(model.proj_out)) == ("cpu", "meta")


def test_the_final_norm_goes_with_the_head(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _checkpoint(tmp_path, model_type="qwen3_5")
    loaders = _Loaders(model=_qwen35()).patched(monkeypatch)
    load_sampled_transformer(
        tmp_path,
        devices=[torch.device("cpu"), torch.device("meta")],
    )
    model = loaders.model
    assert isinstance(model, Qwen35)
    assert model.proj_in is not None
    assert (_device(model.proj_in), _device(model.norm)) == ("cpu", "meta")


def test_one_device_holds_the_whole_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _checkpoint(tmp_path, model_type="qwen3")
    loaders = _Loaders().patched(monkeypatch)
    load_sampled_transformer(tmp_path, devices=[torch.device("meta")])
    assert {p.device.type for p in loaders.model.parameters()} == {"meta"}


def _checkpoint(directory: Path, *, model_type: str) -> None:
    """Write the ``config.json`` a checkpoint of ``model_type`` holds."""
    configs: dict[str, dict[str, object]] = {
        "qwen3": QWEN3,
        "qwen3_moe": {
            **QWEN3,
            "moe_intermediate_size": 6,
            "num_experts": 3,
            "num_experts_per_tok": 2,
        },
        "qwen3_5": {"text_config": hf_config()},
        "qwen3_5_text": hf_config(),
        "qwen4_moe_text": qwen4.hf_config(),
        "muse_glimmer": CONDITIONAL_HF_CONFIG,
    }
    config = {**configs.get(model_type, {}), "model_type": model_type}
    (directory / "config.json").write_text(json_dumps(config))


def _kernels(model: Transformer) -> list[object]:
    return [
        module.attn_kernel
        for module in model.modules()
        if isinstance(module, (Attention, GatedAttention))
    ]


def _device(module: object) -> str:
    assert isinstance(module, torch.nn.Module)
    return next(module.parameters()).device.type


def _qwen3(*, ffn_widths: Sequence[int] = (24, 24)) -> Qwen3:
    """Return a Qwen3 of 37 tokens, a block per FFN width, its kernels unpaged."""
    config = Qwen3.Config.from_hf(QWEN3 | {"num_hidden_layers": len(ffn_widths)})
    template = config.block
    assert isinstance(template, TransformerBlock.Config)
    assert isinstance(template.attn, Attention.Config)
    template.attn.attn_kernel = SdpaNaive.Config()
    blocks: list[ChannelsInOutConfig] = []
    for width in ffn_widths:
        block = template.copy_tree()
        assert isinstance(block.ffn, SwiGLU.Config)
        block.ffn.channels_hidden = width
        blocks.append(block)
    config.block = blocks
    return config.make()


def _qwen35() -> Qwen35:
    """Return a two-layer Qwen3.5: a delta layer, then gated attention on SdpaNaive."""
    return Qwen35.Config.from_hf(hf_config()).make()


@dataclass(frozen=True, slots=True, kw_only=True)
class _Loaders:
    """Stands in for ``Qwen3.load`` and ``Qwen35.load``, returning ``model``."""

    model: Transformer = field(default_factory=_qwen3)
    calls: list[tuple[str, Path | str, dict[str, object]]] = field(
        default_factory=list[tuple[str, Path | str, dict[str, object]]],
    )

    def patched(self, monkeypatch: pytest.MonkeyPatch) -> Self:
        """Put this in place of both loaders; return it."""
        monkeypatch.setattr(Qwen3, "load", partial(self._load, "Qwen3"))
        monkeypatch.setattr(Qwen35, "load", partial(self._load, "Qwen35"))
        monkeypatch.setattr(MuseGlimmer, "load", partial(self._load, "MuseGlimmer"))
        return self

    def _load(self, loader: str, path: Path | str, **options: object) -> Transformer:
        self.calls.append((loader, path, options))
        return self.model


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
