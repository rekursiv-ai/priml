"""Tests for priml.model.transformer.transformer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override
from unittest.mock import Mock

import warnings

from configgle import Fig, PartialConfig
from torch import Tensor

import pytest
import torch

from priml.cost import cost
from priml.model.attention.attention import Attention
from priml.model.attention.kernel import SdpaNaive
from priml.model.attention.rope import RoPE
from priml.model.embedding import Embedding
from priml.model.generate import generate
from priml.model.linear import Linear
from priml.model.norm import RMSNorm
from priml.model.sequential import Sequential
from priml.model.special import TiedLinear
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.transformer import Transformer, head_is_tied
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.golden import assert_pprint_golden


if TYPE_CHECKING:
    from configgle import Makeable

    from priml.model.custom_types import DepthIndex, TensorModule


_CWD: Final[Path] = Path(__file__).resolve().parent


def _head(tie: bool = False) -> Sequential.Config:
    """Return the language-model head: a final norm, then the vocabulary projection."""
    return Sequential.Config(
        elements=[
            RMSNorm.Config(),
            TiedLinear.Config(tied="proj_in") if tie else Linear.Config(shard="vocab"),
        ],
    )


def _tiny_config(tie: bool = False) -> Transformer.Config:
    return Transformer.Config(
        proj_in=Embedding.Config(channels_in=128, shard="vocab"),
        channels_in=32,
        channels_out=128,
        num_layers=2,
        block=TransformerBlock.Config(
            attn=Attention.Config(
                num_heads=4,
                channels_head=8,
                causal=True,
                rope=RoPE.Config(channels_head=8),
            ),
        ),
        proj_out=_head(tie),
    )


def _canonical_config() -> Transformer.Config:
    return Transformer.Config(
        proj_in=Embedding.Config(channels_in=2, shard="vocab"),
        proj_out=_head(),
        channels_in=4,
        channels_out=4,
        num_layers=1,
        block=TransformerBlock.Config(
            attn=Attention.Config(num_heads=2, channels_head=2, causal=True),
            ffn=SwiGLU.Config(channels_hidden=2, round_to=1),
        ),
    )


def test_transformer_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="transformer",
        config=_canonical_config(),
    )


def test_load_state_dict_absorbs_legacy_projection_keys() -> None:
    model = _tiny_config().make()
    legacy = {
        "in_proj." + k.removeprefix("proj_in.")
        if k.startswith("proj_in.")
        else "out_proj." + k.removeprefix("proj_out.")
        if k.startswith("proj_out.")
        else k: v
        for k, v in model.state_dict().items()
    }
    assert any(k.startswith(("in_proj.", "out_proj.")) for k in legacy)
    fresh = _tiny_config().make()
    fresh.load_state_dict(legacy, strict=True)
    for k, v in model.state_dict().items():
        assert torch.equal(fresh.state_dict()[k], v)


def test_transformer_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="transformer",
        build_module=_canonical_config().make,
        build_input=lambda: torch.tensor([[0, 1], [1, 0]]),
        seed=0,
    )


def test_model_forwards_the_open_message_bus_to_every_block() -> None:
    messages: list[object] = []

    def kernel(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        message: object,
        **kwargs: object,
    ) -> Tensor:
        del k, v, kwargs
        messages.append(message)
        return q

    config = _tiny_config()
    assert isinstance(config.block, TransformerBlock.Config)
    assert isinstance(config.block.attn, Attention.Config)
    config.block.attn.attn_kernel = PartialConfig(kernel)
    message = object()

    config.make()(torch.randint(0, 128, (2, 4)), message=message)

    assert messages == [message, message]


def test_a_shared_rotary_rotates_every_block_once_per_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each attention computing its own factors costs a layer 6 kernels where 2
    do (Qwen3-0.6B, 64 rows: 7.6 against 3.0 us); the stack computes them once.
    """
    config = _tiny_config()
    plain = config.make()
    config.rope = RoPE.Config(channels_head=8)
    shared = config.make()
    shared.load_state_dict(plain.state_dict())
    assert isinstance(shared.rope, RoPE)
    calls = Mock(wraps=shared.rope.forward)
    monkeypatch.setattr(shared.rope, "forward", calls)
    tokens, positions = torch.randint(0, 128, (2, 4)), torch.arange(3, 7)
    expected = plain(tokens, positions=positions)
    own = Mock()
    with monkeypatch.context() as context:
        context.setattr(RoPE, "forward", own)
        assert torch.equal(shared(tokens, positions=positions), expected)
    own.assert_not_called()
    assert calls.call_count == 1
    assert torch.equal(shared(tokens), plain(tokens))
    assert calls.call_count == 1


def test_model_forwards_the_open_message_bus_through_output_layers() -> None:
    messages: list[object] = []
    model = _tiny_config().make()

    class RecordingLayer(torch.nn.Module):
        def __init__(self, wrapped: TensorModule) -> None:
            super().__init__()
            self.wrapped = wrapped

        @override
        def forward(self, input: Tensor, **kwargs: object) -> Tensor:
            messages.append(kwargs["message"])
            return self.wrapped(input)

        def reset_parameters(self) -> None:
            self.wrapped.reset_parameters()

    head = model.proj_out
    assert isinstance(head, Sequential)
    norm, proj = head[0], head[1]
    assert isinstance(norm, RMSNorm)
    assert isinstance(proj, Linear)
    head[0] = RecordingLayer(norm)
    head[1] = RecordingLayer(proj)
    message = object()

    model(torch.randint(0, 128, (2, 4)), message=message)

    assert messages == [message, message]


def test_forward_shape():
    m = _tiny_config().make()
    toks = torch.randint(0, 128, (2, 6))
    out = m(toks)
    assert out.shape == (2, 6, 128)


def test_head_is_tied_recognizes_bare_and_composed_tied_heads() -> None:
    direct = Transformer.Config(proj_out=TiedLinear.Config(tied="proj_in"))
    composed_list = Transformer.Config(
        proj_out=Sequential.Config(
            elements=[
                RMSNorm.Config(),
                Linear.Config(),
                TiedLinear.Config(tied="proj_in"),
            ],
        ),
    )
    composed_single = Transformer.Config(
        proj_out=Sequential.Config(elements=TiedLinear.Config(tied="proj_in")),
    )
    untied = Transformer.Config(proj_out=_head(tie=False))
    absent = Transformer.Config(proj_out=None)

    assert head_is_tied(direct)
    assert head_is_tied(composed_list)
    assert head_is_tied(composed_single)
    assert not head_is_tied(untied)
    assert not head_is_tied(absent)


def test_tied_embeddings():
    m = _tiny_config(tie=True).make()
    assert isinstance(m.proj_out, Sequential)
    assert isinstance(m.proj_out[1], TiedLinear)
    assert [n for n, _ in m.named_parameters() if n.startswith("proj_out.")] == []
    toks = torch.randint(0, 128, (2, 4))
    out = m(toks)
    assert out.shape == (2, 4, 128)


def test_separate_proj_out():
    m = _tiny_config(tie=False).make()
    assert isinstance(m.proj_out, Sequential)
    head = m.proj_out[1]
    assert isinstance(head, Linear)
    assert isinstance(m.proj_in, Embedding)
    assert head.weight.data_ptr() != m.proj_in.weight.data_ptr()


def test_explicit_proj_out_receives_model_dimensions() -> None:
    config = _tiny_config()
    config.proj_out = Linear.Config()

    model = config.make()

    assert isinstance(model.proj_out, Linear)
    assert model.proj_out.in_features == config.channels_in
    assert model.proj_out.out_features == config.channels_out


def test_transformer_preserves_an_explicit_proj_out_width() -> None:
    """An explicit head width survives finalize; torch rejects a wrong one.

    A wrong input width fails the matmul, naming both operands. The output
    width is the head's to state: the stack reports whatever it says.
    """
    config = _tiny_config()
    config.proj_out = Linear.Config(channels_in=7, channels_out=128)

    finalized = config.finalized()

    assert isinstance(finalized.proj_out, Linear.Config)
    assert finalized.proj_out.channels_in == 7
    with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
        config.make()(torch.zeros(2, 3, dtype=torch.long))


def test_transformer_reports_the_head_width_when_composed() -> None:
    """A composed head derives its width in its own finalize; the stack reads it."""
    config = _tiny_config()
    config.channels_out = -1
    config.proj_out = Sequential.Config(
        elements=[RMSNorm.Config(), Linear.Config(32, 99)],
    )

    finalized = config.finalized()

    assert finalized.channels_out == 99
    assert config.make()(torch.zeros(2, 3, dtype=torch.long)).shape == (2, 3, 99)


@dataclass(kw_only=True, slots=True)
class _OutputOnlyProjection:
    """A projection config that reports its output width and nothing else."""

    channels_out: int


def test_input_width_is_read_from_a_projection_that_only_reports_its_output() -> None:
    """A ``proj_in`` exposing only ``channels_out`` still sets the stack width."""
    config = _tiny_config()
    config.channels_in = -1
    config.proj_in = cast(
        "Makeable[TensorModule]",
        cast(object, _OutputOnlyProjection(channels_out=32)),
    )
    assert config.finalize().channels_in == 32


def test_construction_requires_a_finalized_block_list() -> None:
    config = _tiny_config().finalize()
    assert isinstance(config.block, list)
    config.block = config.block[0]
    with pytest.raises(
        TypeError,
        match=r"^A finalized Transformer config must contain a block list\.$",
    ):
        Transformer(config)


def test_the_module_records_its_widths_and_depth() -> None:
    model = _tiny_config().make()
    assert (model.channels_in, model.channels_out, model.num_layers) == (32, 128, 2)


def test_num_layers_materialized():
    m = _tiny_config().make()
    assert len(m.blocks) == 2
    depth_indices: list[DepthIndex] = []
    for block in m.blocks:
        assert isinstance(block, TransformerBlock)
        depth_indices.append(block.depth_index)
    assert depth_indices == [((0, 2),), ((1, 2),)]


def test_explicit_block_list_gets_global_depth_indices() -> None:
    config = _tiny_config()
    assert isinstance(config.block, TransformerBlock.Config)
    config.block = [config.block.copy_tree(), config.block.copy_tree()]

    model = config.make()

    depth_indices: list[DepthIndex] = []
    for block in model.blocks:
        assert isinstance(block, TransformerBlock)
        depth_indices.append(block.depth_index)
    assert depth_indices == [((0, 2),), ((1, 2),)]


def test_generate_interop():
    m = _tiny_config().make()
    m.eval()
    prompt = torch.randint(0, 128, (2, 4))
    gen = generate(m, prompt, max_new_tokens=3, temperature=0.0, max_seq_len=16)
    assert gen.shape == (2, 7)


def test_generate_rejects_prompt_longer_than_cache():
    """A prompt longer than ``max_seq_len`` is rejected up front.

    Regression for MODEL-003: an over-long prompt previously hit the
    KVCache overflow path with corrupt slices instead of a clear error.
    """
    m = _tiny_config().make()
    m.eval()
    prompt = torch.randint(0, 128, (2, 8))
    with pytest.raises(ValueError, match="prompt length"):
        generate(m, prompt, max_new_tokens=1, max_seq_len=4)


def test_transformer_rejects_width_changing_blocks() -> None:
    config = Transformer.Config(
        proj_in=Embedding.Config(channels_in=128, shard="vocab"),
        proj_out=_head(),
        channels_in=32,
        channels_out=128,
        num_layers=2,
        block=Linear.Config(32, 16),
    )

    # A width-CHANGING block in a width-preserving slot: torch names both
    # operands of the matmul that cannot compose.
    with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
        config.make()(torch.zeros(2, 3, dtype=torch.long))


def test_block_expansion_preserves_identity_sensitive_leaves() -> None:
    class Initializer:
        def __call__(self, tensor: Tensor, *, depth_index: DepthIndex = ()) -> None:
            del depth_index
            torch.nn.init.zeros_(tensor)

        def __deepcopy__(self, memo: dict[int, object]) -> object:
            del memo
            raise AssertionError("leaf must remain aliased")

    config = Transformer.Config(
        proj_in=Embedding.Config(channels_in=128, shard="vocab"),
        proj_out=_head(),
        channels_in=32,
        channels_out=128,
        num_layers=2,
        block=Linear.Config(32, 32, init_weight=Initializer()),
    )

    config.make()


@pytest.mark.parametrize(
    "config",
    [
        Transformer.Config(channels_out=0, channels_in=8, num_layers=1),
        Transformer.Config(channels_out=8, channels_in=8, num_layers=0),
        Transformer.Config(channels_out=8, channels_in=0, num_layers=1),
    ],
)
def test_a_nonsense_width_still_prints(config: Transformer.Config) -> None:
    """A config too degenerate to build is exactly the one worth printing.

    ``pformat`` finalizes a copy, so a ``finalize`` that raised would downgrade
    to a warning and print the tree as TYPED -- without a single propagated
    value. Rejecting the width is torch's job at build time, not finalize's.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "Transformer.Config" in config.pformat(hide_default_values=False)


def test_transformer_config_reports_output_width() -> None:
    assert _tiny_config().finalize().channels_out == 128


def test_transformer_preserves_an_explicit_head_norm_width() -> None:
    """An explicit child width survives finalize; the child owns rejecting it.

    The parent does not re-derive a child's invariant: a norm built at the wrong
    width raises from torch, naming both the shape it expected and the one it
    got, which the parent could not have reported.
    """
    config = _tiny_config()
    config.channels_out = -1
    config.proj_out = RMSNorm.Config(channels_in=7)

    finalized = config.finalized()

    assert isinstance(finalized.proj_out, RMSNorm.Config)
    assert finalized.proj_out.channels_in == 7
    assert finalized.channels_out == 7
    with pytest.raises(RuntimeError, match="normalized_shape"):
        config.make()(torch.zeros(2, 3, dtype=torch.long))


def test_transformer_rejects_wrong_block_count() -> None:
    config = _tiny_config()
    assert isinstance(config.block, TransformerBlock.Config)
    config.block = [config.block]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "Transformer.Config" in config.pformat(hide_default_values=False)
    with pytest.raises(ValueError, match="block list length 1 != num_layers=2"):
        config.make()


def test_transformer_rejects_wrong_block_input_width() -> None:
    config = _tiny_config()
    assert isinstance(config.block, TransformerBlock.Config)
    config.block.channels_in = 16

    # The BLOCK owns its own width invariant; pformat still prints the tree as typed.
    with pytest.warns(UserWarning, match="channels_in=16 must equal channels_out=32"):
        assert "Transformer.Config" in config.pformat(hide_default_values=False)
    with pytest.raises(ValueError, match="channels_in=16 must equal channels_out=32"):
        config.make()


def test_transformer_reset_visits_every_parameterized_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_config().make()
    modules = [model.proj_in, *model.blocks, model.proj_out]
    resetters: list[Mock] = []
    for module in modules:
        assert module is not None
        reset = Mock()
        monkeypatch.setattr(module, "reset_parameters", reset)
        resetters.append(reset)

    model.reset_parameters()

    for reset in resetters:
        reset.assert_called_once_with()


def test_transformer_traces_on_meta_and_places_on_the_accelerator() -> None:
    config = _tiny_config()
    assert isinstance(config.block, TransformerBlock.Config)
    assert isinstance(config.block.attn, Attention.Config)
    config.block.attn.attn_kernel = SdpaNaive.Config()
    module = config.make()
    tokens = torch.randint(0, 128, (2, 8))
    assert cost(config, tokens).params == sum(p.numel() for p in module.parameters())


class _Uncosted(torch.nn.Module):
    class Config(Fig["_Uncosted"]):
        channels_in: int = -1
        channels_out: int = -1

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()

    def reset_parameters(self) -> None:
        pass

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return x


@pytest.mark.parametrize("num_layers", [-1, 0])
def test_a_template_without_a_positive_layer_count_builds_no_block(
    num_layers: int,
) -> None:
    config = Transformer.Config()
    config.channels_in = 6
    config.num_layers = num_layers
    assert config.finalize().block == []


def test_every_block_takes_both_hidden_widths() -> None:
    """A block that infers neither width from the other is handed each."""
    config = Transformer.Config()
    config.channels_in = 6
    config.channels_out = 8
    config.num_layers = 2
    config.block = _Uncosted.Config()

    finalized = config.finalize()

    assert isinstance(finalized.block, list)
    assert [(b.channels_in, b.channels_out) for b in finalized.block] == [(6, 6)] * 2


def test_a_head_that_states_no_output_width_leaves_the_hidden_width() -> None:
    config = Transformer.Config()
    config.channels_in = 6
    config.num_layers = 2
    config.proj_out = _Uncosted.Config()

    finalized = config.finalize()

    assert isinstance(finalized.proj_out, _Uncosted.Config)
    assert finalized.proj_out.channels_out == -1
    assert finalized.channels_out == 6


@pytest.mark.parametrize("channels_out", [-2, 1, 8])
def test_any_stated_output_width_reaches_a_head_that_states_none(
    channels_out: int,
) -> None:
    """Only -1 is unset: the widths on either side of it are stated."""
    config = Transformer.Config()
    config.channels_in = 6
    config.channels_out = channels_out
    config.num_layers = 2
    config.proj_out = _Uncosted.Config()

    finalized = config.finalize()

    assert isinstance(finalized.proj_out, _Uncosted.Config)
    assert finalized.proj_out.channels_out == channels_out


def test_channels_in_is_read_from_proj_in_or_falls_back_to_channels_out() -> None:
    from_linear = Transformer.Config(channels_out=8)
    from_linear.proj_in = Linear.Config(channels_in=6, channels_out=8)
    assert from_linear.finalize().channels_in == 6

    bare = Transformer.Config(channels_out=8)
    bare.proj_in = None
    assert bare.finalize().channels_in == 8


def test_num_layers_is_the_length_of_an_explicit_block_list() -> None:
    config = Transformer.Config(
        channels_in=8,
        channels_out=8,
        block=[TransformerBlock.Config(), TransformerBlock.Config()],
    )
    assert config.num_layers == -1
    assert config.finalize().num_layers == 2


def test_a_projection_without_an_input_width_takes_the_stacks() -> None:
    config = Transformer.Config(
        channels_in=6,
        channels_out=8,
        num_layers=1,
        proj_in=Linear.Config(channels_out=8),
    )
    finalized = config.finalized()
    assert isinstance(finalized.proj_in, Linear.Config)
    assert finalized.proj_in.channels_in == 6
    assert config.make()(torch.randn(2, 3, 6)).shape == (2, 3, 8)


def test_transformer_rejects_a_block_that_does_not_build_a_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = Transformer.Config(channels_in=8, channels_out=8, num_layers=1).finalize()
    monkeypatch.setattr(TransformerBlock.Config, "make", Mock(return_value=object()))
    with pytest.raises(
        TypeError,
        match=r"^A Transformer block config must build an nn\.Module\.$",
    ):
        Transformer(config)


def test_transformer_rejects_a_block_list_that_disagrees_with_num_layers() -> None:
    config = Transformer.Config(channels_in=8, channels_out=8).finalize()
    config.num_layers = 3
    with pytest.raises(ValueError, match=r"num_layers=3\."):
        Transformer(config)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
