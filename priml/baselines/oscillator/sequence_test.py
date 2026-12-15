"""Check temporal model geometry, gradients, and traced cost."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast, override

from configgle import Fig
from torch import Tensor, nn

import pytest
import torch

from priml.baselines.oscillator.experiments import exp036, exp037
from priml.baselines.oscillator.nonlinear import HistoryNetwork, NeuralForecast
from priml.baselines.oscillator.sequence import (
    PatchSequence,
    RbfKernel,
    RecurrentSequence,
)
from priml.cost import cost
from priml.model.attention.attention import Attention
from priml.model.attention.rope import RoPE
from priml.model.linear import Linear
from priml.model.sequential import Sequential
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.devices import assert_forward_placed
from priml.testing.golden import assert_pprint_golden


@pytest.mark.parametrize("recurrent", [False, True])
@pytest.mark.compute_training
def test_temporal_blocks_keep_geometry_receive_gradients_and_price_parameters(
    recurrent: bool,
) -> None:
    cfg = _config(recurrent=recurrent).finalize()
    model = cfg.make()
    media = torch.arange(3 * 10 * 2).reshape(3, 10, 2).float() / 31
    prediction = model(media)
    assert prediction.shape == (3, 7, 2)
    prediction.square().mean().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    assert any(
        parameter.grad is not None and parameter.grad.abs().max() > 0
        for parameter in model.parameters()
    )
    counted = cost(cfg, media)
    assert counted.params == sum(parameter.numel() for parameter in model.parameters())
    assert counted["primal", "flops", "matmul", torch.float32] > 0
    with pytest.raises(ValueError, match="geometry"):
        model.block(media.flatten(start_dim=1)[:, :-1])


@pytest.mark.parametrize("recurrent", [False, True])
def test_temporal_forward_reset_and_cost_are_independent_between_trajectories(
    recurrent: bool,
) -> None:
    with host_agnostic_numerics():
        cfg = _config(recurrent=recurrent).finalize()
        model = cfg.make()
        media = torch.arange(3 * 10 * 2).reshape(3, 10, 2).float() / 31
        with torch.no_grad():
            prediction = model(media)
            permutation = torch.tensor([2, 0, 1])
            assert torch.equal(model(media[permutation]), prediction[permutation])
        before = [parameter.detach().clone() for parameter in model.parameters()]
        assert isinstance(model.block, PatchSequence)
        model.block.reset_parameters()
        assert any(
            not torch.equal(left, right)
            for left, right in zip(before, model.parameters(), strict=True)
        )
        assert torch.isfinite(model(media)).all()
        with pytest.raises(ValueError, match="geometry"):
            model.block(media.flatten(start_dim=1)[:, :-1])
    # Outside the numerics mode: its upcasting dispatch never ends on fake tensors.
    assert cost(cfg, media).params == sum(
        parameter.numel() for parameter in model.parameters()
    )


def test_recurrent_sequence_defaults_and_rejects_incompatible_widths() -> None:
    cfg = RecurrentSequence.Config(channels_in=5)
    assert cfg.finalize().channels_out == 5
    cfg.channels_out = 7
    cfg.block.channels_hidden = 6
    with pytest.raises(ValueError, match="width"):
        cfg.make()


def test_patch_sequence_matches_manual_module_composition() -> None:
    model = _config(recurrent=False).make()
    assert isinstance(model.block, PatchSequence)
    media = torch.arange(3 * 10 * 2).reshape(3, 10, 2).float() / 31
    patches = torch.stack(
        [media[:, start : start + 2].flatten(start_dim=1) for start in range(0, 10, 2)],
        dim=1,
    )
    projected = model.block.proj_in(patches)
    encoded = model.block.block(projected)
    ordered = torch.cat(encoded.unbind(dim=1), dim=-1)
    expected = model.block.proj_out(ordered).reshape(3, 7, 2)
    assert expected.abs().max() > 0
    assert torch.equal(model(media), expected)


def test_recurrent_wrapper_returns_fresh_owned_sequence() -> None:
    cfg = RecurrentSequence.Config(channels_in=5)
    model = cfg.make()
    values = torch.arange(2 * 3 * 5).reshape(2, 3, 5).float() / 17
    expected, _ = model.block(values)
    assert expected.abs().max() > 0
    assert torch.equal(model(values), expected)
    model(values.flip(dims=(1,)))
    assert torch.equal(model(values), expected)


@pytest.mark.parametrize("bad", ["patch", "partial", "output", "head"])
def test_bad_temporal_geometry_is_rejected(bad: str) -> None:
    cfg = _config(recurrent=False)
    assert isinstance(cfg.block, PatchSequence.Config)
    if bad == "patch":
        cfg.block.patch_size = 0
    elif bad == "partial":
        cfg.seq_len = 9
    elif bad == "output":
        cfg.pred_len = 0
    else:
        finalized = cfg.copy_tree().finalize()
        assert isinstance(finalized.block, PatchSequence.Config)
        finalized.block.proj_out.channels_in += 1
        with pytest.raises(ValueError, match="head"):
            finalized.make()
        return
    with pytest.raises(ValueError, match=r"geometry|patches|positive"):
        cfg.make()


def test_radial_kernel_is_symmetric_bounded_and_sensitive_to_scale() -> None:
    values = torch.arange(3 * 4).reshape(3, 4).double() / 7
    cfg = RbfKernel.Config()
    gram = cfg.make()(values, values)
    assert torch.equal(gram, gram.T)
    torch.testing.assert_close(gram.diag(), torch.ones(3, dtype=torch.float64))
    assert gram.min() >= 0
    assert gram.max() <= 1
    eigvalsh = cast(Callable[[Tensor], Tensor], torch.linalg.eigvalsh)
    assert eigvalsh(gram).min() >= -1e-12
    cfg.length_scale = 0.2
    assert not torch.equal(gram, cfg.make()(values, values))
    cfg.length_scale = float("nan")
    with pytest.raises(ValueError, match="scale"):
        cfg.make()


def test_radial_kernel_is_the_gaussian_of_the_mean_squared_distance() -> None:
    """``exp(-|x - y|^2 / (2 * features * scale^2))`` for every pair of rows."""
    left = torch.arange(2 * 3).reshape(2, 3).double() / 5
    right = torch.arange(4 * 3).reshape(4, 3).double().flip(0) / 7
    cfg = RbfKernel.Config()
    cfg.length_scale = 3.0
    squared = (left[:, None] - right[None]).square().sum(-1)
    expected = (-squared / (2 * 3 * 3.0**2)).exp()
    torch.testing.assert_close(cfg.make()(left, right), expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), float("nan")])
def test_radial_kernel_rejects_a_scale_that_is_not_finite_and_positive(
    scale: float,
) -> None:
    cfg = RbfKernel.Config()
    cfg.length_scale = scale
    with pytest.raises(
        ValueError,
        match=r"^The kernel length scale must be finite and positive\.$",
    ):
        cfg.make()


def test_patch_sequence_rejects_each_nonpositive_dimension() -> None:
    cfg = PatchSequence.Config()
    cfg.channels_in = 12
    cfg.channels_out = 8
    cfg.patch_size = 3
    no_input, no_output, no_patch = cfg.copy_tree(), cfg.copy_tree(), cfg.copy_tree()
    no_input.channels_in = 0
    no_output.channels_out = 0
    no_patch.patch_size = 0
    for broken in (no_input, no_output, no_patch):
        with pytest.raises(ValueError, match=r"^Patch geometry must be positive\.$"):
            broken.make()


def test_patch_sequence_rejects_a_history_with_a_partial_patch() -> None:
    cfg = PatchSequence.Config()
    cfg.channels_in = 14
    cfg.channels_out = 8
    cfg.patch_size = 3
    with pytest.raises(
        ValueError,
        match=r"^The history must contain complete position/velocity patches\.$",
    ):
        cfg.make()


def test_patch_sequence_rejects_a_head_of_another_width() -> None:
    cfg = PatchSequence.Config()
    cfg.channels_in = 12
    cfg.channels_out = 8
    cfg.patch_size = 3
    finalized = cfg.finalize()
    finalized.proj_out.channels_in += 1
    with pytest.raises(
        ValueError,
        match=r"^The sequence head does not match the patch width\.$",
    ):
        PatchSequence(finalized)


def test_patch_sequence_accepts_single_step_patches() -> None:
    cfg = PatchSequence.Config()
    cfg.channels_in = 6
    cfg.channels_out = 5
    # ``PatchSequence.__init__`` admits every positive patch size, one included.
    cfg.patch_size = 1
    cfg.block = Linear.Config()
    assert cfg.make()(torch.ones(2, 6)).shape == (2, 5)


def test_recurrent_sequence_rejects_a_zero_width_with_its_own_message() -> None:
    cfg = RecurrentSequence.Config()
    cfg.channels_in = 0
    with pytest.raises(
        ValueError,
        match=r"^The recurrent output width must match the sequence head\.$",
    ):
        cfg.make()


def test_recurrent_sequence_accepts_a_width_of_one() -> None:
    cfg = RecurrentSequence.Config()
    # ``RecurrentSequence.__init__`` admits every positive width, one included.
    cfg.channels_in = 1
    assert cfg.make()(torch.ones(2, 3, 1)).shape == (2, 3, 1)


def test_recurrent_sequence_reset_redraws_what_construction_drew() -> None:
    """A reset draws each leaf once, in the order its construction did."""
    cfg = RecurrentSequence.Config()
    cfg.channels_in = 4
    torch.manual_seed(3)
    built = cfg.make()
    drawn = [parameter.detach().clone() for parameter in built.parameters()]
    model = cfg.make()
    torch.manual_seed(3)
    model.reset_parameters()
    for want, got in zip(drawn, model.parameters(), strict=True):
        assert torch.equal(want, got)
    assert any(bool(parameter.abs().sum() > 0) for parameter in model.parameters())


def test_patch_sequence_traces_and_stays_on_its_input_device() -> None:
    config = PatchSequence.Config()
    config.channels_in = 12
    config.channels_out = 8
    config.patch_size = 3
    config.proj_in.channels_out = 5
    # ``PatchSequence.Config.finalize`` gives the mixer the patch width on
    # both sides, so this map is square.
    config.block = Linear.Config()
    inputs = torch.randn(3, 12, requires_grad=True)
    module = config.make()
    assert cost(config, inputs).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, inputs)


def test_patch_sequence_with_an_attention_mixer_traces_and_stays_placed() -> None:
    config = PatchSequence.Config()
    config.channels_in = 18
    config.channels_out = 7
    config.patch_size = 3
    config.proj_in.channels_out = 8
    block = TransformerBlock.Config()
    attention = block.attn = Attention.Config()
    attention.num_heads = 2
    ffn = block.ffn = SwiGLU.Config()
    ffn.channels_hidden = 6
    config.block = block
    inputs = torch.randn(5 * 2, 18, requires_grad=True)
    module = config.make()
    assert cost(config, inputs).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, inputs)


def test_patch_sequence_finalize_gives_the_mixer_the_patch_width_on_both_sides() -> (
    None
):
    config = PatchSequence.Config()
    config.channels_in = 12
    config.channels_out = 8
    config.patch_size = 3
    config.proj_in.channels_out = 5
    block = config.block = Linear.Config()
    block.channels_in = 9
    block.channels_out = 11
    config.finalize()
    assert (block.channels_in, block.channels_out) == (5, 5)
    assert (config.proj_out.channels_in, config.proj_out.channels_out) == (2 * 5, 8)


def test_patch_sequence_finalize_leaves_a_mixer_that_declares_no_width_alone() -> None:
    """``propagate_attr`` skips a child its width checks reject.

    Those checks read declared members only (``inspect.getattr_static``), while
    ``hasattr`` also asks ``__getattr__``: widths answered only there make the
    one child the checks reject and a check-free propagation would overwrite.
    """

    class Undeclared(nn.Module):
        class Config(Fig["Undeclared"]):
            def __getattr__(self, name: str) -> int:
                if name in {"channels_in", "channels_out"}:
                    return 3
                raise AttributeError(name)

        @override
        def forward(self, x: Tensor) -> Tensor:
            return x

        def reset_parameters(self) -> None:
            """Nothing to reset."""

    config = PatchSequence.Config()
    config.channels_in = 12
    config.channels_out = 8
    config.patch_size = 3
    block = config.block = Undeclared.Config()
    config.finalize()
    assert (block.channels_in, block.channels_out) == (3, 3)


def test_patch_sequence_finalize_survives_a_zero_patch_until_make_refuses_it() -> None:
    """A zero patch counts every input value as a token; it never divides by zero."""
    config = PatchSequence.Config()
    config.channels_in = 12
    config.channels_out = 8
    config.patch_size = 0
    config.proj_in.channels_out = 5
    config.finalize()
    assert config.proj_out.channels_in == 5 * 12
    with pytest.raises(ValueError, match=r"^Patch geometry must be positive\.$"):
        PatchSequence(config)


def test_recurrent_sequence_traces_and_stays_on_its_input_device() -> None:
    config = RecurrentSequence.Config()
    config.channels_in = 4
    config.channels_out = 5
    config.block.num_layers = 1
    inputs = torch.randn(2, 3, 4, requires_grad=True)
    module = config.make()
    assert cost(config, inputs).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, inputs)


def test_patch_sequence_nexus_is_fully_printable() -> None:
    assert_pprint_golden(test_file=__file__, name="exp036", config=exp036())


def test_recurrent_fork_changes_only_the_finalized_mixing_stack() -> None:
    before = exp036().finalize()
    after = exp037().finalize()
    assert isinstance(before.method, NeuralForecast.Config)
    assert isinstance(after.method, NeuralForecast.Config)
    assert isinstance(before.method.step.model.block, PatchSequence.Config)
    assert isinstance(after.method.step.model.block, PatchSequence.Config)
    mixer = after.method.step.model.block.block
    assert isinstance(mixer, RecurrentSequence.Config)
    assert mixer.channels_in == mixer.channels_out == 32
    assert mixer.block.channels_in == mixer.block.channels_hidden == 32
    assert mixer.block.num_layers == 2
    after.method.step.model.block.block = before.method.step.model.block.block
    after.experiment_name = before.experiment_name
    assert after == before


def _config(*, recurrent: bool) -> HistoryNetwork.Config:
    cfg = HistoryNetwork.Config()
    cfg.seq_len = 10
    cfg.pred_len = 7
    block = cfg.block = PatchSequence.Config()
    block.patch_size = 2
    block.proj_in.channels_out = 12
    if recurrent:
        block.block = RecurrentSequence.Config()
    else:
        assert isinstance(block.block, Sequential.Config)
        assert isinstance(block.block.elements, TransformerBlock.Config)
        assert isinstance(block.block.elements.attn, Attention.Config)
        assert isinstance(block.block.elements.ffn, SwiGLU.Config)
        block.block.elements.attn.num_heads = 2
        assert isinstance(block.block.elements.attn.rope, RoPE.Config)
        block.block.elements.attn.rope.channels_head = (
            block.proj_in.channels_out // block.block.elements.attn.num_heads
        )
        block.block.elements.ffn.channels_hidden = 8
    return cfg


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
