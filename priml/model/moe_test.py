"""Tests for ``MoE``, including bit-for-bit golden coverage.

Regenerate after an intentional numeric change::

    uv --quiet run --frozen pytest priml/model/moe_test.py --regenerate-b4b

Run through ``pytest``: the priml ``conftest.py`` sets ``MKL_CBWR`` and caps
math threads before torch imports. Minting from bare Python skips that setup.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal, cast, override

import copy
import re

from configgle import Fig
from torch import Tensor, nn

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.custom_types import DepthIndex
from priml.model.moe import MoE, Router, SigmoidRouter, SoftmaxRouter
from priml.model.swiglu import SwiGLU
from priml.testing.bfb import (
    assert_bfb_against_golden,
    bfb_devices,
    first_tensor,
    move_to_device,
)
from priml.testing.devices import Unchecked, assert_forward_placed
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


class _ScaleExpert(torch.nn.Module):
    @override
    def forward(self, x: Tensor, *, scale: int = 1) -> Tensor:
        return x * scale


def test_router_rejects_top_k_above_num_experts():
    """``top_k`` cannot exceed ``num_experts`` (topk would error).

    Regression for MODEL-009.
    """
    with pytest.raises(ValueError, match="top_k"):
        SoftmaxRouter.Config(channels_in=64, num_experts=4, top_k=5).make()


def test_router_rejects_non_positive_top_k():
    """``top_k`` must be at least 1. Regression for MODEL-009."""
    with pytest.raises(ValueError, match="top_k"):
        SoftmaxRouter.Config(channels_in=64, num_experts=4, top_k=0).make()


def test_router_rejects_top_k_above_grouped_eligible():
    """``top_k`` cannot exceed the experts kept by grouped routing.

    Regression for MODEL-009: with ``n_group`` groups and ``topk_group``
    kept, only ``topk_group * (num_experts // n_group)`` experts remain
    eligible; selecting more would draw from masked (-inf) experts.
    """
    with pytest.raises(ValueError, match="eligible"):
        SigmoidRouter.Config(
            channels_in=64,
            num_experts=8,
            top_k=5,
            n_group=4,
            topk_group=2,
        ).make()


@pytest.mark.parametrize(
    ("n_group", "topk_group", "message"),
    [
        (3, 1, r"^num_experts=8 must be divisible by n_group=3\.$"),
        (2, 3, r"^topk_group=3 > n_group=2\.$"),
    ],
)
def test_sigmoid_router_rejects_groups_it_cannot_form(
    n_group: int,
    topk_group: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        SigmoidRouter.Config(
            channels_in=4,
            num_experts=8,
            top_k=1,
            n_group=n_group,
            topk_group=topk_group,
        ).make()


def test_sigmoid_router_reset_zeroes_the_correction_bias() -> None:
    router = SigmoidRouter.Config(channels_in=4, num_experts=3, top_k=1).make()
    bias = router.e_score_correction_bias
    assert bias is not None
    bias.fill_(2.0)
    router.reset_parameters()
    assert torch.equal(bias, torch.zeros(3))


def test_moe_infers_channels_in_from_channels_out() -> None:
    config = MoE.Config(channels_out=6).finalize()
    assert config.channels_in == 6
    assert config.router.channels_in == 6


def test_router():
    m = SoftmaxRouter.Config(channels_in=64, num_experts=4, top_k=2).make()
    x = torch.randn(2, 8, 64)
    weights, indices, logits = m(x)
    assert weights.shape == (2, 8, 2)
    assert indices.shape == (2, 8, 2)
    assert logits.shape == (2, 8, 4)


def test_router_jitter():
    m = SoftmaxRouter.Config(
        channels_in=64,
        num_experts=4,
        top_k=2,
        jitter_noise=0.1,
    ).make()
    m.train()
    x = torch.randn(2, 8, 64)
    weights, _, _ = m(x)
    assert weights.shape == (2, 8, 2)


def test_router_reset():
    m = SoftmaxRouter.Config(channels_in=64, num_experts=4).make()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        expected = torch.empty_like(m.gate.weight)
        torch.nn.init.kaiming_uniform_(expected, a=5**0.5)
        torch.manual_seed(0)
        m.reset_parameters()
    assert torch.equal(m.gate.weight, expected)


def test_router_forward_accepts_messages_and_rejects_positional_extras():
    m = SoftmaxRouter.Config(channels_in=64, num_experts=4).make()
    x = torch.randn(2, 8, 64)
    m(x, key="val")
    with pytest.raises(TypeError):
        cast(Callable[..., object], m)(x, "extra")


def test_base_router_is_not_buildable():
    """The activation is a subclass's decision; the base has none to make."""
    with pytest.raises(TypeError, match="scoring_func"):
        Router.Config(channels_in=8, num_experts=4, top_k=2).make()


def test_moe():
    m = MoE.Config(
        channels_in=64,
        router=SoftmaxRouter.Config(num_experts=4, top_k=2),
    ).make()
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 64)


def test_moe_initializes_depth_and_aux_loss():
    model = MoE.Config(
        channels_in=3,
        depth_index=((2, 3),),
        router=SoftmaxRouter.Config(num_experts=4, top_k=2),
    ).make()

    assert model.depth_index == ((2, 3),)
    assert model._aux_loss.shape == ()
    assert model._aux_loss.dtype == torch.float32
    assert model._aux_loss.item() == 0.0
    assert "_aux_loss" not in model.state_dict()
    model.to(device=torch.device("meta"))
    assert model._aux_loss.device.type == "meta"


def test_moe_dispatch_forwards_expert_kwargs():
    model = MoE.Config(
        channels_in=2,
        router=SoftmaxRouter.Config(num_experts=2, top_k=2),
    ).make()
    model.experts[0] = _ScaleExpert()
    model.experts[1] = _ScaleExpert()
    x = torch.ones((3, 2))
    weights = torch.tensor([[0.25, 0.75], [0.5, 0.5], [0.75, 0.25]])
    indices = torch.tensor([[0, 1], [1, 0], [0, 1]])

    result = model._dispatch_routed(x, weights, indices, 3, scale=3)

    assert torch.equal(result, torch.full((3, 2), 3.0))


def test_moe_aux_loss_is_public_and_clears_on_eval() -> None:
    config = MoE.Config(channels_in=3)
    config.router = SoftmaxRouter.Config(num_experts=2, top_k=1)
    model = config.make()
    rows = torch.randn(2, 3)
    model(rows)
    assert model.aux_loss.item() > 0
    model.eval()
    model(rows)
    assert model.aux_loss.item() == 0
    assert not model.aux_loss.requires_grad


@pytest.mark.parametrize("shard", ["colwise", "rowwise"])
def test_moe_preserves_explicit_expert_shard(
    shard: Literal["colwise", "rowwise"],
) -> None:
    config = MoE.Config(channels_in=3)
    expert = SwiGLU.Config()
    expert.shard = shard
    config.expert = expert
    finalized = config.finalize()
    assert isinstance(finalized.expert, SwiGLU.Config)
    assert finalized.expert.shard == shard


def test_moe_aux_loss():
    m = MoE.Config(
        channels_in=64,
        router=SoftmaxRouter.Config(num_experts=4, top_k=2),
    ).make()
    m.train()
    x = torch.randn(2, 8, 64)
    m(x)
    assert m._aux_loss.item() > 0


def test_load_balance_loss_allocates_on_logits_device_and_dtype():
    model = MoE.Config(
        channels_in=3,
        router=SoftmaxRouter.Config(num_experts=4, top_k=2),
    ).make()
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]])
    indices = torch.tensor([[0, 2], [1, 3]])
    default_dtype = torch.get_default_dtype()
    try:
        # A buffer built at the default dtype would promote the loss to float64.
        torch.set_default_dtype(torch.float64)
        loss = model._load_balance_loss(logits, indices)
    finally:
        torch.set_default_dtype(default_dtype)

    assert loss.dtype == torch.float32
    on_meta = model._load_balance_loss(logits.to("meta"), indices.to("meta"))
    assert on_meta.device.type == "meta"


def test_load_balance_loss_uses_expert_frequency_and_mean_probability():
    model = MoE.Config(
        channels_in=3,
        aux_loss_weight=0.25,
        router=SoftmaxRouter.Config(num_experts=4, top_k=2),
    ).make()
    logits = torch.tensor(
        [[3.0, 0.0, -1.0, 2.0], [0.0, 2.0, 1.0, -2.0], [1.0, 0.0, 3.0, -1.0]],
    )
    indices = torch.tensor([[0, 2], [1, 2], [0, 3]])
    probabilities = logits.softmax(dim=-1)
    frequency = torch.tensor([2.0, 1.0, 2.0, 1.0]) / 6
    expected = 4 * (frequency * probabilities.mean(dim=0)).sum() * 0.25
    assert torch.equal(model._load_balance_loss(logits, indices), expected)


def test_moe_reset():
    m = MoE.Config(
        channels_in=64,
        router=SoftmaxRouter.Config(num_experts=4, top_k=2),
    ).make()
    m.reset_parameters()


def test_moe_forward_accepts_messages_and_rejects_positional_extras():
    m = MoE.Config(
        channels_in=64,
        router=SoftmaxRouter.Config(num_experts=4, top_k=2),
    ).make()
    x = torch.randn(2, 8, 64)
    assert m(x, key="val").shape == (2, 8, 64)
    with pytest.raises(TypeError):
        cast(Callable[..., object], m)(x, "extra")


def test_moe_channels_infer():
    assert MoE.Config(channels_in=64).finalize().channels_out == 64


def test_sort_dispatch_matches_mask_reference():
    """Sort-and-dispatch must be bit-identical to a mask-per-expert loop."""
    torch.manual_seed(0)
    m = MoE.Config(
        channels_in=32,
        router=SoftmaxRouter.Config(num_experts=6, top_k=3),
    ).make()
    m.eval()
    x = torch.randn(5, 3, 32)
    with torch.no_grad():
        fast = m(x)

    x_flat = x.reshape(-1, 32)
    with torch.no_grad():
        weights, indices, _ = m.router(x_flat)
    ref = torch.zeros_like(x_flat)
    for e in range(m.num_experts):
        mask = indices == e
        using = mask.any(dim=-1)
        if not using.any():
            continue
        w_e = (weights * mask.float()).sum(dim=-1, keepdim=True)[using]
        with torch.no_grad():
            ref[using] += w_e * m.experts[e](x_flat[using])
    ref = ref.reshape(x.shape)
    assert torch.equal(fast, ref)


def test_sigmoid_routing_shared_experts_and_bias():
    """Sigmoid + shared experts + correction bias (DSV3/Kimi-K2 config)."""
    m = MoE.Config(
        channels_in=32,
        router=SigmoidRouter.Config(num_experts=8, top_k=2, routed_scaling_factor=2.5),
        num_shared_experts=1,
    ).make()
    router = m.router
    assert isinstance(router, SigmoidRouter)
    assert router.scoring_func == "sigmoid"
    assert router.norm_topk_prob is True
    assert router.e_score_correction_bias is not None
    assert len(m.shared_experts) == 1
    x = torch.randn(2, 4, 32)
    assert m(x).shape == (2, 4, 32)


def test_moe_channels_out_differs_from_in():
    """MoE must support ``channels_out != channels_in``.

    Regression for MOE-CHANNELS-OUT (Issue#336): the dispatch buffer was
    allocated at ``channels_in`` width, so expert outputs of width
    ``channels_out`` could not be scattered back (shape mismatch crash).
    """
    m = MoE.Config(
        channels_in=8,
        channels_out=16,
        router=SoftmaxRouter.Config(num_experts=4, top_k=2),
    ).make()
    assert m(torch.randn(2, 3, 8)).shape == (2, 3, 16)


def test_moe_channels_out_with_shared_experts():
    """Shared experts also honor ``channels_out`` (DSV3-style projection)."""
    m = MoE.Config(
        channels_in=8,
        channels_out=16,
        router=SoftmaxRouter.Config(num_experts=4, top_k=2),
        num_shared_experts=1,
    ).make()
    assert m(torch.randn(2, 3, 8)).shape == (2, 3, 16)


def test_router_sigmoid_respects_explicit_norm_topk_prob():
    """Sigmoid routing must not clobber an explicit ``norm_topk_prob``.

    Regression for MOE-SIGMOID (Issue#336): ``finalize`` unconditionally
    set ``norm_topk_prob=True`` and ``use_correction_bias=True`` for
    sigmoid routing, silently overriding values the user supplied.
    """
    r = SigmoidRouter.Config(
        channels_in=8,
        num_experts=4,
        top_k=2,
        norm_topk_prob=False,
        use_correction_bias=False,
    ).make()
    assert r.norm_topk_prob is False
    assert r.e_score_correction_bias is None


def test_router_sigmoid_defaults_enable_norm_and_bias():
    """Sigmoid routing defaults ``norm_topk_prob`` and the bias on."""
    r = SigmoidRouter.Config(channels_in=8, num_experts=4, top_k=2).make()
    assert r.norm_topk_prob is True
    assert r.e_score_correction_bias is not None


def test_router_softmax_defaults_leave_weights_unnormalized():
    """Softmax already sums to 1, so its default skips the renormalization."""
    r = SoftmaxRouter.Config(channels_in=8, num_experts=4, top_k=2).make()
    assert r.norm_topk_prob is False
    assert "e_score_correction_bias" not in dict(r.named_buffers())


def test_moe_aux_loss_is_plain_and_moves_with_module():
    m = MoE.Config(
        channels_in=8,
        router=SoftmaxRouter.Config(num_experts=4, top_k=2),
    ).make()
    assert "_aux_loss" not in dict(m.named_buffers())
    assert "_aux_loss" not in m.state_dict()
    m.to(device=torch.device("meta"))
    assert m._aux_loss.device.type == "meta"


def test_moe_reset_parameters_reinitializes_aux_loss():
    """``reset_parameters`` must restore the non-persistent scratch tensor."""
    m = MoE.Config(
        channels_in=8,
        router=SoftmaxRouter.Config(num_experts=4, top_k=2),
    ).make()
    with torch.no_grad():
        m._aux_loss.fill_(float("nan"))
    m.reset_parameters()
    assert torch.isfinite(m._aux_loss).all()


def test_group_topk_masks_inactive_groups():
    """8 experts / 2 groups / topk_group=1 keeps only one group alive."""
    m = MoE.Config(
        channels_in=32,
        router=SigmoidRouter.Config(num_experts=8, top_k=1, n_group=2, topk_group=1),
    ).make()
    assert isinstance(m.router, SigmoidRouter)
    bias = m.router.e_score_correction_bias
    assert bias is not None
    with torch.no_grad():
        bias.zero_()
        bias[0] = 1e3
    x = torch.randn(8, 32)
    _, indices, _ = m.router(x)
    assert ((indices >= 0) & (indices < 4)).all()


def test_group_topk_uses_the_two_largest_scores_per_group():
    router = SigmoidRouter.Config(
        channels_in=3,
        num_experts=6,
        top_k=1,
        n_group=2,
        topk_group=1,
    ).make()
    selection = torch.tensor(
        [[9.0, 8.0, 0.0, 7.0, 6.0, 5.0], [9.0, 0.0, 0.0, 8.0, 7.0, 6.0]],
    )

    masked = router._mask_inactive_groups(selection)

    assert torch.equal(
        masked,
        torch.tensor(
            [
                [9.0, 8.0, 0.0, -float("inf"), -float("inf"), -float("inf")],
                [-float("inf"), -float("inf"), -float("inf"), 8.0, 7.0, 6.0],
            ],
        ),
    )


def test_router_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="router",
        config=SoftmaxRouter.Config(channels_in=4, num_experts=2, top_k=1),
    )


def test_sigmoid_router_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="sigmoid_router",
        config=SigmoidRouter.Config(channels_in=4, num_experts=2, top_k=1),
    )


def test_moe_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="moe",
        config=MoE.Config(
            channels_in=4,
            router=SoftmaxRouter.Config(num_experts=2, top_k=1),
        ),
    )


@pytest.mark.parametrize("device", bfb_devices(), ids=str)
def test_router_bfb(device: str, regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="router",
        build_module=lambda: (
            SoftmaxRouter.Config(channels_in=4, num_experts=2, top_k=1)
            .make()
            .to(device)
        ),
        build_input=lambda: move_to_device(weyl_randn(2, 4), device),
        seed=0,
        run=_first_tensor,
    )


@pytest.mark.parametrize("device", bfb_devices(), ids=str)
def test_moe_bfb(device: str, regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="moe",
        build_module=lambda: (
            MoE.Config(
                channels_in=4,
                router=SoftmaxRouter.Config(num_experts=2, top_k=1),
                # The expert retains a two-channel gated projection.
                expert=SwiGLU.Config(channels_hidden=2, round_to=1),
            )
            .make()
            .to(device)
        ),
        build_input=lambda: move_to_device(weyl_randn(3, 2, 4), device),
        seed=0,
        run=_first_tensor,
    )


@pytest.mark.parametrize(
    "config",
    [
        SoftmaxRouter.Config(channels_in=8, num_experts=4, top_k=2),
        SigmoidRouter.Config(channels_in=8, num_experts=4, top_k=2),
    ],
    ids=["softmax", "sigmoid"],
)
def test_router_is_placed_and_traces(config: Router.Config) -> None:
    module = config.make()
    inputs = torch.randn(3, 8, requires_grad=True)
    assert cost(config, inputs).params == sum(p.numel() for p in module.parameters())


def test_moe_is_placed_and_traces() -> None:
    config = MoE.Config()
    config.channels_in = 4
    router = config.router = SoftmaxRouter.Config()
    router.num_experts = 2
    router.top_k = 1
    expert = config.expert = SwiGLU.Config()
    expert.channels_hidden = 3
    expert.round_to = 1
    module = config.make()
    inputs = torch.randn(2, 3, 4, requires_grad=True)
    assert cost(config, inputs).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(
        module,
        inputs,
        _with_a_closed_gate,
        unchecked=Unchecked(
            operation="aten::unique_consecutive",
            reason="MoE sorts realized route rows into expert groups.",
        ),
    )


class _Probe(nn.Module):
    """An expert that infers nothing and passes its input through."""

    class Config(Fig["_Probe"]):
        channels_in: int = -1
        """Width a parent pushes in."""

        channels_out: int = -1
        """Width a parent pushes out."""

        depth_index: DepthIndex = ()
        """Stack position a parent pushes down."""

    def reset_parameters(self) -> None:
        pass

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return x


def test_a_moe_built_on_meta_moves_once_its_weights_are_assigned() -> None:
    """``Qwen3.from_checkpoint`` builds on meta and assigns the checkpoint's weights;
    the move after must not try to copy a meta auxiliary loss.
    """
    config = MoE.Config()
    config.channels_in = 4
    with torch.device("meta"):
        meta = config.make()
    real = config.make()
    meta.load_state_dict(real.state_dict(), assign=True)
    moved = meta.to(torch.float64)
    assert moved.aux_loss.device.type == "cpu"
    assert moved.aux_loss.dtype == torch.float64


def test_moe_finalize_sizes_and_places_both_expert_templates() -> None:
    config = MoE.Config()
    config.channels_in = 4
    config.channels_out = 6
    config.depth_index = ((1, 3),)
    expert = config.expert = _Probe.Config()
    shared = config.shared_expert = _Probe.Config()
    config.finalize()
    assert config.router.channels_in == 4
    assert (expert.channels_in, expert.channels_out) == (4, 6)
    assert (shared.channels_in, shared.channels_out) == (4, 6)
    assert expert.depth_index == shared.depth_index == ((1, 3),)


@pytest.mark.parametrize(
    ("name", "protocol", "value"),
    [
        ("channels_in", "ChannelsIn", 4),
        ("channels_out", "ChannelsOut", 6),
        ("depth_index", "HasDepthIndex", ((1, 3),)),
    ],
)
def test_moe_finalize_rejects_an_expert_whose_declared_field_is_unset(
    name: str,
    protocol: str,
    value: object,
) -> None:
    config = MoE.Config()
    config.channels_in = 4
    config.channels_out = 6
    config.depth_index = ((1, 3),)
    expert = config.expert = _Probe.Config()
    if name == "channels_in":
        del expert.channels_in
    elif name == "channels_out":
        del expert.channels_out
    else:
        del expert.depth_index
    message = (
        f" satisfies {protocol} but has no attribute {name!r}; "
        f"cannot propagate value {value!r}."
    )
    with pytest.raises(AttributeError, match=re.escape(message) + "$"):
        config.finalize()


@pytest.mark.parametrize(
    ("top_k", "n_group", "message"),
    [
        (
            5,
            2,
            (
                r"^top_k=5 exceeds the 4 experts eligible after grouped routing "
                r"\(topk_group=1 groups of 4\)\.$"
            ),
        ),
        (9, 1, r"^top_k=9 must satisfy 1 <= top_k <= num_experts=8\.$"),
    ],
)
def test_sigmoid_router_limits_top_k_by_the_groups_it_keeps(
    top_k: int,
    n_group: int,
    message: str,
) -> None:
    config = SigmoidRouter.Config()
    config.channels_in = 4
    config.top_k = top_k
    config.n_group = n_group
    with pytest.raises(ValueError, match=message):
        config.make()


def test_sigmoid_router_accepts_top_k_equal_to_the_eligible_experts() -> None:
    config = SigmoidRouter.Config()
    config.channels_in = 4
    config.top_k = 4
    config.n_group = 2
    assert config.make().top_k == 4


class _CountingKernel:
    """Answers 3 for every feature, and records the experts each bind hands it."""

    class Config(Fig["_CountingKernel"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        self.bound: list[nn.ModuleList] = []
        self.kwargs: dict[str, object] = {}

    def bind(self, experts: nn.ModuleList, /) -> None:
        self.bound.append(experts)

    def __call__(
        self,
        x: Tensor,
        weights: Tensor,
        indices: Tensor,
        /,
        **kwargs: object,
    ) -> Tensor:
        assert weights.shape == indices.shape == (x.shape[0], 2)
        self.kwargs = kwargs
        return torch.full_like(x, 3.0)


def test_a_kernel_runs_the_experts_and_is_bound_on_every_change_of_their_weights() -> (
    None
):
    config = MoE.Config(channels_in=5, channels_out=5)
    config.router = SoftmaxRouter.Config(num_experts=4, top_k=2)
    config.experts_kernel = _CountingKernel.Config()
    moe = config.make()
    kernel = moe.experts_kernel
    assert isinstance(kernel, _CountingKernel)
    assert kernel.bound == [moe.experts]
    moe.to(torch.float64)
    assert kernel.bound == [moe.experts] * 2
    moe.load_state_dict(moe.state_dict())
    assert kernel.bound == [moe.experts] * 3
    copied = copy.deepcopy(moe)
    copied_kernel = copied.experts_kernel
    assert isinstance(copied_kernel, _CountingKernel)
    assert copied_kernel.bound == [copied.experts] * 4
    assert kernel.bound == [moe.experts] * 3
    x = torch.randn(3, 2, 5, dtype=torch.float64)
    assert torch.equal(moe(x, note="sent"), torch.full_like(x, 3.0))
    assert kernel.kwargs == {"note": "sent"}


def _with_a_closed_gate(module: torch.nn.Module, value: object) -> Tensor:
    """Zero the router's gate, so every row ties and routes to the first expert."""
    assert isinstance(module, MoE)
    assert isinstance(module.router, Router)
    assert isinstance(value, Tensor)
    with torch.no_grad():
        module.router.gate.weight.zero_()
    return module(value)


def _first_tensor(module: torch.nn.Module, value: object) -> Tensor:
    """Call a module after narrowing the harness input to its tensor contract."""
    assert isinstance(value, Tensor)
    assert isinstance(module, (MoE, Router))
    return first_tensor(module(value))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
