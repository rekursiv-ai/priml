"""Tests for the fused routed experts, interpreted on the CPU."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import copy
import dataclasses
import functools

from torch import Tensor
from torch.nn import functional

import pytest
import torch

from priml.model import moe_kernel
from priml.model.lora import LoraLinear
from priml.model.moe import MoE, SoftmaxRouter
from priml.model.moe_kernel import AlignTiles, ExpertsTiles, MatmulTiles
from priml.model.swiglu import SwiGLU
from priml.testing.devices import OnCuda
from priml.testing.golden import assert_pprint_golden
from priml.testing.triton_interpreter import triton_interpreter


if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize(
    ("most_alone", "num_warps", "grids"),
    [(14, 16, [(1,)]), (13, 2, [(2,), (1,), (2,)])],
)
def test_align_launches_alone_up_to_its_most_pairs_and_split_past_them(
    monkeypatch: pytest.MonkeyPatch,
    *,
    most_alone: int,
    num_warps: int,
    grids: list[tuple[int, ...]],
) -> None:
    """14 pairs, 8 a program: one program takes them all, or two count and two place.
    A program alone counts in registers, so it is handed its cursor as the counts.
    """
    launches = _Launches()
    monkeypatch.setattr(moe_kernel, "_kernels", lambda: launches)
    moe_kernel._aligned(
        torch.zeros(7, 2, dtype=torch.long),
        num_experts=5,
        block_m=16,
        align=AlignTiles(
            block=8,
            pairs=most_alone,
            block_name=64,
            num_warps=16,
            num_warps_split=2,
        ),
    )
    assert [launch.grid for launch in launches.made] == grids
    layout = launches.made[len(grids) // 2]
    alone = len(grids) == 1
    assert layout.kwargs["place"] is alone
    assert layout.kwargs["num_warps"] == num_warps
    assert (layout.kwargs["chunk"], layout.kwargs["chunk_name"]) == (8, 64)
    _, counts, *outputs = layout.args
    assert (counts is outputs[-1]) is alone
    assert [cast(Tensor, x).dtype for x in (counts, *outputs)] == [torch.int32] * 5


@torch.no_grad()
def test_align_lays_each_experts_pairs_in_whole_blocks() -> None:
    """Ten pairs over six experts, blocks of two: experts 2 and 4 get none, expert 5
    one, padded; the rows past the used ones and the padding rows hold the pair
    count.
    """
    ids = torch.tensor([[3, 0], [3, 1], [0, 3], [5, 3], [1, 0]])
    with triton_interpreter(moe_kernel._kernels):
        pairs, experts, used = moe_kernel._aligned(
            ids,
            num_experts=6,
            block_m=2,
            align=AlignTiles(block=16),
        )
    pad = 10
    runs = [
        cast(Sequence[int], pairs[start:end].tolist())
        for start, end in ((0, 4), (4, 6), (6, 10), (10, 12))
    ]
    assert [sorted(run) for run in runs] == [
        [1, 4, 9, pad],
        [3, 8],
        [0, 2, 5, 7],
        [6, pad],
    ]
    assert pairs[12:].tolist() == [pad] * 10
    assert experts[:6].tolist() == [0, 0, 1, 3, 3, 5]
    assert used.tolist() == [12]


@pytest.mark.parametrize("align_pairs", [4_096, 100])
@torch.no_grad()
def test_align_places_every_pair_in_its_experts_run(*, align_pairs: int) -> None:
    """300 pairs over seven experts, grouped by one program or, past 100 pairs, by a
    counting, a layout and a placing launch.
    """
    torch.manual_seed(0)
    ids = torch.randint(7, (100, 3))
    with triton_interpreter(moe_kernel._kernels):
        pairs, experts, used = moe_kernel._aligned(
            ids,
            num_experts=7,
            block_m=16,
            align=AlignTiles(block=128, pairs=align_pairs),
        )
    flat = ids.flatten()
    row = 0
    expected_experts: list[int] = []
    for expert in range(7):
        members = cast(Sequence[int], (flat == expert).nonzero().flatten().tolist())
        padded = -(-len(members) // 16) * 16
        run = cast(Sequence[int], pairs[row : row + padded].tolist())
        assert sorted(run) == [*members, *[300] * (padded - len(members))]
        expected_experts += [expert] * (padded // 16)
        row += padded
    assert used.tolist() == [row]
    assert experts[: row // 16].tolist() == expected_experts
    assert set(pairs[row:].tolist()) == {300}


@pytest.mark.parametrize(
    ("tokens", "block_m"),
    [(3, 16), (4, 16), (5, 32), (6, 32), (7, 64), (9, 64)],
)
def test_a_step_launches_with_the_first_tiles_that_serve_its_tokens(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tokens: int,
    block_m: int,
) -> None:
    """Tiles for up to four tokens, up to six, then up to eight, which serve any more."""
    launch = Mock(return_value=torch.zeros(tokens, 3))
    monkeypatch.setattr(moe_kernel, "_launch", launch)
    config = moe_kernel.FusedExperts.Config()
    small = MatmulTiles(block_n=8, block_k=32, num_warps=2, num_stages=4)
    large = MatmulTiles(block_n=16, block_k=64, num_warps=8, num_stages=3)
    config.tiles = [
        ExpertsTiles(max_tokens=4, block_m=16, up=small, down=large),
        ExpertsTiles(max_tokens=6, block_m=32, up=large, down=small, descriptors=True),
        ExpertsTiles(max_tokens=8, block_m=64, up=large, down=small),
    ]
    config.align = AlignTiles(
        block=64,
        pairs=100,
        block_name=256,
        num_warps=16,
        num_warps_split=2,
    )
    config.combine_block = 256
    kernel = config.make()
    kernel.bind(_moe().experts)
    kernel(torch.zeros(tokens, 48), torch.zeros(tokens, 2), torch.zeros(tokens, 2))
    assert launch.call_args.kwargs == {
        "block_m": block_m,
        "up": small if block_m == 16 else large,
        "down": large if block_m == 16 else small,
        "descriptors": block_m == 32,
        "align": config.align,
        "combine_block": 256,
    }


@pytest.mark.parametrize("name", ["block_m", "block_n", "block_k", "num_warps"])
@pytest.mark.parametrize("matmul", ["up", "down"])
def test_a_tile_no_launch_can_take_is_refused(*, name: str, matmul: str) -> None:
    config = moe_kernel.FusedExperts.Config()
    tiles = config.tiles[1]
    if name == "block_m":
        tiles.block_m = 24
    else:
        setattr({"up": tiles.up, "down": tiles.down}[matmul], name, 24)
    with pytest.raises(ValueError, match=f"^{name} must be a positive power of two"):
        config.make()


@pytest.mark.parametrize(
    "name",
    ["block", "block_name", "num_warps", "num_warps_split"],
)
def test_an_align_no_launch_can_take_is_refused(name: str) -> None:
    config = moe_kernel.FusedExperts.Config()
    setattr(config.align, name, 24)
    with pytest.raises(ValueError, match=f"^{name} must be a positive power of two"):
        config.make()


def test_a_combine_no_launch_can_take_is_refused() -> None:
    config = moe_kernel.FusedExperts.Config()
    config.combine_block = 1_000
    with pytest.raises(ValueError, match=r"^combine_block must be a positive power"):
        config.make()


@pytest.mark.parametrize("matmul", ["up", "down"])
def test_a_matmul_without_a_stage_is_refused(matmul: str) -> None:
    config = moe_kernel.FusedExperts.Config()
    tiles = config.tiles[1]
    sizes = {"up": tiles.up, "down": tiles.down}[matmul]
    sizes.num_stages = 1
    config.make()
    sizes.num_stages = 0
    with pytest.raises(ValueError, match="num_stages must be positive; got 0"):
        config.make()


def test_an_align_of_no_pairs_is_refused() -> None:
    config = moe_kernel.FusedExperts.Config()
    config.align.pairs = 1
    config.make()
    config.align.pairs = 0
    with pytest.raises(ValueError, match=r"align\.pairs must be positive; got 0"):
        config.make()


def test_tiles_that_are_missing_or_out_of_order_are_refused() -> None:
    """The first tiles that hold a step serve it, so later smaller ones never would."""
    config = moe_kernel.FusedExperts.Config()
    config.tiles = config.tiles[::-1]
    with pytest.raises(ValueError, match="tiles must be ordered by max_tokens"):
        config.make()
    config.tiles = []
    with pytest.raises(ValueError, match="tiles must not be empty"):
        config.make()


def test_fused_experts_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="fused_experts",
        config=moe_kernel.FusedExperts.Config(),
    )


def test_an_unbound_kernel_refuses_a_step() -> None:
    kernel = moe_kernel.FusedExperts.Config().make()
    with pytest.raises(RuntimeError, match="bind was not called"):
        kernel(torch.zeros(2, 3), torch.zeros(2, 4), torch.zeros(2, 4))


@pytest.mark.parametrize(
    ("limit", "stages"),
    [(None, 4), (232_448, 4), (110_592, 4), (101_376, 3), (36_864, 2), (1, 1)],
)
def test_stages_shrink_until_the_shared_memory_holds_them(
    *,
    limit: int | None,
    stages: int,
) -> None:
    """Four stages of a 16-row tile and two 64-column weight tiles, 128 deep, in
    bfloat16: 36,864 bytes a stage, three kept, 110,592 bytes; an RTX 5090 allows
    101,376, an H200 232,448.
    """
    matmul = MatmulTiles(block_n=64, block_k=128, num_warps=4, num_stages=4)
    fitted = moe_kernel._stages(
        matmul,
        block_m=16,
        weight_tiles=2,
        element_size=2,
        limit=limit,
    )
    assert fitted == stages


@pytest.mark.parametrize("descriptors", [False, True])
@pytest.mark.parametrize(("limit", "stages"), [(None, 4), (9_000, 3)])
def test_each_matmul_launches_with_its_own_tiles(
    monkeypatch: pytest.MonkeyPatch,
    *,
    descriptors: bool,
    limit: int | None,
    stages: int,
) -> None:
    """Five experts, 48 features, 40 hidden, in float32. A stage holds 16 rows beside
    two 8-column weight tiles going up and one of 16 going down, 32 deep: 4,096
    bytes each, so a device allowing 9,000 keeps two and launches three stages.
    """
    launches = _Launches()
    monkeypatch.setattr(moe_kernel, "_kernels", lambda: launches)
    monkeypatch.setattr(
        moe_kernel,
        "TensorDescriptor",
        SimpleNamespace(from_tensor=_described),
    )
    # spellchecker:ignore-next-line -- torch's name for the per-block limit.
    properties = Mock(return_value=SimpleNamespace(shared_memory_per_block_optin=limit))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    x = torch.zeros(7, 48)
    if limit is not None:
        x = x.as_subclass(OnCuda)
    moe_kernel._launch(
        x,
        torch.zeros(5, 2 * 40, 48),
        torch.zeros(5, 48, 40),
        torch.zeros(7, 2),
        torch.zeros(7, 2, dtype=torch.long),
        block_m=16,
        up=MatmulTiles(block_n=8, block_k=32, num_warps=2, num_stages=4),
        down=MatmulTiles(block_n=16, block_k=32, num_warps=8, num_stages=4),
        descriptors=descriptors,
        align=AlignTiles(block=64, pairs=100),
        combine_block=32,
    )
    layout, up, down, combine = launches.made
    assert layout.kwargs["num_experts"] == 5
    assert (up.grid, down.grid, combine.grid) == ((5, 6), (3, 6), (7, 2))
    sizes = {"count": 14, "hidden": 48, "width": 40, "block_m": 16, "block_k": 32}
    sizes |= {"num_stages": stages}
    assert _numbers(up) == sizes | {"top_k": 2, "block_n": 8, "num_warps": 2}
    assert _numbers(down) == sizes | {"block_n": 16, "num_warps": 8}
    assert _numbers(combine) == {"hidden": 48, "top_k": 2, "span": 32}
    # 14 pairs lie in 6 blocks of 16 rows, 96: one for each expert and one more.
    described = (
        ((5 * 80, 48, 8, 32), (6 * 16, 40, 16, 32), (5 * 48, 40, 16, 32))
        if descriptors
        else (None, None, None)
    )
    runs = [(96,), (6,), (1,)]
    assert _shapes(up) == [(7, 48), (5, 80, 48), described[0], *runs, (96, 40)]
    assert _shapes(down) == [
        (96, 40),
        described[1],
        (5, 48, 40),
        described[2],
        *runs,
        (14, 48),
    ]
    assert _shapes(combine) == [(14, 48), (7, 2), (7, 48)]
    assert [call.args for call in properties.call_args_list] == (
        [] if limit is None else [(torch.device("cuda", 0),)]
    )


@pytest.mark.parametrize("descriptors", [False, True])
@torch.no_grad()
def test_experts_match_the_moe_loop(*, descriptors: bool) -> None:
    """Seven tokens to two of five experts each, in float32; expert 4 gets none, and
    the widths (48 in, 40 hidden) leave partial tiles on every axis, whether the
    weight tiles load through pointers or through tensor descriptors.
    """
    moe = _moe()
    x = torch.randn(7, 48)
    weights, ids, _ = moe.router(x)
    ids[:, 0] = torch.tensor([0, 1, 2, 3, 0, 1, 2])
    ids[:, 1] = torch.tensor([3, 2, 1, 0, 1, 3, 0])
    expected = moe._dispatch_routed(x, weights, ids, 7)
    w13, w2 = _stacked(moe)
    with triton_interpreter(moe_kernel._kernels):
        out = moe_kernel._launch(
            x,
            w13,
            w2,
            weights.contiguous(),
            ids,
            block_m=16,
            up=MatmulTiles(block_n=32, block_k=32, num_warps=4, num_stages=3),
            down=MatmulTiles(block_n=32, block_k=32, num_warps=4, num_stages=3),
            descriptors=descriptors,
            align=AlignTiles(block=64, pairs=100),
            combine_block=32,
        )
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_the_default_tiles_return_xs_dtype() -> None:
    """In bfloat16: SwiGLU rounds its projections first."""
    moe = _moe().to(torch.bfloat16)
    x = torch.randn(3, 48, dtype=torch.bfloat16)
    weights, ids, _ = moe.router(x)
    expected = moe._dispatch_routed(x, weights, ids, 3).float()
    with triton_interpreter(moe_kernel._kernels):
        out = _bound(moe)(x, weights, ids)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), expected, rtol=1.6e-2, atol=1e-3)


def test_the_fake_declares_a_contiguous_output_like_x() -> None:
    x = torch.empty(4, 3).t()
    out = moe_kernel._fused_experts_fake(
        x,
        torch.empty(2, 6, 4),
        torch.empty(2, 4, 3),
        torch.empty(3, 2),
        torch.empty(3, 2, dtype=torch.long),
        block_m=16,
        up=[8, 32, 2, 4],
        down=[8, 32, 2, 4],
        descriptors=False,
        align=[64, 100, 128, 32, 4],
        combine_block=32,
    )
    assert out.shape == x.shape
    assert out.is_contiguous()


@pytest.mark.parametrize("shared", [0, 1])
@torch.no_grad()
def test_the_kernel_slot_matches_the_loop_from_the_same_state_dict(
    *,
    shared: int,
) -> None:
    """``MoE`` with ``FusedExperts`` and ``FusedSoftmaxRouter`` loads the looping
    ``MoE``'s state dict by its names and returns the same, a shared expert added on
    top.
    """
    config = _moe_config()
    config.num_shared_experts = shared
    torch.manual_seed(0)
    moe = config.make().eval()
    for parameter in moe.parameters():
        parameter.normal_(std=cast(float, 48**-0.5))
    fused = _fused_config(config).make().eval()
    fused.load_state_dict(moe.state_dict())
    x = torch.randn(7, 48)
    with triton_interpreter(moe_kernel._kernels):
        out = fused(x)
    torch.testing.assert_close(out, moe(x), rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_the_experts_stay_views_of_the_stacks_after_a_move() -> None:
    """A move replaces every parameter; ``MoE`` binds the kernel again, so a state
    dict loaded after the move reaches the kernel's stacks. A frozen expert stays so.
    """
    moe = _moe()
    fused = _fused_config(_moe_config()).make()
    fused.experts[3].requires_grad_(False)
    fused.to(torch.bfloat16)
    fused.load_state_dict(moe.state_dict())
    frozen = [not p.requires_grad for p in fused.experts.parameters()]
    assert frozen == [index == 3 for index in range(5) for _ in range(2)]
    kernel = fused.experts_kernel
    assert isinstance(kernel, moe_kernel.FusedExperts)
    assert kernel._stacks is not None
    w13, w2 = kernel._stacks
    expert = fused.experts[3]
    assert isinstance(expert, SwiGLU)
    assert w13.dtype == torch.bfloat16
    assert expert.up_proj.weight.data_ptr() == w13[3].data_ptr()
    assert expert.down_proj.weight.data_ptr() == w2[3].data_ptr()
    assert torch.equal(w13[3], moe.state_dict()["experts.3.up_proj.weight"].bfloat16())


@torch.no_grad()
def test_an_assigning_load_rebinds_the_kernel() -> None:
    """``Qwen3.from_checkpoint`` builds on meta and assigns the checkpoint's tensors,
    which replaces every expert weight; ``MoE`` binds the kernel again after the load.
    """
    moe = _moe()
    with torch.device("meta"):
        fused = _fused_config(_moe_config()).make()
    fused.load_state_dict(moe.state_dict(), assign=True)
    kernel = fused.experts_kernel
    assert isinstance(kernel, moe_kernel.FusedExperts)
    assert kernel._stacks is not None
    w13, w2 = kernel._stacks
    expert = fused.experts[3]
    assert isinstance(expert, SwiGLU)
    assert expert.up_proj.weight.data_ptr() == w13[3].data_ptr()
    assert expert.down_proj.weight.data_ptr() == w2[3].data_ptr()
    assert torch.equal(w2[3], moe.state_dict()["experts.3.down_proj.weight"])


def test_the_kernel_refuses_an_expert_it_does_not_compute() -> None:
    config = _moe_config()
    assert isinstance(config.expert, SwiGLU.Config)
    config.expert.bias = True
    config.experts_kernel = moe_kernel.FusedExperts.Config()
    with pytest.raises(ValueError, match="without bias"):
        config.make()


@pytest.mark.parametrize("projection", ["up_proj", "down_proj"])
def test_the_kernel_refuses_an_expert_with_an_adapter(projection: str) -> None:
    """It reads weights alone, so an adapter's trained update would be dropped."""
    config = _moe_config()
    setattr(config.expert, projection, LoraLinear.Config())
    config.experts_kernel = moe_kernel.FusedExperts.Config()
    with pytest.raises(ValueError, match="plain Linear"):
        config.make()


def test_the_kernel_refuses_experts_that_change_the_width() -> None:
    """The down kernel strides its weights and rows by the input's width."""
    config = _moe_config()
    config.channels_out = 32
    config.experts_kernel = moe_kernel.FusedExperts.Config()
    with pytest.raises(ValueError, match="48 features in and 32 out"):
        config.make()


@torch.no_grad()
def test_a_deep_copys_kernel_reads_the_copys_weights() -> None:
    """A deep copy clones each parameter apart from the stacks it was a view of."""
    fused = _fused_config(_moe_config()).make()
    copied = copy.deepcopy(fused)
    kernels = [fused.experts_kernel, copied.experts_kernel]
    for moe, kernel in zip((fused, copied), kernels, strict=True):
        assert isinstance(kernel, moe_kernel.FusedExperts)
        assert kernel._stacks is not None
        w13, w2 = kernel._stacks
        expert = moe.experts[3]
        assert isinstance(expert, SwiGLU)
        assert expert.up_proj.weight.data_ptr() == w13[3].data_ptr()
        assert expert.down_proj.weight.data_ptr() == w2[3].data_ptr()
    assert kernels[0] is not kernels[1]


def test_the_fused_router_refuses_a_jitter_it_would_not_apply() -> None:
    config = moe_kernel.FusedSoftmaxRouter.Config()
    config.channels_in = 5
    config.jitter_noise = 0.5
    with pytest.raises(ValueError, match="applies no jitter"):
        config.make()


@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_the_route_picks_as_the_softmax_router_does(
    *,
    renormalize: bool,
    dtype: torch.dtype,
) -> None:
    """Five rows over 20 experts, the third row all ties: its top three are the
    lowest experts, as ``torch.topk`` keeps them on a GPU (its CPU kernel breaks ties
    otherwise, so that row is checked on its own).
    """
    torch.manual_seed(0)
    router = SoftmaxRouter.Config()
    router.channels_in = 5
    router.num_experts = 20
    router.top_k = 3
    router.norm_topk_prob = renormalize
    reference = router.make().to(dtype)
    logits = torch.randn(5, 20, dtype=dtype)
    logits[2] = 0.5
    with triton_interpreter(moe_kernel._kernels):
        weights, ids = moe_kernel._softmax_top_k(
            logits,
            top_k=3,
            renormalize=renormalize,
        )
    # The identity's rows pick the gate's columns: it returns ``logits`` exactly.
    reference.gate.weight.copy_(logits.T)
    expected_weights, expected_ids, _ = reference(torch.eye(5, dtype=dtype))
    distinct = [0, 1, 3, 4]
    assert torch.equal(ids[distinct], expected_ids[distinct])
    assert ids[2].tolist() == [0, 1, 2]
    assert weights.dtype == dtype
    if dtype == torch.bfloat16:
        assert torch.equal(weights, expected_weights)
    else:
        torch.testing.assert_close(weights, expected_weights)


def test_the_route_fake_declares_its_two_outputs() -> None:
    weights, ids = moe_kernel._softmax_top_k_fake(
        torch.empty(4, 6),
        top_k=3,
        renormalize=True,
    )
    assert (weights.shape, weights.dtype) == ((4, 3), torch.float32)
    assert (ids.shape, ids.dtype) == ((4, 3), torch.long)


@pytest.mark.gpu_triton
@pytest.mark.filterwarnings(
    "ignore:Synchronization debug mode is a prototype:UserWarning",
)
@torch.no_grad()
def test_experts_match_the_loop_in_one_cuda_graph_without_a_host_sync() -> None:
    """Qwen3-30B-A3B's widths, 64 tokens in bfloat16: a captured replay reads no
    routing on the host and matches the loop to bfloat16's rounding.
    """
    torch.manual_seed(0)
    moe = _moe(hidden=2048, width=768, experts=128, top_k=8).cuda().to(torch.bfloat16)
    x = torch.randn(64, 2048, device="cuda", dtype=torch.bfloat16)
    weights, ids, _ = moe.router(x)
    weights = weights.contiguous()
    expected = moe._dispatch_routed(x, weights, ids, 64).float()
    kernel = _bound(moe)
    kernel(x, weights, ids)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.cuda.graph(graph):
            out = kernel(x, weights, ids)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    graph.replay()
    error = (out.float() - expected).norm() / expected.norm()
    assert error < 1e-2
    first = out.clone()
    graph.replay()
    assert torch.equal(out, first)
    assert torch.equal(kernel(x, weights, ids), first)


@pytest.mark.gpu_triton
@torch.no_grad()
def test_experts_equal_hugging_faces_grouped_mm_bitwise_on_hopper() -> None:
    """On an H200, 1 to 256 tokens matched grouped_mm bit for bit (job 60953); an RTX
    5090's grouped_mm rounds otherwise.
    """
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("grouped_mm's arithmetic is Hopper's here.")
    torch.manual_seed(0)
    moe = _moe(hidden=2048, width=768, experts=128, top_k=8).cuda().to(torch.bfloat16)
    x = torch.randn(64, 2048, device="cuda", dtype=torch.bfloat16)
    weights, ids, _ = moe.router(x)
    weights = weights.contiguous()
    out = _bound(moe)(x, weights, ids)
    assert torch.equal(out, _grouped(x, *_stacked(moe), weights, ids))


@pytest.mark.gpu_triton
@torch.no_grad()
def test_descriptor_loads_equal_pointer_loads_bitwise() -> None:
    """Qwen3-30B-A3B's widths, 1,024 tokens in bfloat16: the same tiles read through
    tensor descriptors give the pointer loads' output bit for bit.
    """
    torch.manual_seed(0)
    moe = _moe(hidden=2048, width=768, experts=128, top_k=8).cuda().to(torch.bfloat16)
    x = torch.randn(1_024, 2048, device="cuda", dtype=torch.bfloat16)
    weights, ids, _ = moe.router(x)
    config = moe_kernel.FusedExperts.Config()
    (tiles,) = config.tiles = [t for t in config.tiles if t.max_tokens == 4_096]
    assert tiles.descriptors
    through_descriptors = _bound(moe, config)(x, weights, ids)
    tiles.descriptors = False
    assert torch.equal(_bound(moe, config)(x, weights, ids), through_descriptors)


@pytest.mark.gpu_triton
@torch.no_grad()
def test_the_route_picks_as_the_softmax_router_does_on_a_gpu() -> None:
    """Qwen3-30B-A3B's router, 4,096 rows over 128 experts in bfloat16: the same
    weights in the same slots as ``SoftmaxRouter``, and in every slot an expert of the
    same rounded probability. Where probabilities tie (17% of rows on an RTX 5090)
    ``torch.topk`` orders the tied experts as its sort leaves them and the kernel
    lowest first, so only the expert ids may differ, and only among ties.
    """
    torch.manual_seed(0)
    router = SoftmaxRouter.Config()
    router.channels_in = 128
    router.num_experts = 128
    router.top_k = 8
    router.norm_topk_prob = True
    reference = router.make().cuda().to(torch.bfloat16)
    reference.gate.weight.copy_(torch.eye(128, device="cuda", dtype=torch.bfloat16))
    logits = 2 * torch.randn(4_096, 128, device="cuda", dtype=torch.bfloat16)
    logits[0] = 0.25
    expected_weights, expected_ids, _ = reference(logits)
    weights, ids = moe_kernel._softmax_top_k(logits, top_k=8, renormalize=True)
    assert ids[0].tolist() == list(range(8))
    assert torch.equal(weights, expected_weights)
    probabilities = logits.softmax(dim=-1)
    assert torch.equal(
        probabilities.gather(-1, ids),
        probabilities.gather(-1, expected_ids),
    )


@pytest.mark.gpu_triton
@torch.no_grad()
def test_four_layers_back_to_back_replay_bitwise_alike() -> None:
    """Qwen3-30B-A3B's widths, four layers' experts in one graph at 64 and 1,024
    tokens, replayed 100 times: every replay equals the first bit for bit, and each
    layer matches its loop to bfloat16's rounding.
    """
    moes = [
        _moe(hidden=2048, width=768, experts=128, top_k=8).cuda().to(torch.bfloat16)
        for _ in range(4)
    ]
    kernels = [_bound(moe) for moe in moes]
    for tokens in (64, 1_024):
        torch.manual_seed(tokens)
        x = torch.randn(tokens, 2048, device="cuda", dtype=torch.bfloat16)
        routes = list[tuple[Tensor, Tensor]]()
        for moe in moes:
            weights, ids, _ = moe.router(x)
            routes.append((weights.contiguous(), ids))
        for kernel, (weights, ids) in zip(kernels, routes, strict=True):
            kernel(x, weights, ids)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = [
                kernel(x, weights, ids)
                for kernel, (weights, ids) in zip(kernels, routes, strict=True)
            ]
        graph.replay()
        first = [out.clone() for out in outs]
        for moe, out, (weights, ids) in zip(moes, first, routes, strict=True):
            expected = moe._dispatch_routed(x, weights, ids, tokens).float()
            assert (out.float() - expected).norm() / expected.norm() < 1e-2
        for _ in range(100):
            graph.replay()
            assert all(torch.equal(a, b) for a, b in zip(outs, first, strict=True))


def _moe(*, hidden: int = 48, width: int = 40, experts: int = 5, top_k: int = 2) -> MoE:
    """Return a softmax-routed MoE of SwiGLU experts, ``hidden`` wide, ``width`` inside."""
    torch.manual_seed(0)
    moe = _moe_config(hidden=hidden, width=width, experts=experts, top_k=top_k).make()
    # SwiGLU zeroes its down projection at init, which would compare zeros to zeros.
    with torch.no_grad():
        for parameter in moe.parameters():
            parameter.normal_(std=cast(float, hidden**-0.5))
    return moe.eval()


def _bound(
    moe: MoE,
    config: moe_kernel.FusedExperts.Config | None = None,
) -> moe_kernel.FusedExperts:
    """Return the fused kernel over ``moe``'s experts, at the default sizes."""
    kernel = (config or moe_kernel.FusedExperts.Config()).make()
    kernel.bind(moe.experts)
    return kernel


def _described(tensor: Tensor, tiles: list[int]) -> tuple[int, ...]:
    """Stand in for a tensor descriptor: its tensor's shape, then its tiles."""
    return (*tensor.shape, *tiles)


@dataclasses.dataclass(slots=True, kw_only=True)
class _Launch:
    """One kernel launch: its grid and arguments."""

    grid: tuple[int, ...]
    args: tuple[object, ...]
    kwargs: dict[str, object]


def _numbers(launch: _Launch) -> dict[str, object]:
    """Return the launch's integer arguments."""
    return {k: v for k, v in launch.kwargs.items() if isinstance(v, int)}


def _shapes(launch: _Launch) -> list[object]:
    """Return each positional argument: a tensor's shape, anything else as it is."""
    return [tuple(arg.shape) if isinstance(arg, Tensor) else arg for arg in launch.args]


class _Launches:
    """Stands in for the jitted kernels, whichever is named: records each launch."""

    def __init__(self) -> None:
        self.made: list[_Launch] = []

    def __getattr__(self, name: str) -> _Launches:
        del name
        return self

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
        return functools.partial(self._record, grid)

    def _record(self, grid: tuple[int, ...], *args: object, **kwargs: object) -> None:
        self.made.append(_Launch(grid=grid, args=args, kwargs=kwargs))


def _moe_config(
    *,
    hidden: int = 48,
    width: int = 40,
    experts: int = 5,
    top_k: int = 2,
) -> MoE.Config:
    """Return the config of a softmax-routed MoE of gated SwiGLU experts."""
    router = SoftmaxRouter.Config()
    router.num_experts = experts
    router.top_k = top_k
    router.norm_topk_prob = True
    expert = SwiGLU.Config()
    expert.channels_hidden = width
    expert.gate = True
    expert.bias = False
    config = MoE.Config()
    config.channels_in = hidden
    config.router = router
    config.expert = expert
    return config


def _fused_config(config: MoE.Config) -> MoE.Config:
    """Return ``config`` with the fused experts kernel and router."""
    fused = config.copy_tree()
    fused.experts_kernel = moe_kernel.FusedExperts.Config()
    fused.router = moe_kernel.FusedSoftmaxRouter.Config().update(config.router)
    return fused


def _grouped(
    x: Tensor,
    w13: Tensor,
    w2: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
) -> Tensor:
    """Hugging Face 5.27.1's ``grouped_mm_experts_forward``: sort, two grouped_mm, unsort, a float32 weighted sum."""
    tokens, top_k = topk_ids.shape
    flat = topk_ids.reshape(-1)
    order = flat.argsort(stable=True)
    counts = torch.histc(flat.int(), bins=w13.shape[0], min=0, max=w13.shape[0] - 1)
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
    gate, up = functional.grouped_mm(
        x[order // top_k],
        w13.transpose(-2, -1),
        offs=offsets,
    ).chunk(2, dim=-1)
    rows = functional.grouped_mm(
        functional.silu(gate) * up,
        w2.transpose(-2, -1),
        offs=offsets,
    )
    unsorted = torch.empty_like(rows)
    unsorted[order] = rows
    weighted = unsorted.view(tokens, top_k, -1).float() * topk_weights.unsqueeze(-1)
    return weighted.sum(1).to(x.dtype)


def _stacked(moe: MoE) -> tuple[Tensor, Tensor]:
    """Each expert's ``[gate; up]`` and down weights, stacked."""
    up: list[Tensor] = []
    down: list[Tensor] = []
    for expert in moe.experts:
        assert isinstance(expert, SwiGLU)
        up.append(expert.up_proj.weight)
        down.append(expert.down_proj.weight)
    return torch.stack(up).detach(), torch.stack(down).detach()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
