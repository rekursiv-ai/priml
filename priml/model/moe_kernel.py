"""A mixture of experts' routed experts in a few Triton kernels, for decode.

``MoE``'s loop runs each active expert as its own matmuls and reads the routing
back to the host, so a CUDA graph cannot capture it: one Qwen3-30B-A3B layer of
64 tokens took 8.0 ms on an H200 (job 60920), where vLLM's fused kernels took
0.30. ``FusedExperts`` runs the same layer as vLLM's FlashInfer CuTe-DSL path
does, in launches whose shapes follow from the token count alone:

1. Align: group the ``(token, slot)`` pairs by expert, each expert's run padded
   to a whole block of rows, and name each block's expert.
2. Up: per block, gather the tokens' rows, multiply by the expert's gate and up
   projections, and apply SwiGLU in the epilogue.
3. Down: per block, multiply by the expert's down projection; write each pair's
   row, unscaled, at its ``(token, slot)`` place.
4. Combine: sum each token's rows, weighted, in float32 and in slot order.

Nothing reads the routing on the host, so a CUDA graph captures them all. A
pair's place within its expert's run follows an atomic counter, but no row's
result depends on the rows beside it and the combine sums in a fixed order, so
the output is bitwise repeatable. SwiGLU rounds its gate and up projections to
the input's dtype before activating, as ``SwiGLU`` does.

``FusedExperts.Config`` holds the launches' sizes, measured on an H200 with
Qwen3-30B-A3B's 128 experts of width 768:

- Per step size, the fastest up tiles of 48-72, then the fastest down tiles of 24
  beside them (jobs 60953, 60962).
- Past 512 tokens the weight tiles load through tensor descriptors: the up kernel took
  233 us at 1,024 tokens and 1,414 at 16,384 where pointer loads took 250 and 1,796,
  and FlashInfer's 223 and 1,390 (jobs 61436, 61728). At 64 tokens they gain nothing,
  and an RTX 5090 took twice as long.
- One program aligns 512 pairs in 6.5 us and 4,096 in 12.6, where three launches took
  8.6 and 14.7 (RTX 5090); at 8,192 pairs it took 62 us, where three launches took 24
  for 32,768.

Triton is imported at first launch, so importing this module needs nothing.

References:
  https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/fused_moe/fused_moe.py
    vLLM's Triton MoE: rows aligned to blocks by expert, gathered in the load.
  https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6/flashinfer/fused_moe/cute_dsl/sm90_fused_moe.py
    FlashInfer's SM90 MoE: SwiGLU in GEMM1's epilogue, a fixed-order combine.

"""

from __future__ import annotations

from dataclasses import astuple, dataclass, field
from functools import cache
from typing import TYPE_CHECKING, override

from configgle import Fig, Makes2
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.model.linear import Linear
from priml.model.moe import SoftmaxRouter
from priml.model.swiglu import SwiGLU, silu
from priml.triton_jit import jit_kernel, require_power_of_two


if TYPE_CHECKING:
    from triton import language
    from triton.language.extra.cuda import libdevice
    from triton.tools.tensor_descriptor import TensorDescriptor

    import triton
else:
    from wrapt import lazy_import

    triton = lazy_import("triton")
    language = lazy_import("triton.language")
    libdevice = lazy_import("triton.language.extra.cuda.libdevice")
    TensorDescriptor = lazy_import("triton.tools.tensor_descriptor", "TensorDescriptor")


@dataclass(slots=True, kw_only=True)
class MatmulTiles:
    """One matmul kernel's tiles and launch."""

    block_n: int
    """Output columns a program computes; the up kernel computes this many of the gate
    and of the up projection."""

    block_k: int
    """Reduction columns per step."""

    num_warps: int
    """Warps per program."""

    num_stages: int
    """Software-pipelining stages of the reduction loop, where the device's shared
    memory holds them."""


@dataclass(slots=True, kw_only=True)
class ExpertsTiles:
    """The tiles of the steps of up to ``max_tokens`` tokens."""

    max_tokens: int
    """Most tokens a step they serve has."""

    block_m: int
    """Rows of a block: pairs of one expert, padded."""

    up: MatmulTiles
    """The up kernel's."""

    down: MatmulTiles
    """The down kernel's."""

    descriptors: bool = False
    """Load the weight tiles, and the down kernel's rows, through TMA tensor
    descriptors rather than pointers."""


@dataclass(slots=True, kw_only=True)
class AlignTiles:
    """The align's blocks and launches."""

    block: int = 1_024
    """Pairs read or written at once."""

    pairs: int = 4_096
    """Most pairs one program aligns in one launch; past it, three launches: one
    program's atomics serialize."""

    block_name: int = 128
    """Blocks of rows whose experts are named at once."""

    num_warps: int = 32
    """Warps of the program that aligns alone."""

    num_warps_split: int = 4
    """Warps of the layout's program where others count and place the pairs."""


class FusedExperts:
    """Runs a ``MoE``'s routed experts in the fused kernels; inference only.

    ``bind`` stacks the experts' weights into ``[E, 2I, H]`` and ``[E, H, I]`` and
    makes each expert's weights views of the stacks, so a state dict loads into
    them by the experts' own names.
    """

    class Config(Fig["FusedExperts"]):
        """Launch sizes; none changes what is computed, only how fast."""

        tiles: list[ExpertsTiles] = field(
            default_factory=lambda: [
                ExpertsTiles(
                    max_tokens=4,
                    block_m=16,
                    up=MatmulTiles(block_n=64, block_k=128, num_warps=4, num_stages=4),
                    down=MatmulTiles(
                        block_n=128,
                        block_k=128,
                        num_warps=4,
                        num_stages=4,
                    ),
                ),
                ExpertsTiles(
                    max_tokens=32,
                    block_m=16,
                    up=MatmulTiles(block_n=128, block_k=128, num_warps=4, num_stages=3),
                    down=MatmulTiles(
                        block_n=128,
                        block_k=128,
                        num_warps=4,
                        num_stages=2,
                    ),
                ),
                ExpertsTiles(
                    max_tokens=128,
                    block_m=16,
                    up=MatmulTiles(block_n=128, block_k=128, num_warps=4, num_stages=2),
                    down=MatmulTiles(
                        block_n=128,
                        block_k=128,
                        num_warps=4,
                        num_stages=3,
                    ),
                ),
                ExpertsTiles(
                    max_tokens=512,
                    block_m=32,
                    up=MatmulTiles(block_n=64, block_k=128, num_warps=4, num_stages=2),
                    down=MatmulTiles(
                        block_n=128,
                        block_k=128,
                        num_warps=4,
                        num_stages=3,
                    ),
                ),
                ExpertsTiles(
                    max_tokens=4_096,
                    block_m=128,
                    up=MatmulTiles(block_n=128, block_k=64, num_warps=8, num_stages=4),
                    down=MatmulTiles(
                        block_n=256,
                        block_k=64,
                        num_warps=8,
                        num_stages=4,
                    ),
                    descriptors=True,
                ),
                ExpertsTiles(
                    max_tokens=16_384,
                    block_m=128,
                    up=MatmulTiles(block_n=128, block_k=64, num_warps=8, num_stages=3),
                    down=MatmulTiles(
                        block_n=256,
                        block_k=64,
                        num_warps=8,
                        num_stages=4,
                    ),
                    descriptors=True,
                ),
            ],
        )
        """Tiles by a step's tokens, fewest first; the last serve any more."""

        align: AlignTiles = field(default_factory=AlignTiles)
        """How the pairs are grouped by expert."""

        combine_block: int = 1_024
        """Features one combine program sums."""

    def __init__(self, config: Config) -> None:
        if not config.tiles:
            raise ValueError(
                "tiles must not be empty.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
            )
        served = [tiles.max_tokens for tiles in config.tiles]
        if served != sorted(served):
            raise ValueError(f"tiles must be ordered by max_tokens; got {served}.")
        if config.align.pairs < 1:
            raise ValueError(f"align.pairs must be positive; got {config.align.pairs}.")
        for tiles in config.tiles:
            for matmul in (tiles.up, tiles.down):
                if matmul.num_stages < 1:
                    raise ValueError(
                        f"num_stages must be positive; got {matmul.num_stages}.",
                    )
                require_power_of_two(
                    block_m=tiles.block_m,
                    block_n=matmul.block_n,
                    block_k=matmul.block_k,
                    num_warps=matmul.num_warps,
                )
        require_power_of_two(
            block=config.align.block,
            block_name=config.align.block_name,
            num_warps=config.align.num_warps,
            num_warps_split=config.align.num_warps_split,
        )
        require_power_of_two(combine_block=config.combine_block)
        self.config = config
        self._stacks: tuple[Tensor, Tensor] | None = None

    def bind(self, experts: nn.ModuleList, /) -> None:
        """Stack ``experts``' weights; make each expert's weights views of the stacks.

        Args:
          experts: The ``MoE``'s routed experts, in expert order.

        Raises:
          ValueError: An expert is not a gated SiLU SwiGLU of plain ``Linear``
            projections without bias, norm or middle, which is what the kernels
            compute, or its output is not as wide as its input.

        """
        swiglus: list[SwiGLU] = []
        for expert in experts:
            if not isinstance(expert, SwiGLU) or not _plain(expert):
                raise ValueError(
                    "FusedExperts runs gated SiLU SwiGLUs of plain Linear "  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
                    f"projections without bias, norm or middle; got {expert!r}.",
                )
            _, channels_in = expert.up_proj.weight.shape
            channels_out, _ = expert.down_proj.weight.shape
            if channels_in != channels_out:
                raise ValueError(
                    "FusedExperts returns tokens as wide as it reads; got an expert "  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
                    f"of {channels_in} features in and {channels_out} out.",
                )
            swiglus.append(expert)
        with torch.no_grad():
            w13 = torch.stack([expert.up_proj.weight for expert in swiglus])
            w2 = torch.stack([expert.down_proj.weight for expert in swiglus])
        self._stacks = w13, w2
        for index, expert in enumerate(swiglus):
            for projection, stack in ((expert.up_proj, w13), (expert.down_proj, w2)):
                assert isinstance(projection, nn.Module)
                requires_grad = projection.weight.requires_grad
                projection.register_parameter(
                    "weight",
                    nn.Parameter(stack[index], requires_grad=requires_grad),
                )

    def __call__(
        self,
        x: Tensor,
        weights: Tensor,
        indices: Tensor,
        /,
        **kwargs: object,
    ) -> Tensor:
        """Sum each token's routed experts' SwiGLU outputs, weighted.

        Args:
          x: Tokens ``[T, H]``.
          weights: ``[T, k]`` weight of each token's ``k`` experts.
          indices: ``[T, k]`` integer ids of each token's experts.
          **kwargs: The rest of the bus, unread, as a plain SwiGLU leaves it.

        Returns:
          out: ``[T, H]`` in ``x``'s dtype.

        Raises:
          RuntimeError: :meth:`bind` was not called.

        """
        del kwargs
        if self._stacks is None:
            raise RuntimeError(
                "FusedExperts.bind was not called: no experts yet.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
            )
        config = self.config
        tiles = next(
            (tiles for tiles in config.tiles if x.shape[0] <= tiles.max_tokens),
            config.tiles[-1],
        )
        return _fused_experts(
            x.contiguous(),
            *self._stacks,
            weights.contiguous(),
            indices.contiguous(),
            block_m=tiles.block_m,
            up=list(astuple(tiles.up)),
            down=list(astuple(tiles.down)),
            descriptors=tiles.descriptors,
            align=list(astuple(config.align)),
            combine_block=config.combine_block,
        )


class FusedSoftmaxRouter(SoftmaxRouter):
    """``SoftmaxRouter`` whose softmax, pick and renormalization run in one kernel.

    Inference only: no jitter and no backward. Its gate is ``SoftmaxRouter``'s, so
    it loads the same state dict.
    """

    class Config(Makes2["FusedSoftmaxRouter"], SoftmaxRouter.Config, kw_only=False):
        """``SoftmaxRouter``'s, without a jitter."""

    def __init__(self, config: Config) -> None:
        if config.jitter_noise:
            raise ValueError(
                "FusedSoftmaxRouter serves inference and applies no jitter; got "  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
                f"jitter_noise={config.jitter_noise}.",
            )
        super().__init__(config)

    @override
    def forward(self, x: Tensor, **kwargs: object) -> tuple[Tensor, Tensor, Tensor]:
        del kwargs
        logits = self.gate(x)
        weights, ids = _softmax_top_k(
            logits,
            top_k=self.top_k,
            renormalize=self.norm_topk_prob,
        )
        return weights, ids, logits


# The kernels read the weights alone, so a projection that adds to its weight's product
# (``LoraLinear``) would lose what it adds, with no error.
def _plain(expert: SwiGLU) -> bool:
    """Whether ``expert`` is what the kernels compute: a gated SiLU SwiGLU, nothing else."""
    return (
        expert.gate
        and expert.act is silu
        and expert.norm is None
        and expert.middle is None
        and all(
            type(projection) is Linear
            and projection.linear_fn is functional.linear
            and projection.bias is None
            for projection in (expert.up_proj, expert.down_proj)
        )
    )


@torch.library.custom_op("priml::fused_experts", mutates_args=())
def _fused_experts(
    x: Tensor,
    w13: Tensor,
    w2: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    *,
    block_m: int,
    up: list[int],
    down: list[int],
    descriptors: bool,
    align: list[int],
    combine_block: int,
) -> Tensor:
    """Run the experts as ``FusedExperts`` does, at the sizes its ``Config`` names."""
    return _launch(
        x,
        w13,
        w2,
        topk_weights,
        topk_ids,
        block_m=block_m,
        up=_matmul_tiles(up),
        down=_matmul_tiles(down),
        descriptors=descriptors,
        align=_align_tiles(align),
        combine_block=combine_block,
    )


def _matmul_tiles(sizes: list[int]) -> MatmulTiles:
    """Return the tiles the op was passed as a list, its schema's one form for them."""
    block_n, block_k, num_warps, num_stages = sizes
    return MatmulTiles(
        block_n=block_n,
        block_k=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _align_tiles(sizes: list[int]) -> AlignTiles:
    """Return the align's sizes from the op's list."""
    block, pairs, block_name, num_warps, num_warps_split = sizes
    return AlignTiles(
        block=block,
        pairs=pairs,
        block_name=block_name,
        num_warps=num_warps,
        num_warps_split=num_warps_split,
    )


@_fused_experts.register_fake
def _fused_experts_fake(
    x: Tensor,
    w13: Tensor,
    w2: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    *,
    block_m: int,
    up: list[int],
    down: list[int],
    descriptors: bool,
    align: list[int],
    combine_block: int,
) -> Tensor:
    del w13, w2, topk_weights, topk_ids, block_m, up, down, descriptors
    del align, combine_block
    return torch.empty_like(x, memory_format=torch.contiguous_format)


# The softmax rounds to the logits' dtype before the pick, a tie goes to the lower
# expert, and the picked weights renormalize in that dtype, as ``Router.forward``'s
# torch ops do.
@torch.library.custom_op("priml::softmax_top_k", mutates_args=())
def _softmax_top_k(
    logits: Tensor,
    *,
    top_k: int,
    renormalize: bool,
) -> tuple[Tensor, Tensor]:
    """Pick each row's ``top_k`` likeliest experts in one launch, as ``SoftmaxRouter``."""
    rows, experts = logits.shape
    weights = logits.new_empty(rows, top_k)
    ids = logits.new_empty(rows, top_k, dtype=torch.long)
    _kernels().route[(rows,)](
        logits,
        weights,
        ids,
        experts=experts,
        top_k=top_k,
        experts_padded=max(16, triton.next_power_of_2(experts)),
        slots=max(2, triton.next_power_of_2(top_k)),
        renormalize=renormalize,
        dtype=_language_dtype(logits.dtype),
    )
    return weights, ids


@_softmax_top_k.register_fake
def _softmax_top_k_fake(
    logits: Tensor,
    *,
    top_k: int,
    renormalize: bool,
) -> tuple[Tensor, Tensor]:
    del renormalize
    rows = logits.shape[0]
    return logits.new_empty(rows, top_k), logits.new_empty(
        rows,
        top_k,
        dtype=torch.long,
    )


def _aligned(
    topk_ids: Tensor,
    *,
    num_experts: int,
    block_m: int,
    align: AlignTiles,
) -> tuple[Tensor, Tensor, Tensor]:
    """Group the ``(token, slot)`` pairs by expert, each expert's run padded to blocks."""
    count = topk_ids.numel()
    blocks = -(-count // block_m) + min(count, num_experts)
    pairs = topk_ids.new_empty(blocks * block_m, dtype=torch.int32)
    experts = topk_ids.new_empty(blocks, dtype=torch.int32)
    used = topk_ids.new_empty(1, dtype=torch.int32)
    padded = max(16, triton.next_power_of_2(num_experts))
    cursor = topk_ids.new_empty(padded, dtype=torch.int32)
    kernels = _kernels()
    alone = count <= align.pairs
    counts = cursor if alone else topk_ids.new_zeros(padded, dtype=torch.int32)
    if not alone:
        kernels.count[(triton.cdiv(count, align.block),)](
            topk_ids,
            counts,
            count=count,
            experts_padded=padded,
            chunk=align.block,
        )
    kernels.layout[(1,)](
        topk_ids,
        counts,
        pairs,
        experts,
        used,
        cursor,
        count=count,
        rows=blocks * block_m,
        blocks=blocks,
        num_experts=num_experts,
        experts_padded=padded,
        block_m=block_m,
        chunk=align.block,
        chunk_name=align.block_name,
        place=alone,
        num_warps=align.num_warps if alone else align.num_warps_split,
    )
    if not alone:
        kernels.place[(triton.cdiv(count, align.block),)](
            topk_ids,
            cursor,
            pairs,
            count=count,
            chunk=align.block,
        )
    return pairs, experts, used


def _launch(
    x: Tensor,
    w13: Tensor,
    w2: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    *,
    block_m: int,
    up: MatmulTiles,
    down: MatmulTiles,
    descriptors: bool,
    align: AlignTiles,
    combine_block: int,
) -> Tensor:
    """Align, up, down and combine, at these sizes."""
    tokens, hidden = x.shape
    num_experts, width = w13.shape[0], w2.shape[2]
    top_k = topk_ids.shape[1]
    dtype = _language_dtype(x.dtype)
    pairs, experts, used = _aligned(
        topk_ids,
        num_experts=num_experts,
        block_m=block_m,
        align=align,
    )
    blocks = experts.shape[0]
    kernels = _kernels()
    activated = x.new_empty(pairs.shape[0], width)
    limit = (
        # spellchecker:ignore-next-line -- torch's name for the per-block limit.
        torch.cuda.get_device_properties(x.device).shared_memory_per_block_optin
        if x.device.type == "cuda"
        else None
    )
    w13_tiles = w2_tiles = activated_tiles = None
    if descriptors:
        w13_tiles = TensorDescriptor.from_tensor(
            w13.view(-1, hidden),
            [up.block_n, up.block_k],
        )
        w2_tiles = TensorDescriptor.from_tensor(
            w2.view(-1, width),
            [down.block_n, down.block_k],
        )
        activated_tiles = TensorDescriptor.from_tensor(
            activated,
            [block_m, down.block_k],
        )
    # The column tiles of one block launch together, so they share its rows in L2.
    kernels.up[(triton.cdiv(width, up.block_n), blocks)](
        x,
        w13,
        w13_tiles,
        pairs,
        experts,
        used,
        activated,
        count=topk_ids.numel(),
        top_k=top_k,
        hidden=hidden,
        width=width,
        block_m=block_m,
        block_n=up.block_n,
        block_k=up.block_k,
        dtype=dtype,
        num_warps=up.num_warps,
        num_stages=_stages(
            up,
            block_m=block_m,
            weight_tiles=2,
            element_size=x.element_size(),
            limit=limit,
        ),
    )
    rows = x.new_empty(topk_ids.numel(), hidden)
    kernels.down[(triton.cdiv(hidden, down.block_n), blocks)](
        activated,
        activated_tiles,
        w2,
        w2_tiles,
        pairs,
        experts,
        used,
        rows,
        count=topk_ids.numel(),
        hidden=hidden,
        width=width,
        block_m=block_m,
        block_n=down.block_n,
        block_k=down.block_k,
        dtype=dtype,
        num_warps=down.num_warps,
        num_stages=_stages(
            down,
            block_m=block_m,
            weight_tiles=1,
            element_size=x.element_size(),
            limit=limit,
        ),
    )
    out = x.new_empty(tokens, hidden)
    kernels.combine[(tokens, triton.cdiv(hidden, combine_block))](
        rows,
        topk_weights,
        out,
        hidden=hidden,
        top_k=top_k,
        span=combine_block,
        dtype=dtype,
    )
    return out


# An H200 has 227 KB of shared memory a block; an RTX 5090 has 99 KB, where a decode's
# four stages need 108 KB and fail to launch. Triton keeps one stage fewer than
# ``num_stages`` of the row tile and the weight tiles in shared memory.
def _stages(
    matmul: MatmulTiles,
    *,
    block_m: int,
    weight_tiles: int,
    element_size: int,
    limit: int | None,
) -> int:
    """Return ``matmul``'s stages, fewer where the device's shared memory needs it."""
    per_stage = (
        (block_m + weight_tiles * matmul.block_n) * matmul.block_k * element_size
    )
    if limit is None:
        return matmul.num_stages
    return min(matmul.num_stages, 1 + limit // per_stage)


def _language_dtype(dtype: torch.dtype) -> language.dtype:
    """Return Triton's twin of a floating ``dtype``."""
    return {
        torch.bfloat16: language.bfloat16,
        torch.float16: language.float16,
        torch.float32: language.float32,
    }[dtype]


@dataclass(frozen=True, slots=True, kw_only=True)
class _Kernels:
    count: triton.JITFunction[..., object]
    layout: triton.JITFunction[..., object]
    place: triton.JITFunction[..., object]
    up: triton.JITFunction[..., object]
    down: triton.JITFunction[..., object]
    combine: triton.JITFunction[..., object]
    route: triton.JITFunction[..., object]


@cache
def _kernels() -> _Kernels:
    """Jit the kernels once, on first use; importing needs no Triton."""
    return _Kernels(
        count=jit_kernel(_count_triton),
        layout=jit_kernel(_layout_triton),
        place=jit_kernel(_place_triton),
        up=jit_kernel(_up_triton),
        down=jit_kernel(_down_triton),
        combine=jit_kernel(_combine_triton),
        route=jit_kernel(_route_triton),
    )


def _count_triton(
    ids_ptr: language.tensor,
    counts_ptr: language.tensor,
    *,
    count: int,
    experts_padded: language.constexpr,
    chunk: language.constexpr,
) -> None:
    """Add one chunk's pairs per expert to ``counts``."""
    index = language.program_id(0) * chunk + language.arange(0, chunk)
    held = index < count
    ids = language.load(ids_ptr + index, mask=held, other=0).to(language.int32)
    language.atomic_add(
        counts_ptr + language.arange(0, experts_padded),
        language.histogram(ids, experts_padded, mask=held),
    )


# Lay each expert's run out padded to whole blocks, name each block's expert, fill
# every row with the pair count (padding's mark), and start each expert's cursor at its
# run. With ``place`` it counts and places the pairs itself, a barrier ordering the fill
# before the placing; without, ``counts`` holds them.
def _layout_triton(  # noqa: PLR0917 -- A Triton launch passes its tensors positionally.
    ids_ptr: language.tensor,
    counts_ptr: language.tensor,
    pairs_ptr: language.tensor,
    experts_ptr: language.tensor,
    used_ptr: language.tensor,
    cursor_ptr: language.tensor,
    *,
    count: int,
    rows: int,
    blocks: int,
    num_experts: int,
    experts_padded: language.constexpr,
    block_m: language.constexpr,
    chunk: language.constexpr,
    chunk_name: language.constexpr,
    place: language.constexpr,
) -> None:
    """Group the pairs by expert into whole blocks."""
    lanes = language.arange(0, chunk)
    columns = language.arange(0, experts_padded)
    if place:
        counts = language.zeros((experts_padded,), dtype=language.int32)
        for start in range(0, count, chunk):
            held = start + lanes < count
            ids = language.load(ids_ptr + start + lanes, mask=held, other=0)
            counts += language.histogram(
                ids.to(language.int32),
                experts_padded,
                mask=held,
            )
    else:
        counts = language.load(counts_ptr + columns)
    padded = (counts + block_m - 1) // block_m * block_m
    ends = language.cumsum(padded, axis=0)
    starts = ends - padded
    language.store(used_ptr, language.sum(padded, axis=0))
    language.atomic_xchg(cursor_ptr + columns, starts)
    named = language.arange(0, chunk_name)
    for start in range(0, blocks, chunk_name):
        index = start + named
        first = (index * block_m)[:, None]
        expert = language.sum(
            ((ends[None, :] <= first) & (columns[None, :] < num_experts)).to(
                language.int32,
            ),
            axis=1,
        )
        language.store(experts_ptr + index, expert, mask=index < blocks)
    for start in range(0, rows, chunk):
        index = start + lanes
        language.store(
            pairs_ptr + index,
            language.full((chunk,), count, dtype=language.int32),
            mask=index < rows,
        )
    if place:
        language.debug_barrier()
        for start in range(0, count, chunk):
            held = start + lanes < count
            ids = language.load(ids_ptr + start + lanes, mask=held, other=0)
            where = language.atomic_add(cursor_ptr + ids, 1, mask=held)
            language.store(pairs_ptr + where, start + lanes, mask=held)


def _place_triton(
    ids_ptr: language.tensor,
    cursor_ptr: language.tensor,
    pairs_ptr: language.tensor,
    *,
    count: int,
    chunk: language.constexpr,
) -> None:
    """Place one chunk's pairs at their experts' cursors."""
    index = language.program_id(0) * chunk + language.arange(0, chunk)
    held = index < count
    ids = language.load(ids_ptr + index, mask=held, other=0)
    where = language.atomic_add(cursor_ptr + ids, 1, mask=held)
    language.store(pairs_ptr + where, index, mask=held)


# Each block's rows gather their tokens; past the used rows a block does nothing.
# The gate and up halves accumulate in float32 and round to the input's dtype before
# SwiGLU, as ``SwiGLU``'s two projections do. A descriptor's weight tile reads past
# its expert's rows into the next one's only for columns past ``width``, which no
# store keeps; past the reduction it reads zeros.
def _up_triton(  # noqa: PLR0917 -- A Triton launch passes its tensors positionally.
    x_ptr: language.tensor,
    w13_ptr: language.tensor,
    w13_tiles: language.tensor_descriptor | None,
    pairs_ptr: language.tensor,
    experts_ptr: language.tensor,
    used_ptr: language.tensor,
    out_ptr: language.tensor,
    *,
    count: int,
    top_k: int,
    hidden: language.constexpr,
    width: int,
    block_m: language.constexpr,
    block_n: language.constexpr,
    block_k: language.constexpr,
    dtype: language.constexpr,
) -> None:
    """One block of rows by ``block_n`` columns of SwiGLU(x @ gate.T, x @ up.T)."""
    block = language.program_id(1)
    if block * block_m >= language.load(used_ptr):
        return
    expert = language.load(experts_ptr + block).to(language.int64)
    rows = block * block_m + language.arange(0, block_m)
    pair = language.load(pairs_ptr + rows)
    real = pair < count
    token = (pair // top_k).to(language.int64)
    columns = language.program_id(0) * block_n + language.arange(0, block_n)
    held = columns < width
    reduction = language.arange(0, block_k)
    gate_ptrs = (
        w13_ptr
        + expert * 2 * width * hidden
        + columns[None, :].to(language.int64) * hidden
        + reduction[:, None]
    )
    up_ptrs = gate_ptrs + width * hidden
    gate_row = (expert * 2 * width + language.program_id(0) * block_n).to(
        language.int32,
    )
    x_ptrs = x_ptr + token[:, None] * hidden + reduction[None, :]
    gate = language.zeros((block_m, block_n), dtype=language.float32)
    up = language.zeros((block_m, block_n), dtype=language.float32)
    for start in range(0, hidden, block_k):
        # A reduction of whole tiles needs no bound in the masks: on an H200 that
        # bound cost the descriptor loads 10% at 1,024 tokens, 15-20% at 16,384.
        if hidden % block_k == 0:
            row_mask = real[:, None]
            weight = held[None, :]
        else:
            inside = start + reduction < hidden
            row_mask = real[:, None] & inside[None, :]
            weight = inside[:, None] & held[None, :]
        a = language.load(x_ptrs + start, mask=row_mask, other=0.0)
        # Each weight tile loads just before its dot: both loaded first spilled 106
        # registers and took 1.5x as long (RTX 5090).
        if w13_tiles is None:
            gate_tile = language.load(gate_ptrs + start, mask=weight, other=0.0)
        else:
            gate_tile = language.trans(w13_tiles.load([gate_row, start]))
        gate = language.dot(a, gate_tile, acc=gate)
        if w13_tiles is None:
            up_tile = language.load(up_ptrs + start, mask=weight, other=0.0)
        else:
            up_tile = language.trans(w13_tiles.load([gate_row + width, start]))
        up = language.dot(a, up_tile, acc=up)
    g = gate.to(dtype).to(language.float32)
    activated = (g * language.sigmoid(g)).to(dtype).to(language.float32)
    product = activated * up.to(dtype).to(language.float32)
    language.store(
        out_ptr + rows[:, None].to(language.int64) * width + columns[None, :],
        product.to(dtype),
        mask=held[None, :],
    )


# Rows already sit in block order, so the down kernel reads them contiguously; it
# writes each real row at its pair's place, for the combine.
def _down_triton(  # noqa: PLR0917 -- A Triton launch passes its tensors positionally.
    activated_ptr: language.tensor,
    activated_tiles: language.tensor_descriptor | None,
    w2_ptr: language.tensor,
    w2_tiles: language.tensor_descriptor | None,
    pairs_ptr: language.tensor,
    experts_ptr: language.tensor,
    used_ptr: language.tensor,
    out_ptr: language.tensor,
    *,
    count: int,
    hidden: int,
    width: int,
    block_m: language.constexpr,
    block_n: language.constexpr,
    block_k: language.constexpr,
    dtype: language.constexpr,
) -> None:
    """One block of rows by ``block_n`` columns of activated @ down.T."""
    block = language.program_id(1)
    if block * block_m >= language.load(used_ptr):
        return
    expert = language.load(experts_ptr + block).to(language.int64)
    rows = block * block_m + language.arange(0, block_m)
    pair = language.load(pairs_ptr + rows)
    real = pair < count
    columns = language.program_id(0) * block_n + language.arange(0, block_n)
    held = columns < hidden
    reduction = language.arange(0, block_k)
    a_ptrs = (
        activated_ptr + rows[:, None].to(language.int64) * width + reduction[None, :]
    )
    w_ptrs = (
        w2_ptr
        + expert * hidden * width
        + columns[None, :].to(language.int64) * width
        + reduction[:, None]
    )
    w_row = (expert * hidden + language.program_id(0) * block_n).to(language.int32)
    acc = language.zeros((block_m, block_n), dtype=language.float32)
    for start in range(0, width, block_k):
        inside = start + reduction < width
        if activated_tiles is None or w2_tiles is None:
            a = language.load(a_ptrs + start, mask=inside[None, :], other=0.0)
            w = language.load(
                w_ptrs + start,
                mask=inside[:, None] & held[None, :],
                other=0.0,
            )
        else:
            a = activated_tiles.load([block * block_m, start])
            w = language.trans(w2_tiles.load([w_row, start]))
        acc = language.dot(a, w, acc=acc)
    language.store(
        out_ptr + pair[:, None].to(language.int64) * hidden + columns[None, :],
        acc.to(dtype),
        mask=real[:, None] & held[None, :],
    )


def _combine_triton(
    rows_ptr: language.tensor,
    weights_ptr: language.tensor,
    out_ptr: language.tensor,
    *,
    hidden: int,
    top_k: language.constexpr,
    span: language.constexpr,
    dtype: language.constexpr,
) -> None:
    """One token's ``span`` columns: its ``top_k`` rows, weighted, summed in float32."""
    token = language.program_id(0).to(language.int64)
    columns = language.program_id(1) * span + language.arange(0, span)
    held = columns < hidden
    total = language.zeros((span,), dtype=language.float32)
    for slot in language.static_range(top_k):
        weight = language.load(weights_ptr + token * top_k + slot).to(language.float32)
        row = language.load(
            rows_ptr + (token * top_k + slot) * hidden + columns,
            mask=held,
            other=0.0,
        )
        total += weight * row.to(language.float32)
    language.store(out_ptr + token * hidden + columns, total.to(dtype), mask=held)


# One program a row: the softmax as torch computes it (``exp(x - max) / sum``, rounded to
# the logits' dtype), then ``top_k`` passes of a maximum whose ties go to the lower
# expert, as ``torch.topk``'s do; the picked weights sum in float32, round, and divide.
def _route_triton(
    logits_ptr: language.tensor,
    weights_ptr: language.tensor,
    ids_ptr: language.tensor,
    *,
    experts: int,
    top_k: language.constexpr,
    experts_padded: language.constexpr,
    slots: language.constexpr,
    renormalize: language.constexpr,
    dtype: language.constexpr,
) -> None:
    """Softmax one row of router logits; keep its ``top_k`` likeliest experts."""
    row = language.program_id(0).to(language.int64)
    columns = language.arange(0, experts_padded)
    x = language.load(
        logits_ptr + row * experts + columns,
        mask=columns < experts,
        other=float("-inf"),
    ).to(language.float32)
    exponent = libdevice.exp(x - language.max(x, axis=0))
    probability = (exponent / language.sum(exponent, axis=0)).to(dtype)
    remaining = probability.to(language.float32)
    places = language.arange(0, slots)
    picked = language.zeros((slots,), dtype=language.float32)
    chosen = language.zeros((slots,), dtype=language.int64)
    for slot in language.static_range(top_k):
        value, index = language.max(
            remaining,
            axis=0,
            return_indices=True,
            return_indices_tie_break_left=True,
        )
        picked = language.where(places == slot, value, picked)
        chosen = language.where(places == slot, index.to(language.int64), chosen)
        remaining = language.where(columns == index, float("-inf"), remaining)
    if renormalize:
        total = language.maximum(
            language.sum(picked, axis=0).to(dtype).to(language.float32),
            1e-20,
        )
        picked = (picked / total).to(dtype).to(language.float32)
    held = places < top_k
    language.store(weights_ptr + row * top_k + places, picked.to(dtype), mask=held)
    language.store(ids_ptr + row * top_k + places, chosen, mask=held)
