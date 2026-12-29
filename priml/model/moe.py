"""Mixture-of-experts layer.

Covers softmax (Switch Transformer) and sigmoid + bias-corrected
routing (DeepSeek-V3 / Kimi-K2). Shared experts, grouped top-k, and
``routed_scaling_factor`` are optional extensions used by the
sigmoid-routed variants. Dispatch is sort-and-dispatch: one expert
forward per *active* expert, not per registered expert.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, field
from functools import partial
from math import inf
from typing import Literal, Protocol, Self, cast, override, runtime_checkable

from configgle import Fig, Makeable, Makes
from torch import Tensor, nn

import torch

from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    DepthIndex,
    HasDepthIndex,
    HasResetParameters,
    Shardable,
    TensorModule,
    propagate_attr,
)
from priml.model.linear import Linear
from priml.model.swiglu import SwiGLU


@runtime_checkable
class TokenRouter(Protocol):
    """Assigns each token to ``top_k`` experts and weights them."""

    @property
    def scoring_func(self) -> str:
        """Gate activation.

        ``MoE`` reads it to decide whether the load-balancing auxiliary loss applies:
        softmax routing needs it, sigmoid routing is aux-loss-free and carries its
        balance in the router's own bias.

        Read-only, so an implementation may hold it at a narrower type -- a
        mutable ``str`` member is invariant and would reject the ``Literal``
        the shipped ``Router`` stores.
        """
        ...

    def __call__(self, x: Tensor, /, **kwargs: object) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(weights, indices, logits)`` for one flat token batch."""
        ...

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        ...


class ExpertsKernel(Protocol):
    """Runs a ``MoE``'s routed experts in place of its loop over them, for inference.

    It holds no parameters of its own: ``bind`` is handed the experts when the
    ``MoE`` is built or copied, after every move and after every state-dict load, and
    may make their weights views of tensors it keeps, which a state dict then loads
    into by the experts' names.
    """

    def bind(self, experts: nn.ModuleList, /) -> None:
        """Take the experts' weights; called on building, copying, moving and loading."""
        ...

    def __call__(
        self,
        x: Tensor,
        weights: Tensor,
        indices: Tensor,
        /,
        **kwargs: object,
    ) -> Tensor:
        """Return ``[T, C]``: each token's routed experts' outputs, weighted, summed."""
        ...


@runtime_checkable
class TokenRouterConfig(Makeable[TokenRouter], Protocol):
    """What ``MoE`` needs of whatever fills its ``router`` slot.

    The width it must be told, and the two counts ``MoE`` reads back: how many
    experts to BUILD and how many gates each token carries. Stated as a shape
    rather than as ``Router.Config`` so a different routing rule -- a learned
    hash, a fixed assignment -- drops into the slot without editing ``MoE``.
    """

    channels_in: int
    """Model width, pushed down by ``MoE.finalize``."""

    num_experts: int
    """Experts to build from the ``expert`` template."""

    top_k: int
    """Experts each token is routed to."""


class Router(nn.Module):
    """Top-k token router over a linear gate; a subclass picks the activation.

    Holds what every gate shares -- the projection, the top-k pick, and the
    optional renormalization of the picked weights. :class:`SoftmaxRouter` and
    :class:`SigmoidRouter` each fix ``scoring_func`` in their ``__init__``, so
    this base is not buildable on its own: ``Router.Config().make()`` raises.
    """

    class Config(Fig["Router"], kw_only=False):
        channels_in: int = -1
        """Number of input channels."""

        _: KW_ONLY

        num_experts: int = 8
        """Total number of experts to route across."""

        top_k: int = 2
        """Number of experts each token is routed to."""

        norm_topk_prob: bool = False
        """Renormalize the top-k weights to sum to 1 after selection."""

        proj_gate: Linear.Config = field(default_factory=Linear.Config)
        """``channels_in -> num_experts`` logits; bias-free, torch's draw."""

        @override
        def finalize(self) -> Self:
            self.proj_gate.channels_in = self.channels_in
            self.proj_gate.channels_out = self.num_experts
            return super().finalize()

    def __init__(
        self,
        config: Config,
        *,
        scoring_func: Literal["softmax", "sigmoid"],
    ) -> None:
        if config.top_k < 1 or config.top_k > config.num_experts:
            raise ValueError(
                f"top_k={config.top_k} must satisfy 1 <= top_k <= "
                f"num_experts={config.num_experts}.",
            )
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.norm_topk_prob = config.norm_topk_prob
        self.scoring_func: Literal["softmax", "sigmoid"] = scoring_func
        self.gate = config.proj_gate.make()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        self.gate.reset_parameters()

    @override
    def forward(self, x: Tensor, **kwargs: object) -> tuple[Tensor, Tensor, Tensor]:
        """Return (weights, indices, logits).

        ``weights`` and ``indices`` are shape ``[T, top_k]``; ``logits``
        is ``[T, num_experts]`` (pre-activation, used by the load-
        balance loss for softmax routing).
        """
        del kwargs
        logits = self.gate(x)
        if self.scoring_func == "sigmoid":
            scores = logits.sigmoid()
        else:
            scores = logits.softmax(dim=-1)
        _, indices = self._selection(scores).topk(self.top_k, dim=-1)
        weights = scores.gather(-1, indices)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-20)
        return weights, indices, logits

    def _selection(self, scores: Tensor) -> Tensor:
        """Rank experts for the top-k pick; the gate weights stay ``scores``."""
        return scores


class SoftmaxRouter(Router):
    """Switch Transformer routing: softmax gate, balanced by an auxiliary loss.

    ``MoE`` computes the load-balancing loss from the logits this returns.
    """

    class Config(Makes["SoftmaxRouter"], Router.Config, kw_only=False):
        _: KW_ONLY

        jitter_noise: float = 0.0
        """Multiplicative uniform noise scale for training regularization."""

    def __init__(self, config: Config) -> None:
        super().__init__(config, scoring_func="softmax")
        self.jitter_noise = config.jitter_noise

    @override
    def forward(self, x: Tensor, **kwargs: object) -> tuple[Tensor, Tensor, Tensor]:
        if self.training and self.jitter_noise > 0:
            x = x * torch.empty_like(x).uniform_(
                1 - self.jitter_noise,
                1 + self.jitter_noise,
            )
        return super().forward(x, **kwargs)


class SigmoidRouter(Router):
    """DeepSeek-V3 / Kimi-K2 routing: sigmoid gate, aux-loss-free.

    A per-expert ``e_score_correction_bias`` shifts *selection* but not the
    returned gate weights, so the load balancer steers assignment without
    an auxiliary loss. Optional grouped top-k partitions the experts into
    ``n_group`` groups and keeps only ``topk_group`` of them per token.
    """

    class Config(Makes["SigmoidRouter"], Router.Config, kw_only=False):
        _: KW_ONLY

        norm_topk_prob: bool = True
        """Renormalize the top-k weights to sum to 1 after selection."""

        use_correction_bias: bool = True
        """Maintain ``e_score_correction_bias`` for aux-loss-free balancing."""

        routed_scaling_factor: float = 1.0
        """Multiplier on top-k weights. DSV3 uses 2.5; Kimi-K2 uses 2.827."""

        n_group: int = 1
        """Number of expert groups for grouped top-k (1 = no grouping)."""

        topk_group: int = 1
        """Number of groups to keep when ``n_group > 1``."""

    def __init__(self, config: Config) -> None:
        if config.num_experts % config.n_group != 0:
            raise ValueError(
                f"num_experts={config.num_experts} must be divisible by "
                f"n_group={config.n_group}.",
            )
        if config.topk_group > config.n_group:
            raise ValueError(
                f"topk_group={config.topk_group} > n_group={config.n_group}.",
            )
        if config.n_group > 1:
            eligible = config.topk_group * (config.num_experts // config.n_group)
            if config.top_k > eligible:
                raise ValueError(
                    f"top_k={config.top_k} exceeds the {eligible} experts "
                    f"eligible after grouped routing (topk_group="
                    f"{config.topk_group} groups of "
                    f"{config.num_experts // config.n_group}).",
                )
        super().__init__(config, scoring_func="sigmoid")
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.e_score_correction_bias: Tensor | None
        if config.use_correction_bias:
            # Gradient-free: adjusted during training by the load
            # balancer, not by autograd. Buffer so load_state_dict
            # handles it without requires_grad surprises.
            self.register_buffer(
                "e_score_correction_bias",
                torch.zeros(config.num_experts),
            )
        else:
            self.e_score_correction_bias = None

    @override
    def reset_parameters(self) -> None:
        super().reset_parameters()
        if self.e_score_correction_bias is not None:
            self.e_score_correction_bias.zero_()

    @override
    def forward(self, x: Tensor, **kwargs: object) -> tuple[Tensor, Tensor, Tensor]:
        weights, indices, logits = super().forward(x, **kwargs)
        return weights * self.routed_scaling_factor, indices, logits

    @override
    def _selection(self, scores: Tensor) -> Tensor:
        # Bias shifts which experts are picked, not the returned gate
        # weight (DSV3 decouples the two).
        selection = (
            scores + self.e_score_correction_bias
            if self.e_score_correction_bias is not None
            else scores
        )
        if self.n_group > 1:
            selection = self._mask_inactive_groups(selection)
        return selection

    def _mask_inactive_groups(self, selection: Tensor) -> Tensor:
        """Keep only ``topk_group`` groups live (DSV3 grouped routing)."""
        t = selection.shape[0]
        group_size = self.num_experts // self.n_group
        grouped = selection.view(t, self.n_group, group_size)
        # DSV3 convention: group score = sum of top-2 within the group.
        top2 = grouped.topk(min(2, group_size)).values
        group_scores = top2.sum(dim=2)
        top_groups = group_scores.topk(self.topk_group).indices
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, top_groups, True)
        expert_mask = group_mask.unsqueeze(2).expand(-1, -1, group_size).reshape(t, -1)
        return selection.masked_fill(~expert_mask, -inf)


class MoE(nn.Module):
    """Mixture-of-experts layer.

    Drop-in replacement for FFN. Routes each token to top-k experts
    via a :class:`Router`, plus optional always-active shared experts
    summed onto every token. Dispatch is sort-and-dispatch: tokens
    are grouped by expert so each *active* expert runs exactly one
    contiguous forward (vs. one forward per registered expert in the
    mask-per-expert form).

    Softmax routing stores the Switch Transformer load-balancing
    auxiliary loss in ``_aux_loss`` during training. Sigmoid routing
    is aux-loss-free (the bias in :class:`SigmoidRouter` handles
    balance); ``aux_loss_weight`` is ignored.
    """

    class Config(Fig["MoE"], kw_only=False):
        channels_in: int = -1
        """Number of input channels (-1 to infer from channels_out)."""

        channels_out: int = -1
        """Number of output channels (-1 to infer from channels_in)."""

        _: KW_ONLY

        router: TokenRouterConfig = field(
            default_factory=partial[SoftmaxRouter.Config](SoftmaxRouter.Config),
        )
        """Token-to-expert assignment. Its ``num_experts`` is how many experts
        ``MoE`` builds from the ``expert`` template."""

        expert: Makeable[TensorModule] = field(default_factory=SwiGLU.Config)
        """Routed expert module config."""

        num_shared_experts: int = 0
        """Always-active experts summed onto every token's output.
        DSV3/Kimi-K2 use 1. 0 = no shared experts."""

        shared_expert: Makeable[TensorModule] = field(default_factory=SwiGLU.Config)
        """Shared expert config (instantiated ``num_shared_experts`` times).
        Ignored when ``num_shared_experts=0``."""

        aux_loss_weight: float = 0.01
        """Weight for the load-balancing auxiliary loss.
        Applied only with softmax routing (sigmoid is aux-loss-free)."""

        depth_index: DepthIndex = ()
        """Block depth index for depth-scaled init (-1 = no scaling)."""

        experts_kernel: Makeable[ExpertsKernel] | None = None
        """Runs the routed experts in place of the loop over them; None loops.
        Only the loop has a backward, so a kernel serves inference."""

        @override
        def finalize(self) -> Self:
            if self.channels_in == -1:
                self.channels_in = self.channels_out
            if self.channels_out == -1:
                self.channels_out = self.channels_in
            self.router.channels_in = self.channels_in
            for cfg in (self.expert, self.shared_expert):
                propagate_attr(
                    cfg,
                    "channels_in",
                    self.channels_in,
                    protocol=ChannelsIn,
                )
                propagate_attr(
                    cfg,
                    "channels_out",
                    self.channels_out,
                    protocol=ChannelsOut,
                )
                propagate_attr(
                    cfg,
                    "depth_index",
                    self.depth_index,
                    protocol=HasDepthIndex,
                )
                # Each expert shards intra-expert over the tp dim (its own
                # block style handles the split alignment).
                if isinstance(cfg, Shardable) and cfg.shard is None:
                    cfg.shard = "colwise"
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.num_experts = config.router.num_experts
        self.top_k = config.router.top_k
        self.channels_out = config.channels_out
        self.aux_loss_weight = config.aux_loss_weight
        self.depth_index = config.depth_index
        self.router = config.router.make()
        experts: list[nn.Module] = []
        for _ in range(self.num_experts):
            expert = config.expert.make()
            assert isinstance(expert, nn.Module)
            experts.append(expert)
        self.experts = nn.ModuleList(experts)
        shared_experts: list[nn.Module] = []
        for _ in range(config.num_shared_experts):
            expert = config.shared_expert.make()
            assert isinstance(expert, nn.Module)
            shared_experts.append(expert)
        self.shared_experts = nn.ModuleList(shared_experts)
        # On the host whatever device builds the module: it is neither parameter nor
        # buffer, so a model built on meta (``Qwen3.from_checkpoint``) and loaded by
        # assignment would keep a meta loss that no move can copy.
        self._aux_loss = torch.zeros((), device="cpu")
        self.experts_kernel = (
            None if config.experts_kernel is None else config.experts_kernel.make()
        )
        self._bind_kernel()
        # An assigning load (``Qwen3.from_checkpoint``) replaces each expert weight,
        # as a move does.
        self.register_load_state_dict_post_hook(self._bind_after_load)

    @property
    def aux_loss(self) -> Tensor:
        """Return this forward's weighted load-balancing penalty."""
        return self._aux_loss

    @override
    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse)
        self._aux_loss = fn(self._aux_loss)
        # A move replaces each expert weight, which unties whatever the kernel kept.
        self._bind_kernel()
        return self

    @override
    def __setstate__(self, state: dict[str, object]) -> None:
        super().__setstate__(state)
        # ``copy.deepcopy`` clones each weight apart from the kernel's tensor it viewed.
        self._bind_kernel()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        self._aux_loss = self._aux_loss.new_zeros(())
        self.router.reset_parameters()
        for group in (self.experts, self.shared_experts):
            for expert in group:
                if isinstance(expert, HasResetParameters):
                    expert.reset_parameters()

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        shape = x.shape
        x_flat = x.reshape(-1, shape[-1])
        y = self._route(x_flat, **kwargs)
        for shared in self.shared_experts:
            y = y + cast(Tensor, shared(x_flat, **kwargs))
        return y.reshape(*shape[:-1], self.channels_out)

    def _route(self, x_flat: Tensor, **kwargs: object) -> Tensor:
        """Run each token's routed experts, and keep the load-balancing loss."""
        weights, indices, logits = self.router(x_flat, **kwargs)
        if (
            self.training
            and self.aux_loss_weight > 0
            and self.router.scoring_func == "softmax"
        ):
            self._aux_loss = self._load_balance_loss(logits, indices)
        else:
            self._aux_loss = logits.new_zeros(())

        return self._routed(x_flat, weights, indices, **kwargs)

    def _routed(
        self,
        x_flat: Tensor,
        weights: Tensor,
        indices: Tensor,
        **kwargs: object,
    ) -> Tensor:
        """Run the routed experts through the kernel, or the loop without one."""
        if self.experts_kernel is not None:
            return self.experts_kernel(x_flat, weights, indices, **kwargs)
        return self._dispatch_routed(
            x_flat,
            weights,
            indices,
            x_flat.shape[0],
            **kwargs,
        )

    # Produces one expert forward per *active* expert (at most ``top_k * rows``,
    # typically ≪ ``num_experts`` for large MoEs). Numerically equivalent to the mask-
    # per-expert form.
    def _dispatch_routed(
        self,
        x_flat: Tensor,
        weights: Tensor,
        indices: Tensor,
        rows: int,
        **kwargs: object,
    ) -> Tensor:
        """Sort (token, expert) pairs by expert; dispatch contiguously."""
        # Within an expert, rows go slot-major then by token, as Hugging Face's
        # experts loop gathers them: a CPU matmul's row result depends on where
        # the row sits, so any other order breaks bit parity with its checkpoints.
        k = indices.shape[1]
        flat_idx = indices.T.reshape(-1)
        flat_w = weights.T.reshape(-1)
        token_ix = (
            torch.arange(rows, device=x_flat.device).unsqueeze(0).expand(k, -1)
        ).reshape(-1)

        order = flat_idx.argsort(stable=True)
        sorted_expert = flat_idx[order]
        sorted_tok = token_ix[order]
        sorted_w = flat_w[order]

        unique_consecutive = cast(
            Callable[..., tuple[Tensor, Tensor]],
            torch.unique_consecutive,
        )
        active, counts = unique_consecutive(sorted_expert, return_counts=True)
        offsets = torch.cumsum(counts, dim=0)
        starts = torch.cat([offsets.new_zeros(1), offsets[:-1]])

        y = x_flat.new_zeros(x_flat.shape[0], self.channels_out)
        active_values = cast(Sequence[int], active.tolist())
        starts_values = cast(Sequence[int], starts.tolist())
        counts_values = cast(Sequence[int], counts.tolist())
        for expert_index, expert_id in enumerate(active_values):
            start = starts_values[expert_index]
            end = start + counts_values[expert_index]
            tok_slice = sorted_tok[start:end]
            w_slice = sorted_w[start:end].unsqueeze(1)
            x_e = x_flat.index_select(0, tok_slice)
            expert_out = cast(Tensor, self.experts[expert_id](x_e, **kwargs))
            y.index_add_(0, tok_slice, expert_out * w_slice)
        return y

    def _load_balance_loss(self, logits: Tensor, indices: Tensor) -> Tensor:
        """Switch Transformer load-balancing loss (softmax routing only)."""
        t = logits.shape[0]
        probs = logits.softmax(dim=1)
        counts = torch.zeros(self.num_experts, device=logits.device, dtype=logits.dtype)
        for k in range(self.top_k):
            counts.scatter_add_(
                0,
                indices[:, k],
                torch.ones(t, device=logits.device, dtype=logits.dtype),
            )
        freq = counts / (t * self.top_k)
        mean_probs = probs.mean(dim=0)
        return self.num_experts * (freq * mean_probs).sum() * self.aux_loss_weight

    def _bind_after_load(self, module: nn.Module, incompatible_keys: object) -> None:
        """Hand the kernel the experts a state dict just loaded."""
        del module, incompatible_keys
        self._bind_kernel()

    def _bind_kernel(self) -> None:
        """Hand the kernel, if there is one, the experts."""
        if self.experts_kernel is not None:
            self.experts_kernel.bind(self.experts)
