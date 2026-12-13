"""Huginn's recurrent-depth transformer: a prelude, a looped core, a coda.

A port of ``RecurrentGPT`` and its ``SandwichBlock`` from
seal-rg/recurrent-pretraining ``recpre/model_dynamic.py`` at commit
1ea7220ec7eb42d13e89db0663df254d0bcdc28e (Apache-2.0; parts Lightning AI,
Apache-2.0), configured as ``recpre/model_registry.py``'s ``nebel-raven-3.5b``:
sandwich-normed blocks, a linear adapter injecting the embedding at every
iteration, the Takase initialization, a state drawn like the embedding, and
weights tied between the token table and the head. ``scripts/recpre_parity.py``
compares it with theirs bit for bit.

Construction order is theirs on purpose: every initializer draws from torch's
generator when it is built, so the blocks are built before the token table, the
table draws its default normal and is then redrawn truncated, and the head draws
a table that tying discards. Registration order is theirs too: the parameters
are clipped and grouped in that order.

The forward of a training step draws the iteration counts from the injected
``sampler`` and the initial state from torch's generator; an evaluation passes
its own counts, as their ``validate`` passes ``num_steps_pair``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from typing import Protocol, Self, cast, override

import functools
import math

from configgle import Fig, Makeable
from torch import Tensor, nn

import torch

from priml.cost import (
    Cost,
    cost,
    elementwise_cost,
    matmul_cost,
    reduction_cost,
    traffic,
)
from priml.model.attention.kernel import SdpaFused
from priml.model.attention.rope import HuggingFaceFrequencies, RoPE, rotation_cost
from priml.model.custom_types import AttentionKernel
from priml.model.norm import RMSNorm
from priml.model.swiglu import silu


class IterationSampler(Protocol):
    """Draws a step's iteration counts: without, then with, gradient."""

    def __call__(self, step: int, *, training: bool) -> tuple[Tensor, Tensor]:
        """Return ``(n, k)`` for step ``step``, both ``int64``."""
        ...


class PoissonLognormalFilling:
    """Their ``poisson-lognormal-filling`` scheme: ``r ~ Poisson(e^tau) + 1``.

    ``tau ~ N(log(t + s) - sigma^2 / 2, sigma)`` with ``sigma = 0.5``, ``t``
    the mean recurrence less the backpropagated depth and ``s`` that depth;
    the last ``min(s, r)`` iterations carry gradient, the rest none. Each step
    seeds a generator of its own with ``514229 + step`` (their ``lockstep_n``:
    every rank draws the same counts), so a step's counts depend on nothing
    but the step. Outside training the counts are the mean recurrence, none
    with gradient.

    Each call first draws one float from torch's generator, as theirs does
    to ask whether it runs on the meta device (``torch.rand((1,)).is_meta``):
    the draw moves every later state the model samples.
    """

    class Config(Fig["PoissonLognormalFilling"]):
        """The mean depth the counts center on, and how many carry gradient."""

        mean_recurrence: int = 32
        """Mean iterations, ``r`` bar (``mean_recurrence``)."""

        mean_backprop_depth: int = 8
        """Iterations differentiated, ``s`` (``mean_backprop_depth``)."""

    def __init__(self, config: Config) -> None:
        self.mean_recurrence = config.mean_recurrence
        self.mean_backprop_depth = config.mean_backprop_depth

    def __call__(self, step: int, *, training: bool) -> tuple[Tensor, Tensor]:
        """Draw ``(n, k)`` as ``randomized_iteration_sampler`` does.

        Args:
          step: Training steps taken, this one included (their ``model.step``).
          training: Whether the model trains; otherwise the mean depth.

        Returns:
          n: Iterations without gradient, ``int64``.
          k: Iterations with gradient, ``int64``.

        """
        torch.rand((1,))
        if not training:
            return torch.as_tensor(self.mean_recurrence), torch.as_tensor(0)
        generator = torch.Generator()
        generator.manual_seed((514_229 + step) % (2**31 - 1))
        t = max(self.mean_recurrence - self.mean_backprop_depth, 0)
        s = self.mean_backprop_depth
        sigma = 0.5
        mu = math.log(t + s) - (sigma**2 / 2)
        rate = torch.zeros((1,)).log_normal_(mean=mu, std=sigma, generator=generator)
        # A list holding the 1-element tensor, as theirs: the counts come out
        # ``[1, 1]``, the shape every later tensor of the step inherits.
        p = torch.poisson(torch.tensor([rate]), generator=generator) + 1
        n = torch.clamp(p - s, min=0)
        k = torch.minimum(torch.as_tensor(s), p)
        return n.to(dtype=torch.long), k.to(dtype=torch.long)


class RmsNorm(nn.Module):
    """Their ``RMSNorm_llama``: normalize in float32, cast back, then scale."""

    class Config(Fig["RmsNorm"]):
        """Width and epsilon."""

        channels_in: int = -1
        """Normalized width; -1 takes the owner's."""

        eps: float = 1e-6
        """Added to the mean square (``norm_eps``)."""

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Count priml's affine RMS norm: the same square, mean, rsqrt, and scale.

            Args:
              seq_len: Tokens per sequence.
              batch_size: Sequences per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, forwarded.

            Returns:
              cost: Whole-invocation FLOPs and logical bytes.

            """
            norm = RMSNorm.Config(channels_in=self.channels_in, elementwise_affine=True)
            return cost(
                norm,
                seq_len=seq_len,
                batch_size=batch_size,
                dtype=dtype,
                **kwargs,
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.eps = config.eps
        self.weight = nn.Parameter(torch.ones(config.channels_in))

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return ``x`` over its root mean square, times the learned scale."""
        with torch.autocast(enabled=False, device_type=x.device.type):
            wide = x.float()
            return (
                wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + self.eps)
            ).type_as(x) * self.weight


class Linear(nn.Linear):
    """A bias-free ``nn.Linear`` drawing only its own initializer, as theirs does.

    Their ``Linear`` overrides ``reset_parameters``, so torch's Kaiming draw
    never runs; building with torch's would consume the generator twice.
    """

    def __init__(
        self,
        channels_in: int,
        channels_out: int,
        *,
        init_weight: Callable[[Tensor], object],
    ) -> None:
        self.init_weight = init_weight
        super().__init__(
            channels_in,
            channels_out,
            bias=False,  # pragma: no mutate[truthiness] -- nn.Linear reads only its truth.
        )

    @override
    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Draw the weight from ``init_weight``."""
        self.init_weight(self.weight)


class Attention(nn.Module):
    """Their ``CausalSelfAttention``: fused q/k/v, learned q/k biases, RoPE, SDPA."""

    class Config(Fig["Attention"]):
        """Width, heads, the rotary table, the kernel, and the two init scales."""

        channels_in: int = -1
        """Width; -1 takes the block's."""

        num_heads: int = 55
        """Query heads (``num_attention_heads``)."""

        num_heads_kv: int = 55
        """Key and value heads (``num_key_value_heads``)."""

        rope: RoPE.Config = field(
            default_factory=lambda: RoPE.Config(
                frequencies=HuggingFaceFrequencies.Config(base=50_000.0),
            ),
        )
        """Rotary factors; ``channels_head`` is set from the width."""

        kernel: Makeable[AttentionKernel] = field(default_factory=SdpaFused.Config)
        """Causal softmax attention; their ``sdpa`` provider."""

        std: float = -1.0
        """Init scale of q, k, and v; -1 takes the block's."""

        std_out: float = -1.0
        """Init scale of the output projection; -1 takes the block's."""

        @override
        def finalize(self) -> Self:
            self.rope.channels_head = self.channels_in // self.num_heads
            return super().finalize()

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Count the q/k/v product, the q/k biases, the repeat, rotary, the kernel, the output.

            Args:
              seq_len: Tokens per sequence.
              batch_size: Sequences per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, forwarded to every child.

            Returns:
              cost: Whole-invocation FLOPs and logical bytes.

            """
            rows = seq_len * batch_size
            c = self.channels_in
            channels_head = c // self.num_heads
            width_kv = self.num_heads_kv * channels_head
            bus = {"seq_len": seq_len, "batch_size": batch_size, "dtype": dtype}
            # Each head's keys and values are copied out ``repeats`` times; the
            # adjoint sums the copies back.
            repeated = 2 * c if self.num_heads != self.num_heads_kv else 0
            return (
                matmul_cost(
                    channels_in=c,
                    channels_out=c + 2 * width_kv,
                    rows=rows,
                    dtype=dtype,
                )
                + elementwise_cost(
                    primal=2 * c * rows,
                    adjoint=0,
                    channels=2 * c,
                    params=2 * c,
                    rows=rows,
                    dtype=dtype,
                    adjoint_inputs=1,
                )
                + traffic(
                    "primal",
                    "elementwise",
                    elements=rows * (2 * width_kv + repeated) if repeated else 0,
                    dtype=dtype,
                )
                + reduction_cost(
                    input_elements=rows * repeated,
                    output_groups=rows * 2 * width_kv if repeated else 0,
                    dtype=dtype,
                    phase="adjoint",
                )
                + cost(self.rope, **bus, **kwargs)
                + rotation_cost(
                    self.rope,
                    rows=rows,
                    dtype=dtype,
                    channels_head=channels_head,
                    heads=2 * self.num_heads,
                )
                + cost(
                    self.kernel,
                    **bus,
                    num_heads=self.num_heads,
                    channels_head=channels_head,
                    **kwargs,
                )
                + matmul_cost(channels_in=c, channels_out=c, rows=rows, dtype=dtype)
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        c = config.channels_in
        self.num_heads = config.num_heads
        self.num_heads_kv = config.num_heads_kv
        self.channels_head = c // config.num_heads
        width_kv = self.num_heads_kv * self.channels_head
        self.chunks = [c, width_kv, width_kv]
        std = config.std
        self.proj_qkv = Linear(
            c,
            c + 2 * width_kv,
            init_weight=lambda w: _init_qkv(w, std=std, chunks=self.chunks),
        )
        self.bias_qk = nn.Parameter(
            torch.zeros(2, 1, self.num_heads, self.channels_head),
        )
        std_out = config.std_out
        self.proj_out = Linear(
            c,
            c,
            init_weight=lambda w: truncated_normal(w, std=std_out),
        )
        self.rope = config.rope.make()
        self.kernel = config.kernel.make()

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return the attention output, ``[B, S, C]``."""
        b, s, c = x.shape
        q, k, v = self.proj_qkv(x).split(self.chunks, dim=2)
        q = q.view(b, s, self.num_heads, self.channels_head)
        k = _repeat_kv(
            k.view(b, s, self.num_heads_kv, self.channels_head),
            self.num_heads // self.num_heads_kv,
        )
        v = _repeat_kv(
            v.view(b, s, self.num_heads_kv, self.channels_head),
            self.num_heads // self.num_heads_kv,
        )
        bias_q, bias_k = self.bias_qk.split(1, dim=0)
        q, k = (q + bias_q).to(q.dtype), (k + bias_k).to(q.dtype)
        cos, sin = self.rope(torch.arange(s, device=x.device))
        q, k = RoPE.rotate(q, k, cos, sin, interleave=True)
        y = self.kernel(q, k, v, is_causal=True)
        return self.proj_out(y.reshape(b, s, c).contiguous())


class GatedMlp(nn.Module):
    """Their ``GatedMLP``: one fused input projection split into SiLU gate and value."""

    class Config(Fig["GatedMlp"]):
        """Widths and the two init scales."""

        channels_in: int = -1
        """Width; -1 takes the block's."""

        channels_hidden: int = 17_920
        """Inner width (``intermediate_size``)."""

        std: float = -1.0
        """Init scale of both input halves; -1 takes the block's."""

        std_out: float = -1.0
        """Init scale of the output projection; -1 takes the block's."""

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Count the fused input product, SiLU, the gating product, the output.

            Args:
              seq_len: Tokens per sequence.
              batch_size: Sequences per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, unread.

            Returns:
              cost: Whole-invocation FLOPs and logical bytes.

            """
            del kwargs
            rows = seq_len * batch_size
            c, hidden = self.channels_in, self.channels_hidden
            return (
                matmul_cost(
                    channels_in=c,
                    channels_out=2 * hidden,
                    rows=rows,
                    dtype=dtype,
                )
                + cost(silu, channels=rows * hidden, dtype=dtype)
                + elementwise_cost(
                    primal=rows * hidden,
                    adjoint=2 * rows * hidden,
                    channels=rows * hidden,
                    dtype=dtype,
                    inputs=2,
                    adjoint_inputs=3,
                    adjoint_outputs=2,
                )
                + matmul_cost(
                    channels_in=hidden,
                    channels_out=c,
                    rows=rows,
                    dtype=dtype,
                )
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        std, std_out = config.std, config.std_out
        self.proj_in = Linear(
            config.channels_in,
            2 * config.channels_hidden,
            init_weight=lambda w: _init_glu(w, std=std),
        )
        self.proj_out = Linear(
            config.channels_hidden,
            config.channels_in,
            init_weight=lambda w: truncated_normal(w, std=std_out),
        )

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return ``proj_out(silu(gate) * value)``."""
        gate, value = self.proj_in(x).chunk(2, dim=-1)
        return self.proj_out(silu(gate) * value)


class SandwichBlock(nn.Module):
    """Their ``SandwichBlock``: each sublayer normed before and after its residual."""

    class Config(Fig["SandwichBlock"]):
        """Width, the four norms, attention, and the MLP, in their order."""

        channels_in: int = -1
        """Width; -1 takes the model's."""

        std: float = -1.0
        """Init scale of the input projections; -1 takes the model's."""

        std_out: float = -1.0
        """Init scale of the output projections; -1 takes the model's."""

        norm1: RmsNorm.Config = field(default_factory=RmsNorm.Config)
        """Norm before attention (``norm_1``)."""

        attn: Attention.Config = field(default_factory=Attention.Config)
        """Attention (``attn``)."""

        norm2: RmsNorm.Config = field(default_factory=RmsNorm.Config)
        """Norm of the attention residual (``norm_2``)."""

        ffn: GatedMlp.Config = field(default_factory=GatedMlp.Config)
        """MLP (``mlp``)."""

        norm3: RmsNorm.Config = field(default_factory=RmsNorm.Config)
        """Norm before the MLP (``norm_3``)."""

        norm4: RmsNorm.Config = field(default_factory=RmsNorm.Config)
        """Norm of the MLP residual (``norm_4``)."""

        @override
        def finalize(self) -> Self:
            for child in (
                self.norm1,
                self.attn,
                self.norm2,
                self.ffn,
                self.norm3,
                self.norm4,
            ):
                if child.channels_in == -1:
                    child.channels_in = self.channels_in
            for child in (self.attn, self.ffn):
                if child.std == -1.0:
                    child.std = self.std
                if child.std_out == -1.0:
                    child.std_out = self.std_out
            return super().finalize()

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Count the four norms, attention, the MLP, and the two residual adds.

            Args:
              seq_len: Tokens per sequence.
              batch_size: Sequences per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, forwarded to every child.

            Returns:
              cost: Whole-invocation FLOPs and logical bytes.

            """
            run = functools.partial(
                cost,
                seq_len=seq_len,
                batch_size=batch_size,
                dtype=dtype,
                **kwargs,
            )
            rows = seq_len * batch_size
            residual = elementwise_cost(
                primal=rows * self.channels_in,
                adjoint=0,
                channels=self.channels_in,
                rows=rows,
                dtype=dtype,
                inputs=2,
                adjoint_inputs=1,
                adjoint_outputs=2,
            )
            return (
                run(self.norm1)
                + run(self.attn)
                + run(self.norm2)
                + run(self.ffn)
                + run(self.norm3)
                + run(self.norm4)
                + residual.tile(2)
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.norm1 = config.norm1.make()
        self.attn = config.attn.make()
        self.norm2 = config.norm2.make()
        self.ffn = config.ffn.make()
        self.norm3 = config.norm3.make()
        self.norm4 = config.norm4.make()

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return ``n4(h + mlp(n3(h)))`` for ``h = n2(x + attn(n1(x)))``."""
        x = self.norm2(self.attn(self.norm1(x)) + x)
        return self.norm4(self.ffn(self.norm3(x)) + x)


class RecurrentGpt(nn.Module):
    """Their ``RecurrentGPT``: prelude, adapter, a core iterated ``n + k`` times, coda."""

    class Config(Fig["RecurrentGpt"]):
        """Vocabulary, width, the three stacks, and the iteration-count sampler."""

        vocab_size: int = 65_536
        """Token-table rows (``padded_vocab_size``)."""

        channels_in: int = 5_280
        """Width (``n_embd``)."""

        num_layers_prelude: int = 2
        """Blocks before the recurrence (``n_layers_in_prelude``)."""

        num_layers_core: int = 4
        """Blocks iterated (``n_layers_in_recurrent_block``)."""

        num_layers_coda: int = 2
        """Blocks after the recurrence (``n_layers_in_coda``)."""

        block: SandwichBlock.Config = field(default_factory=SandwichBlock.Config)
        """Template every block is built from."""

        norm_out: RmsNorm.Config = field(default_factory=RmsNorm.Config)
        """Norm after the core and again after the coda (``ln_f``)."""

        sampler: PoissonLognormalFilling.Config = field(
            default_factory=PoissonLognormalFilling.Config,
        )
        """Training iteration counts; its mean also sets the init depth."""

        checkpoint: Makeable[Callable[..., Tensor]] | None = None
        """Recomputes each differentiated iteration in backward (their
        ``per-iteration`` activation checkpointing); ``None`` stores it."""

        @override
        def finalize(self) -> Self:
            # Takase et al.: every weight at variance 2 / (5 h), the outputs
            # also over 2 l for l the expected depth unrolled.
            depth = (
                self.num_layers_prelude
                + self.num_layers_coda
                + self.num_layers_core * self.sampler.mean_recurrence
            )
            std = cast(float, (2 / (5 * self.channels_in)) ** 0.5)
            if self.block.channels_in == -1:
                self.block.channels_in = self.channels_in
            if self.block.std == -1.0:
                self.block.std = std
            if self.block.std_out == -1.0:
                self.block.std_out = std / cast(float, (2 * depth) ** 0.5)
            if self.norm_out.channels_in == -1:
                self.norm_out.channels_in = self.channels_in
            return super().finalize()

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Count one training forward and backward at the sampler's mean depth.

            The core runs ``max(r - s, 0)`` iterations without gradient, which
            cost their primal alone, then ``min(s, r)`` with, for ``r`` the
            mean recurrence and ``s`` the backpropagated depth. Activation
            recomputation is not counted (MFU, not HFU). The head is tied to
            the token table, so it owns no parameters of its own.

            Args:
              seq_len: Tokens per sequence.
              batch_size: Sequences per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, forwarded to every child.

            Returns:
              cost: Whole-invocation FLOPs and logical bytes.

            """
            run = functools.partial(
                cost,
                seq_len=seq_len,
                batch_size=batch_size,
                dtype=dtype,
                **kwargs,
            )
            rows = seq_len * batch_size
            c, vocab = self.channels_in, self.vocab_size
            mean, backprop = (
                self.sampler.mean_recurrence,
                self.sampler.mean_backprop_depth,
            )
            table = vocab * c
            # The lookup gathers rows; its adjoint scatter-adds them into the table.
            embed = (
                Cost(params=table, params_active=table)
                + traffic("primal", "selection", elements=2 * rows * c, dtype=dtype)
                + traffic(
                    "adjoint",
                    "selection",
                    elements=2 * rows * c + table,
                    flops=rows * c,
                    dtype=dtype,
                )
                + elementwise_cost(
                    primal=rows * c,
                    adjoint=rows * c,
                    channels=c,
                    rows=rows,
                    dtype=dtype,
                )
            )
            # A normal draw, a truncated redraw, and the scale; no gradient.
            state = traffic(
                "primal",
                "elementwise",
                elements=4 * rows * c,
                flops=rows * c,
                dtype=dtype,
            )
            iteration = (
                traffic("primal", "elementwise", elements=4 * rows * c, dtype=dtype)
                + matmul_cost(channels_in=2 * c, channels_out=c, rows=rows, dtype=dtype)
                + run(self.block).tile(
                    self.num_layers_core,
                    copies=self.num_layers_core,
                )
            )
            core = (
                Cost(params=iteration.params, params_active=iteration.params_active)
                + iteration.only("primal").tile(max(mean - backprop, 0))
                + iteration.tile(min(backprop, mean), copies=0)
            )
            stacks = self.num_layers_prelude + self.num_layers_coda
            head = matmul_cost(
                channels_in=c,
                channels_out=vocab,
                rows=rows,
                dtype=dtype,
            ).tile(1, copies=0)
            return (
                embed
                + run(self.block).tile(stacks, copies=stacks)
                + state
                + core
                + run(self.norm_out).tile(2)
                + head
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        c = config.channels_in
        std = config.block.std
        self.std = std
        self.embed_scale = cast(float, c**0.5)
        self.mean_recurrence = config.sampler.mean_recurrence
        self.sampler: IterationSampler = config.sampler.make()
        self.checkpoint = (
            None if config.checkpoint is None else config.checkpoint.make()
        )
        # Built in their order (see the module doc), registered in theirs below.
        prelude = nn.ModuleList(
            [config.block.make() for _ in range(config.num_layers_prelude)],
        )
        adapter = Linear(2 * c, c, init_weight=lambda w: truncated_normal(w, std=std))
        core = nn.ModuleList(
            [config.block.make() for _ in range(config.num_layers_core)],
        )
        coda = nn.ModuleList(
            [config.block.make() for _ in range(config.num_layers_coda)],
        )
        self.embed = nn.Embedding(config.vocab_size, c)
        self.prelude = prelude
        self.adapter = adapter
        self.core = core
        self.coda = coda
        self.norm_out = config.norm_out.make()
        self.lm_head = Linear(
            c,
            config.vocab_size,
            init_weight=lambda w: truncated_normal(w, std=std),
        )
        self.lm_head.weight = self.embed.weight
        with torch.no_grad():
            truncated_normal(self.embed.weight, std=std)

    @override
    def forward(
        self,
        media: Tensor,
        num_steps: Tensor | None = None,
        *,
        step: int = 0,
    ) -> Tensor:
        """Return next-token logits, float32 ``[B, S, V]``.

        Args:
          media: Token ids, ``[B, S]``.
          num_steps: ``[n, k]``: iterations without gradient, then with;
            ``None`` draws them from the sampler.
          step: Training steps taken, this one included; what the sampler
            draws for.

        Returns:
          logits: Float32 logits.

        """
        embedded = self.embed(media) * self.embed_scale
        for block in self.prelude:
            embedded = block(embedded)
        x = self.recur(embedded, num_steps, step=step)
        for block in self.coda:
            x = block(x)
        return self.lm_head(self.norm_out(x)).float()

    def recur(self, embedded: Tensor, num_steps: Tensor | None, *, step: int) -> Tensor:
        """Their ``iterate_forward``: the drawn state through ``n`` then ``k`` iterations.

        Args:
          embedded: The prelude's output, ``[B, S, C]``.
          num_steps: ``[n, k]``, or ``None`` to draw them after the state, as
            theirs draws them.
          step: The step the sampler draws for.

        Returns:
          state: The last state through ``norm_out``.

        """
        x = self.initial_state(embedded)
        n, k = (
            self.sampler(step, training=self.training)
            if num_steps is None
            else num_steps
        )
        with torch.no_grad():
            for _ in range(int(n)):
                x = self.iterate(x, embedded)
        for _ in range(int(k)):
            x = (
                self.iterate(x, embedded)
                if self.checkpoint is None
                else self.checkpoint(self.iterate, x, embedded)
            )
        return self.norm_out(x)

    def initial_state(self, embedded: Tensor) -> Tensor:
        """Their ``like-init`` state: a draw thrown away, a truncated normal, the scale.

        Args:
          embedded: The prelude's output, whose shape and dtype the state takes.

        Returns:
          state: The core's first input, ``[B, S, C]``.

        """
        x = torch.randn_like(embedded)
        truncated_normal(x, std=self.std)
        return x * self.embed_scale

    def iterate(self, x: Tensor, embedded: Tensor) -> Tensor:
        """One core iteration: the adapter over ``[x, e]``, then the core blocks."""
        x = self.adapter(torch.cat([x, embedded], dim=-1))
        for block in self.core:
            x = block(x)
        return x


def truncated_normal(w: Tensor, *, std: float) -> None:
    """Their ``wrapped_trunc_normal``: torch's truncated normal, cut at 3 std."""
    nn.init.trunc_normal_(w, std=std, a=-3 * std, b=3 * std)


@torch.no_grad()
def _init_qkv(w: Tensor, *, std: float, chunks: list[int]) -> None:
    """Their ``init_qkv``: draw q, k, v as separate tensors, in order, then copy."""
    parts = [w.new_empty([rows, w.shape[1]]) for rows in chunks]
    for part in parts:
        truncated_normal(part, std=std)
    w.copy_(torch.cat(parts, dim=0).contiguous())


# Both halves at the input scale: their ``init_glu`` is passed ``w1_std`` twice.
@torch.no_grad()
def _init_glu(w: Tensor, *, std: float) -> None:
    """Their ``init_glu``: draw the gate and value halves separately, then copy."""
    rows, cols = w.shape
    parts = [w.new_empty([rows // 2, cols]) for _ in range(2)]
    for part in parts:
        truncated_normal(part, std=std)
    w.copy_(torch.cat(parts, dim=0).contiguous())


def _repeat_kv(x: Tensor, repeats: int) -> Tensor:
    """Their ``repeat_kv``: each key/value head ``repeats`` times, adjacent."""
    b, s, heads, width = x.shape
    if repeats == 1:
        return x
    return (
        x.unsqueeze(3)
        .expand(b, s, heads, repeats, width)
        .reshape(b, s, heads * repeats, width)
    )
