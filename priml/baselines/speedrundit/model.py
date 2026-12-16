"""REG + SPRINT SiT used by SpeedrunDiT.

The small modules expose the architectural decisions independently: axial RoPE,
value residual attention, adaptive conditioning, sparse routing, and layerwise
MLP width. The default configuration is the published SiT-B/1 run.
"""

from __future__ import annotations

from dataclasses import field
from typing import NamedTuple, Self, override

import itertools
import math

from configgle import Fig
from torch import Tensor, nn

import torch

from priml.math.diffusion.conditioning import modulate
from priml.math.position_embedding import image_token_positions, sincos_position_table
from priml.model.attention.rope import RoPE
from priml.model.attention.value_residual import ValueResidualAttention
from priml.model.conditioning import LabelEmbedder, TimestepEmbedder
from priml.model.conv import Conv2d
from priml.model.linear import Linear
from priml.model.norm import RMSNorm
from priml.model.token_routing import SparseDenseFusion, kept_token_count, select_tokens


class SiTBlock(nn.Module):
    """RMSNorm + adaLN-Zero block with GELU feedforward."""

    class Config(Fig["SiTBlock"]):
        channels_in: int = -1
        """Token width."""

        channels_hidden: int = -1
        """Feedforward width."""

        norm1: RMSNorm.Config = field(default_factory=RMSNorm.Config)
        """Pre-attention norm, scale-free (REG's)."""

        attn: ValueResidualAttention.Config = field(
            default_factory=ValueResidualAttention.Config,
        )
        """Attention; its ``channels_in`` follows the block's."""

        norm2: RMSNorm.Config = field(default_factory=RMSNorm.Config)
        """Pre-feedforward norm, scale-free (REG's)."""

        mlp_in: Linear.Config = field(
            default_factory=lambda: Linear.Config(bias=True, init_bias=None),
        )
        """``channels_in -> channels_hidden``."""

        mlp_out: Linear.Config = field(
            default_factory=lambda: Linear.Config(bias=True, init_bias=None),
        )
        """``channels_hidden -> channels_in``."""

        modulation: Linear.Config = field(
            default_factory=lambda: Linear.Config(bias=True, init_bias=None),
        )
        """Condition to the six adaLN shifts, scales and gates."""

        @override
        def finalize(self) -> Self:
            width, hidden = self.channels_in, self.channels_hidden
            self.norm1.channels_in = self.norm2.channels_in = width
            self.attn.channels_in = width
            self.mlp_in.channels_in = self.mlp_out.channels_out = width
            self.mlp_in.channels_out = self.mlp_out.channels_in = hidden
            self.modulation.channels_in = width
            self.modulation.channels_out = 6 * width
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        # Registration order is REG's; it fixes the initial draws.
        self.norm1 = config.norm1.make()
        self.attn = config.attn.make()
        self.norm2 = config.norm2.make()
        self.mlp = nn.Sequential(
            config.mlp_in.make(),
            nn.GELU(approximate="tanh"),
            config.mlp_out.make(),
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), config.modulation.make())

    @override
    def forward(
        self,
        x: Tensor,
        condition: Tensor,
        rope_factors: tuple[Tensor, Tensor],
        v1: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Apply attention and feedforward updates under adaLN conditioning."""
        s1, a1, g1, s2, a2, g2 = self.adaLN_modulation(condition).chunk(6, dim=-1)
        attention, raw_v = self.attn(
            modulate(self.norm1(x), shift=s1, scale=a1),
            rope_factors=rope_factors,
            v1=v1,
        )
        x = x + g1[:, None] * attention
        x = x + g2[:, None] * self.mlp(modulate(self.norm2(x), shift=s2, scale=a2))
        return x, raw_v


class FinalLayer(nn.Module):
    """Project the CLS and image tokens into their velocity targets."""

    class Config(Fig["FinalLayer"]):
        channels_in: int = -1
        """Token width."""

        norm_final: RMSNorm.Config = field(default_factory=RMSNorm.Config)
        """Output norm, scale-free (REG's)."""

        proj_out: Linear.Config = field(
            default_factory=lambda: Linear.Config(bias=True, init_bias=None),
        )
        """Token width to one patch of velocities; its ``channels_out`` is set."""

        proj_cls: Linear.Config = field(
            default_factory=lambda: Linear.Config(bias=True, init_bias=None),
        )
        """Token width to the CLS velocity; its ``channels_out`` is set."""

        modulation: Linear.Config = field(
            default_factory=lambda: Linear.Config(bias=True, init_bias=None),
        )
        """Condition to the adaLN shift and scale."""

        @override
        def finalize(self) -> Self:
            width = self.channels_in
            self.norm_final.channels_in = width
            self.proj_out.channels_in = self.proj_cls.channels_in = width
            self.modulation.channels_in = width
            self.modulation.channels_out = 2 * width
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.norm_final = config.norm_final.make()
        self.linear = config.proj_out.make()
        self.linear_cls = config.proj_cls.make()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), config.modulation.make())

    @override
    def forward(self, x: Tensor, condition: Tensor) -> tuple[Tensor, Tensor]:
        """Return patch and CLS velocities."""
        shift, scale = self.adaLN_modulation(condition).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift=shift, scale=scale)
        return self.linear(x[:, 1:]), self.linear_cls(x[:, 0])


class Projection(NamedTuple):
    """Student tokens and optional indices retained by SPRINT."""

    tokens: Tensor
    ids_keep: Tensor | None


class ModelOutput(NamedTuple):
    """Latent velocity, CLS velocity, and REG alignment projections."""

    velocity: Tensor
    cls_velocity: Tensor
    projections: tuple[Projection, ...]


class SpeedrunDiT(nn.Module):
    """Class conditional latent SiT with REG and SPRINT."""

    class Config(Fig["SpeedrunDiT"]):
        input_size: int = 16
        """Latent grid side; the dataset's autoencoder must produce it."""

        channels_in: int = 32
        """Latent channels (INVAE's 32); the dataset's autoencoder must produce them."""

        patch_size: int = 1
        """Latent cells in each patch side."""

        channels_hidden: int = 768
        """Transformer token width."""

        num_layers: int = 12
        """Total number of transformer blocks."""

        num_heads: int = 12
        """Attention heads per block."""

        num_classes: int = 1000
        """ImageNet classes, excluding the classifier-free token."""

        cls_channels: int = 768
        """DINO CLS feature width."""

        timestep_frequencies: int = 256
        """Width of the sinusoidal timestep features."""

        projector_hidden: int = 2048
        """Width of the REG projection MLP."""

        projection_depths: tuple[int, ...] = (2, 4, 6)
        """Blocks whose tokens are aligned to DINO features."""

        mlp_ratio_min: float = 2.0
        """Feedforward expansion in the first block."""

        mlp_ratio_max: float = 6.0
        """Feedforward expansion in the last block."""

        drop_ratio: float = 0.75
        """Fraction of patch tokens removed from the sparse middle blocks."""

        path_drop_prob: float = 0.05
        """Chance of removing the sparse branch during training."""

        class_dropout_prob: float = 0.1
        """Chance of using the classifier-free class embedding."""

        qk_norm: bool = True
        """Normalize query and key heads with RMSNorm."""

        position_compute_dtype: torch.dtype = torch.float64
        """Intermediate precision for fixed sin/cos positions; REG used float64."""

        reference_rope: bool = True
        """Use the source rotary arithmetic for backward parity."""

        encoder_blocks: int = 2
        """Dense blocks before SPRINT token selection."""

        decoder_blocks: int = 2
        """Dense blocks after sparse and dense streams are fused."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.num_layers < config.encoder_blocks + config.decoder_blocks:
            raise ValueError("num_layers shorter than SPRINT dense prefix and suffix")
        if tuple(sorted(set(config.projection_depths))) != config.projection_depths:
            raise ValueError("projection_depths must be strictly increasing")
        if any(d < 1 or d > config.num_layers for d in config.projection_depths):
            raise ValueError("projection depth outside the model")
        if config.input_size % config.patch_size:
            raise ValueError("input_size must be divisible by patch_size")
        # Without a dense block before routing no v1_lambda ever gets a gradient, which
        # composable replicate (find_unused_parameters=False) lets drift across ranks.
        if config.encoder_blocks < 1:
            raise ValueError(
                "encoder_blocks must be at least 1: every later block's v1_lambda "
                "blends in the first dense block's values.",
            )
        drop = config.drop_ratio
        if math.isnan(drop) or drop < 0 or drop >= 1:
            raise ValueError(f"drop_ratio must lie in [0, 1); got {drop}.")
        chance = config.path_drop_prob
        if math.isnan(chance) or chance < 0 or chance > 1:
            raise ValueError(f"path_drop_prob must be a probability; got {chance}.")
        self.config = config
        self.grid_size = config.input_size // config.patch_size
        # Match the reference module registration order. Global gradient
        # clipping reduces gradients in that order, which affects low bits.
        self.fusion = SparseDenseFusion.Config(channels=config.channels_hidden).make()
        # The mask token fills dropped tokens and dropped paths. When neither ever
        # happens it can never get a gradient, and a trainable parameter without one
        # lets composable replicate (find_unused_parameters=False) desync the ranks.
        tokens = self.grid_size**2 + 1
        if kept_token_count(tokens, drop) >= tokens and chance == 0:
            self.fusion.mask_token.requires_grad_(False)
        self.x_embedder = Conv2d.Config(
            config.channels_in,
            config.channels_hidden,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            padding=0,
            bias=True,
            init_bias=None,
        ).make()
        self.t_embedder = TimestepEmbedder.Config(
            channels_out=config.channels_hidden,
            channels_frequency=config.timestep_frequencies,
        ).make()
        self.y_embedder = LabelEmbedder.Config(
            channels_in=config.num_classes,
            channels_out=config.channels_hidden,
            dropout=config.class_dropout_prob,
        ).make()
        self.pos_embed: Tensor
        self.register_buffer("pos_embed", self._position_table())
        ratios = [
            config.mlp_ratio_min
            + (config.mlp_ratio_max - config.mlp_ratio_min)
            * i
            / max(1, config.num_layers - 1)
            for i in range(config.num_layers)
        ]
        blocks: list[SiTBlock] = []
        for i, ratio in enumerate(ratios):
            block = SiTBlock.Config()
            block.channels_in = config.channels_hidden
            block.channels_hidden = int(config.channels_hidden * ratio)
            block.attn.num_heads = config.num_heads
            if not config.qk_norm:
                block.attn.norm_qk = None
            block.attn.value_residual = i > 0
            block.attn.reference_rope = config.reference_rope
            blocks.append(block.make())
        self.blocks = nn.ModuleList(blocks)
        widths = (
            config.channels_hidden,
            config.projector_hidden,
            config.projector_hidden,
            config.cls_channels,
        )
        layers: list[nn.Module] = []
        for width_in, width_out in itertools.pairwise(widths):
            layers += [
                Linear.Config(width_in, width_out, bias=True, init_bias=None).make(),
                nn.SiLU(),
            ]
        self.projector = nn.Sequential(*layers[:-1])
        final = FinalLayer.Config()
        final.channels_in = config.channels_hidden
        final.proj_out.channels_out = config.patch_size**2 * config.channels_in
        final.proj_cls.channels_out = config.cls_channels
        self.final_layer = final.make()
        self.cls_projector = Linear.Config(
            config.cls_channels,
            config.channels_hidden,
            bias=True,
            init_bias=None,
        ).make()
        self.wg_norm = RMSNorm.Config(
            config.channels_hidden,
            elementwise_affine=True,
        ).make()
        axis_channels = config.channels_hidden // config.num_heads // 2
        self.rope = RoPE.Config(channels_head=(axis_channels, axis_channels)).make()
        if config.reference_rope:
            factors = self.rope(
                image_token_positions(self.grid_size, device=torch.device("cpu")),
            )
            self.reference_rope_cos: Tensor
            self.reference_rope_sin: Tensor
            self.register_buffer("reference_rope_cos", factors[0], persistent=False)
            self.register_buffer("reference_rope_sin", factors[1], persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Apply the reference SiT and adaLN-Zero initialization to every tensor.

        Also rewrites what the constructors set without randomness (norm scales,
        the mask token, value-residual blends, position tables), so a model built
        on the meta device materializes to the eager one.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.x_embedder.weight.flatten(1))
        if self.x_embedder.bias is None:
            raise ValueError("x_embedder must include a bias")
        nn.init.zeros_(self.x_embedder.bias)
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        for module in (self.t_embedder.mlp[0], self.t_embedder.mlp[2]):
            assert isinstance(module, nn.Linear)
            nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            bias = block.adaLN_modulation[-1].bias
            if bias is None:
                raise ValueError("adaLN modulation must include a bias")
            nn.init.zeros_(bias)
        for module in (
            self.final_layer.adaLN_modulation[-1],
            self.final_layer.linear,
            self.final_layer.linear_cls,
        ):
            nn.init.zeros_(module.weight)
            if module.bias is None:
                raise ValueError("final projections must include a bias")
            nn.init.zeros_(module.bias)
        # After every random draw, so the draws keep their order and an eager
        # build's weights are unchanged.
        nn.init.zeros_(self.fusion.mask_token)
        for module in self.modules():
            if isinstance(module, RMSNorm) and module.weight is not None:
                nn.init.ones_(module.weight)
            if (
                isinstance(module, ValueResidualAttention)
                and module.v1_lambda is not None
            ):
                nn.init.constant_(module.v1_lambda, 0.5)
        with torch.no_grad():
            self.pos_embed.copy_(self._position_table())
            if self.config.reference_rope:
                cos, sin = self.rope(
                    image_token_positions(self.grid_size, device=self.pos_embed.device),
                )
                self.reference_rope_cos.copy_(cos)
                self.reference_rope_sin.copy_(sin)

    @override
    def forward(
        self,
        x: Tensor,
        t: Tensor,
        y: Tensor,
        cls_token: Tensor,
        *,
        force_drop_labels: Tensor | None = None,
        drop_sparse_path: bool = False,
        route_tokens: bool | None = None,
    ) -> ModelOutput:
        """Predict latent and CLS velocities plus intermediate DINO projections.

        Args:
          x: ``[B, channels_in, input_size, input_size]`` noisy latents.
          t: ``[B]`` flow times.
          y: ``[B]`` class labels.
          cls_token: ``[B, cls_channels]`` noisy DINO CLS features.
          force_drop_labels: ``[B]`` booleans replacing labels by the
            classifier-free token; ``None`` drops them at random in training.
          drop_sparse_path: Remove the sparse branch, as path-drop guidance does.
          route_tokens: Run the middle blocks on SPRINT's kept tokens; ``None``
            routes in training only.

        Returns:
          output: Latent velocity, CLS velocity, and one projection per
            ``projection_depths`` entry.

        Raises:
          ValueError: ``x`` or ``cls_token`` does not match the configuration.

        """
        cfg = self.config
        batch, channels, height, width = x.shape
        if (channels, height, width) != (
            cfg.channels_in,
            cfg.input_size,
            cfg.input_size,
        ):
            raise ValueError("latent shape does not match model configuration")
        if cls_token.shape != (batch, cfg.cls_channels):
            raise ValueError("cls_token must have shape [batch, cls_channels]")
        spatial = self.x_embedder(x).flatten(2).transpose(1, 2)
        cls = self.wg_norm(self.cls_projector(cls_token))[:, None]
        x = torch.cat((cls, spatial), dim=1) + self.pos_embed
        rope_factors = (
            (self.reference_rope_cos, self.reference_rope_sin)
            if cfg.reference_rope
            else self.rope(image_token_positions(self.grid_size, device=x.device))
        )
        condition = self.t_embedder(t) + self.y_embedder(
            y,
            force_drop=force_drop_labels,
        )
        projections: list[Projection] = []
        first_v: Tensor | None = None
        for i in range(cfg.encoder_blocks):
            x, raw_v = self.blocks[i](
                x,
                condition=condition,
                rope_factors=rope_factors,
                v1=first_v,
            )
            if first_v is None:
                first_v = raw_v
            self._project(x, layer=i + 1, ids=None, projections=projections)
        dense = x
        if route_tokens is None:
            route_tokens = self.training
        sparse, kept = (
            select_tokens(dense, drop_ratio=cfg.drop_ratio)
            if route_tokens
            else (dense, None)
        )
        if kept is None:
            sparse_rope_factors = rope_factors
        else:
            sparse_rope_factors = (
                _select_factor(rope_factors[0], kept=kept, batch=batch),
                _select_factor(rope_factors[1], kept=kept, batch=batch),
            )
        sparse_v = (
            first_v.gather(
                2,
                kept[:, None, :, None].expand(
                    -1,
                    first_v.shape[1],
                    -1,
                    first_v.shape[3],
                ),
            )
            if kept is not None and first_v is not None
            else first_v
        )
        middle_end = cfg.num_layers - cfg.decoder_blocks
        for i in range(cfg.encoder_blocks, middle_end):
            sparse, _ = self.blocks[i](
                sparse,
                condition=condition,
                rope_factors=sparse_rope_factors,
                v1=sparse_v,
            )
            self._project(sparse, layer=i + 1, ids=kept, projections=projections)
        if self.training and cfg.path_drop_prob:
            coin = torch.rand((), device=x.device)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.broadcast(coin, 0)
            drop_sparse_path = drop_sparse_path or bool(coin < cfg.path_drop_prob)
        x = self.fusion(dense, sparse=sparse, ids_keep=kept, drop_path=drop_sparse_path)
        for i in range(middle_end, cfg.num_layers):
            x, _ = self.blocks[i](
                x,
                condition=condition,
                rope_factors=rope_factors,
                v1=first_v,
            )
            self._project(x, layer=i + 1, ids=None, projections=projections)
        patches, cls_velocity = self.final_layer(x, condition=condition)
        p = cfg.patch_size
        velocity = (
            patches.reshape(batch, self.grid_size, self.grid_size, p, p, channels)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(batch, channels, height, width)
        )
        return ModelOutput(
            velocity=velocity,
            cls_velocity=cls_velocity,
            projections=tuple(projections),
        )

    def _project(
        self,
        x: Tensor,
        layer: int,
        ids: Tensor | None,
        projections: list[Projection],
    ) -> None:
        if layer in self.config.projection_depths:
            projections.append(Projection(tokens=self.projector(x), ids_keep=ids))

    def _position_table(self) -> Tensor:
        """Return the fixed ``[1, tokens, channels_hidden]`` sin-cos position table."""
        return sincos_position_table(
            self.config.channels_hidden,
            grid=self.grid_size,
            compute_dtype=self.config.position_compute_dtype,
        ).unsqueeze(0)


def _select_factor(factor: Tensor, kept: Tensor, *, batch: int) -> Tensor:
    return factor.expand(batch, -1, -1, -1).gather(
        1,
        kept[:, :, None, None].expand(-1, -1, 1, factor.shape[-1]),
    )
