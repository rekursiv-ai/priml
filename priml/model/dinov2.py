"""Frozen DINOv2 representation targets for REG alignment."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, cast, override

import hashlib

from configgle import Fig
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.hub import load_torch_hub_distributed


class DinoV2Teacher(nn.Module):
    """Expose selected DINOv2 layers as CLS plus spatial patch tokens."""

    class Config(Fig["DinoV2Teacher"]):
        repository: str = (
            "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
        )
        """Torch Hub repository, pinned to a commit so its code cannot move."""

        variant: str = "dinov2_vitb14"
        """Torch Hub DINOv2 backbone name."""

        weights_file: str = "dinov2_vitb14_pretrain.pth"
        """File the hub entry caches its weights as, under torch.hub's checkpoints."""

        weights_sha256: str = (
            "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
        )
        """SHA-256 of ``weights_file``; a teacher built from other bytes is refused."""

        layer_indices: tuple[int, ...] = (12, 12, 12)
        """Reference block indices for the three REG targets."""

        image_size: int = 256
        """Side length of the preprocessed teacher image."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        # ``forward`` feeds the ViT-14 ``224 * image_size // 256`` pixels, which is
        # ``image_size // 16`` patches only when 256 divides ``image_size``.
        if config.image_size <= 0 or config.image_size % 256:
            raise ValueError("image_size must be a positive multiple of 256")
        self.config = config
        # The repository has no tags, and torch.hub accepts a commit only while it is
        # a branch head; once main moves past the pin, validation would refuse it.
        encoder = load_torch_hub_distributed(
            config.repository,
            config.variant,
            skip_validation=True,
        )
        # The hub entry downloads its weights inside ``load``, so the check reads
        # the file it cached rather than fetching them a second time.
        weights = Path(torch.hub.get_dir()) / "checkpoints" / config.weights_file
        with weights.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != config.weights_sha256:
            raise ValueError(
                f"{weights} hashes to {digest}, not the pinned {config.weights_sha256}.",
            )
        encoder.eval().requires_grad_(False)
        self.encoder = cast("_DinoV2Encoder", encoder)
        patch_grid = config.image_size // 16
        # Match the reference's 224/448-pixel input and resized DINO position table.
        position = self.encoder.pos_embed.detach()
        patch_tokens = position[:, 1:]
        source_grid = int(cast(float, patch_tokens.shape[1] ** 0.5))
        patch = patch_tokens.reshape(1, source_grid, source_grid, -1).permute(
            0,
            3,
            1,
            2,
        )
        patch = functional.interpolate(
            patch,
            size=(patch_grid, patch_grid),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        resized = torch.cat((position[:, :1], patch.flatten(2).transpose(1, 2)), dim=1)
        self.encoder.pos_embed = nn.Parameter(resized, requires_grad=False)

    @override
    @torch.no_grad()
    def forward(self, image: Tensor) -> tuple[Tensor, ...]:
        """Return CLS plus patch tokens at the requested DINO block indices."""
        size = 224 * (self.config.image_size // 256)
        if image.shape[-2:] != (self.config.image_size, self.config.image_size):
            raise ValueError("teacher image size does not match configuration")
        image = image.float() / 255
        mean = image.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = image.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        image = functional.interpolate(
            (image - mean) / std,
            size=(size, size),
            mode="bicubic",
        )
        blocks = len(self.encoder.blocks)
        requested = tuple(max(0, min(i, blocks - 1)) for i in self.config.layer_indices)
        unique = sorted(set(requested))
        layers = self.encoder.get_intermediate_layers(
            image,
            n=unique,
            reshape=False,
            return_class_token=True,
        )
        by_layer = {
            index: torch.cat((cls[:, None], patches), dim=1)
            for index, (patches, cls) in zip(unique, layers, strict=True)
        }
        return tuple(by_layer[i] for i in requested)


class _DinoV2Encoder(Protocol):
    """Describe the DINOv2 surface used by the frozen teacher."""

    pos_embed: Tensor
    blocks: nn.ModuleList

    def get_intermediate_layers(
        self,
        image: Tensor,
        *,
        n: list[int],
        reshape: bool,
        return_class_token: bool,
    ) -> tuple[tuple[Tensor, Tensor], ...]:
        """Return intermediate patch and class tokens."""
        ...
