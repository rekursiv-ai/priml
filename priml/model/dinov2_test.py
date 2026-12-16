"""Distributed Torch Hub cache ordering for the DINOv2 teacher."""

from __future__ import annotations

from typing import TYPE_CHECKING

import hashlib
import re

from torch import Tensor, nn
from torch.nn import functional

import pytest
import torch

from priml.hub import load_torch_hub_distributed
from priml.model.dinov2 import DinoV2Teacher
from priml.testing.devices import assert_forward_placed


if TYPE_CHECKING:
    from pathlib import Path


def test_rank_zero_populates_hub_before_other_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    rank = 0
    encoder = nn.Identity()

    def load(repository: str, variant: str, *, skip_validation: bool) -> nn.Module:
        del repository, variant, skip_validation
        events.append(f"load:{rank}")
        return encoder

    def broadcast(status: list[str | None], *, src: int) -> None:
        assert src == 0
        assert status == [None]
        events.append(f"broadcast:{rank}")

    monkeypatch.setattr(torch.hub, "load", load)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", broadcast)

    assert (
        load_torch_hub_distributed("facebookresearch/dinov2", "dinov2_vitb14")
        is encoder
    )
    rank = 1
    assert (
        load_torch_hub_distributed("facebookresearch/dinov2", "dinov2_vitb14")
        is encoder
    )
    assert events == ["load:0", "broadcast:0", "broadcast:1", "load:1"]


@pytest.mark.parametrize("image_size", [0, 128, 384])
def test_dino_teacher_requires_a_multiple_of_256(
    image_size: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """384 is 16-aligned, but its 224-pixel input yields 16 patches, not 24."""

    def load(repository: str, variant: str, *, skip_validation: bool) -> nn.Module:
        del repository, variant, skip_validation
        raise AssertionError("the size check must run before the hub load")

    monkeypatch.setattr("priml.model.dinov2.load_torch_hub_distributed", load)
    config = DinoV2Teacher.Config()
    config.image_size = image_size
    with pytest.raises(
        ValueError,
        match=r"^image_size must be a positive multiple of 256$",
    ):
        DinoV2Teacher(config)


def test_dino_teacher_repository_is_pinned_to_a_commit() -> None:
    repository = DinoV2Teacher.Config().repository
    assert re.fullmatch(r"facebookresearch/dinov2:[0-9a-f]{40}", repository)


def test_dino_teacher_refuses_weights_with_another_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def load(repository: str, variant: str, *, skip_validation: bool) -> nn.Module:
        del repository, variant, skip_validation
        return nn.Identity()

    config = DinoV2Teacher.Config()
    _cached_weights(tmp_path, monkeypatch, config=config)
    monkeypatch.setattr("priml.model.dinov2.load_torch_hub_distributed", load)
    with pytest.raises(ValueError, match="not the pinned"):
        DinoV2Teacher(config)


def test_dino_teacher_resizes_position_and_clamps_layers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class TinyEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pos_embed = nn.Parameter(_position_table())
            self.probe = nn.Parameter(torch.ones(2))
            self.blocks = nn.ModuleList([nn.Identity(), nn.Identity()])

        def get_intermediate_layers(
            self,
            image: torch.Tensor,
            *,
            n: list[int],
            reshape: bool,
            return_class_token: bool,
        ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
            assert not reshape
            assert return_class_token
            return tuple(
                (
                    image.new_full((image.shape[0], 4, 3), float(index)),
                    image.new_full((image.shape[0], 3), float(index + 1)),
                )
                for index in n
            )

    hub_loads: list[tuple[str, str, bool]] = []

    def load(repository: str, variant: str, *, skip_validation: bool) -> TinyEncoder:
        hub_loads.append((repository, variant, skip_validation))
        return TinyEncoder()

    monkeypatch.setattr("priml.model.dinov2.load_torch_hub_distributed", load)
    config = DinoV2Teacher.Config()
    config.variant = "tiny-test"
    config.image_size = 256
    config.layer_indices = (-3, 0, 9)
    config.weights_sha256 = _cached_weights(tmp_path, monkeypatch, config=config)
    teacher = DinoV2Teacher(config)
    assert hub_loads == [(config.repository, "tiny-test", True)]
    assert teacher.encoder.pos_embed.shape == (1, 257, 3)
    assert not teacher.encoder.pos_embed.requires_grad
    assert isinstance(teacher.encoder, nn.Module)
    assert all(
        not parameter.requires_grad for parameter in teacher.encoder.parameters()
    )
    source = _position_table()
    # DINO position interpolation reshapes the patch tokens to a square grid.
    patch = functional.interpolate(
        source[:, 1:].reshape(1, 17, 17, 3).permute(0, 3, 1, 2),
        size=(16, 16),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    expected_position = torch.cat(
        (source[:, :1], patch.flatten(2).transpose(1, 2)),
        dim=1,
    )
    assert torch.equal(teacher.encoder.pos_embed, expected_position)
    # The teacher explicitly requires square image_size x image_size inputs.
    output = teacher(torch.zeros(2, 3, 256, 256, dtype=torch.uint8))
    assert len(output) == 3
    assert all(value.shape == (2, 5, 3) for value in output)
    assert torch.equal(output[0], output[1])
    assert not torch.equal(output[2], output[1])
    with pytest.raises(ValueError, match="image size"):
        # The invalid square is intentional: the guard compares both axes.
        teacher(torch.zeros(2, 3, 128, 128, dtype=torch.uint8))
    assert_forward_placed(teacher, torch.zeros(2, 3, 256, 256, dtype=torch.uint8))


def test_rank_zero_hub_failure_reaches_other_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rank = 0
    status_message = None

    def load(repository: str, variant: str, *, skip_validation: bool) -> nn.Module:
        del repository, variant, skip_validation
        raise OSError("hub unavailable")

    def broadcast(status: list[str | None], *, src: int) -> None:
        nonlocal status_message
        assert src == 0
        if rank == 0:
            status_message = status[0]
        else:
            status[0] = status_message

    monkeypatch.setattr(torch.hub, "load", load)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", broadcast)

    with pytest.raises(OSError, match="hub unavailable"):
        load_torch_hub_distributed("facebookresearch/dinov2", "dinov2_vitb14")
    rank = 1
    with pytest.raises(
        RuntimeError,
        match="rank 0 could not load facebookresearch/dinov2",
    ):
        load_torch_hub_distributed("facebookresearch/dinov2", "dinov2_vitb14")


# A 17 x 17 grid shrinks to the 16 x 16 the image size asks for: only a
# downsample reads the antialias filter.
def _position_table() -> Tensor:
    """Return a DINO position table, ``[1, 1 + 17 * 17, 3]``: the class token, then the grid."""
    return torch.randn(1, 1 + 17 * 17, 3, generator=torch.Generator().manual_seed(0))


def _cached_weights(
    hub_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    config: DinoV2Teacher.Config,
) -> str:
    """Cache stand-in weights where torch.hub would, and return their SHA-256."""
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(hub_dir))
    weights = hub_dir / "checkpoints" / config.weights_file
    weights.parent.mkdir()
    weights.write_bytes(b"weights")
    return hashlib.sha256(b"weights").hexdigest()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
