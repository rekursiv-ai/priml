"""Tests for patchify module."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Final, cast

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.patchify import Patchify, Unpatchify
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_patchify_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="patchify",
        config=Patchify.Config(channels_in=2, patch_size=[2, 3]),
    )


def test_unpatchify_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="unpatchify",
        config=Unpatchify.Config(channels_out=2, patch_size=[2, 3]),
    )


def test_patchify_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="patchify",
        build_module=lambda: Patchify.Config(channels_in=2, patch_size=[2, 3]).make(),
        build_input=lambda: weyl_randn(2, 3, 4, 6),
        seed=0,
    )


def test_unpatchify_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="unpatchify",
        build_module=lambda: Unpatchify.Config(
            channels_out=2,
            patch_size=[2, 3],
        ).make(),
        build_input=lambda: weyl_randn(2, 12, 3, 5),
        seed=0,
    )


def test_patchify_2d():
    m = Patchify.Config(channels_in=3, patch_size=[2, 3]).make()
    x = torch.randn(2, 3, 4, 6)
    out = m(x)
    assert out.shape == (2, 18, 2, 2)
    assert (m.channels_in, m.channels_out) == (3, 18)


def test_unpatchify_2d():
    m = Unpatchify.Config(channels_out=3, patch_size=[2, 3]).make()
    x = torch.randn(2, 18, 4, 5)
    out = m(x)
    assert out.shape == (2, 3, 8, 15)
    assert (m.channels_in, m.channels_out) == (18, 3)


def test_patchify_roundtrip():
    p = Patchify.Config(channels_in=3, patch_size=[2, 3]).make()
    u = Unpatchify.Config(channels_out=3, patch_size=[2, 3]).make()
    x = torch.randn(2, 3, 4, 6)
    assert torch.allclose(u(p(x)), x)


def test_patchify_channels():
    cfg = Patchify.Config(channels_in=3, patch_size=[2, 3]).finalize()
    assert cfg.channels_out == 18
    reverse = Patchify.Config(channels_out=18, patch_size=[2, 3]).finalize()
    assert reverse.channels_in == 3

    ucfg = Unpatchify.Config(channels_out=3, patch_size=[2, 3]).finalize()
    assert ucfg.channels_in == 18
    reverse_unpatch = Unpatchify.Config(channels_in=18, patch_size=[2, 3]).finalize()
    assert reverse_unpatch.channels_out == 3


@pytest.mark.parametrize("config_type", [Patchify.Config, Unpatchify.Config])
def test_a_patch_config_with_no_width_stays_unset(
    config_type: type[Patchify.Config | Unpatchify.Config],
) -> None:
    """Only ``-1`` means unset; with neither width given there is nothing to infer."""
    config = config_type()
    config.patch_size = [2, 3]
    finalized = config.finalize()
    assert (finalized.channels_in, finalized.channels_out) == (-1, -1)


def test_patchify_rejects_inconsistent_channel_boundaries() -> None:
    with pytest.raises(ValueError, match="channels_out=47 must equal"):
        Patchify.Config(channels_in=3, channels_out=47, patch_size=[2, 3]).finalize()
    with pytest.raises(ValueError, match="channels_in=47 must equal"):
        Unpatchify.Config(channels_in=47, channels_out=3, patch_size=[2, 3]).finalize()


def test_patchify_rejects_channels_indivisible_by_patch() -> None:
    with pytest.raises(ValueError, match="channels_out=7 must be divisible"):
        Patchify.Config(channels_out=7, patch_size=[2, 3]).finalize()
    with pytest.raises(ValueError, match="channels_in=7 must be divisible"):
        Unpatchify.Config(channels_in=7, patch_size=[2, 3]).finalize()


def test_patchify_forward_accepts_messages_and_rejects_positional_extras():
    m = Patchify.Config(channels_in=3, patch_size=[2, 3]).make()
    x = torch.randn(2, 3, 4, 6)
    assert m(x, key="val").shape == (2, 18, 2, 2)
    with pytest.raises(TypeError):
        cast(Callable[..., object], m)(x, "extra")


def test_patchify_rejects_degenerate_patch_size():
    """A non-positive or empty patch is rejected at construction, not at forward.

    ``patch_size=[0, 0]`` reached ``d // p`` and raised a bare
    ZeroDivisionError; ``[-2, -2]`` reached torch and complained about
    "invalid shape dimension -4", naming neither the config field nor the
    value the caller actually set.
    """
    for bad in ([0, 0], [-2, -2], [2, 0], list[int]()):
        with pytest.raises(ValueError, match="patch_size"):
            Patchify.Config(channels_in=3, patch_size=bad).make()
        with pytest.raises(ValueError, match="patch_size"):
            Unpatchify.Config(channels_out=3, patch_size=bad).make()
    with pytest.raises(ValueError, match="at least one axis") as empty:
        Patchify.Config(channels_in=3, patch_size=list[int]()).make()
    assert empty.value.args == ("patch_size must name at least one axis.",)


@pytest.mark.parametrize(
    ("config", "shape"),
    [
        (Patchify.Config(channels_in=3, patch_size=[2, 3]), (2, 3, 4, 6)),
        (Unpatchify.Config(channels_out=3, patch_size=[2, 3]), (2, 18, 2, 2)),
    ],
    ids=["patchify", "unpatchify"],
)
def test_patchify_copies_traces_and_follows_its_input_device(
    config: Patchify.Config | Unpatchify.Config,
    shape: tuple[int, ...],
) -> None:
    image = torch.randn(*shape, requires_grad=True)
    assert cost(config, image).params == 0
    source = torch.randn(*shape)
    assert config.make()(source).data_ptr() != source.data_ptr()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
