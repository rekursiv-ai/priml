"""Tests for the random-draw counter."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from priml.baselines.mlsbench.dl.vision.draws import recorded_draws


if TYPE_CHECKING:
    from collections.abc import Callable


def test_counts_a_sampler_by_api_and_calling_function() -> None:
    with recorded_draws() as counts:
        torch.randint(0, 5, (2,))
        torch.randint(0, 5, (2,))
        torch.rand(1)
        torch.randperm(3)
    me = "vision/draws_test.py:test_counts_a_sampler_by_api_and_calling_function"
    assert counts == {f"randint@{me}": 2, f"rand@{me}": 1, f"randperm@{me}": 1}


def test_the_caller_is_the_frame_that_called_the_sampler_however_deep() -> None:
    with recorded_draws() as counts:
        _draw_through(_draw_through(None))
    assert counts == {"rand@vision/draws_test.py:_draw_through": 2}


def _draw_through(value: object) -> object:
    del value
    return torch.rand(1)


def test_counts_a_tensor_method_called_on_an_instance_or_through_the_class() -> None:
    tensor = torch.empty(3)
    with recorded_draws() as counts:
        assert tensor.uniform_() is tensor
        torch.Tensor.normal_(tensor)
        tensor.random_()
    assert sorted(counts.values()) == [1, 1, 1]
    assert sorted(key.split("@")[0] for key in counts) == [
        "normal_",
        "random_",
        "uniform_",
    ]


def test_counting_leaves_the_stream_untouched() -> None:
    generator = torch.Generator().manual_seed(0)
    expected = torch.randint(0, 100, (4,), generator=generator)
    with recorded_draws():
        generator = torch.Generator().manual_seed(0)
        assert torch.equal(torch.randint(0, 100, (4,), generator=generator), expected)


def test_the_samplers_are_restored_afterwards() -> None:
    before = torch.randint, torch.Tensor.uniform_
    with recorded_draws():
        pass
    assert (torch.randint, torch.Tensor.uniform_) == before


@pytest.mark.parametrize(
    "draw",
    [
        lambda: torch.randn(1),
        lambda: torch.normal(torch.zeros(1), 1.0),
        lambda: torch.bernoulli(torch.full((1,), 0.5)),
        lambda: torch.multinomial(torch.ones(2), 1),
        lambda: torch.empty(1).exponential_(),
        lambda: torch.empty(1).bernoulli_(0.5),
        lambda: torch.empty(1).geometric_(0.5),
        lambda: torch.empty(1).log_normal_(),
        lambda: torch.empty(1).cauchy_(),
        lambda: torch.randint_like(torch.zeros(1), 3),
        lambda: torch.rand_like(torch.zeros(1)),
        lambda: torch.randn_like(torch.zeros(1)),
    ],
)
def test_every_torch_sampler_is_counted(draw: Callable[[], object]) -> None:
    with recorded_draws() as counts:
        draw()
    assert sum(counts.values()) == 1


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
