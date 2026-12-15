"""Tests for the ETTh1 DLinear model."""

from pathlib import Path
from typing import Final, cast, override

from configgle import Makes
from torch import Tensor, nn

import pytest
import torch

from priml.baselines.etth1.model import (
    MeanLinear,
    MovingAverage,
    ReferenceLinear,
    SeriesDecomposition,
)
from priml.baselines.etth1.testing import golden_record, model_record, tiny_config
from priml.cost import cost
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.devices import assert_forward_placed
from priml.testing.golden import mismatches, read_tensors


_CWD: Final[Path] = Path(__file__).resolve().parent

_GOLDEN: Final = _CWD / "testdata" / "dlinear_model.pt"


def test_model_matches_source_golden() -> None:
    with host_agnostic_numerics():
        torch.manual_seed(2021)
        actual = model_record(tiny_config().model.make())
    assert not mismatches(read_tensors(_GOLDEN), golden_record(actual, training=False))


def test_model_golden_detects_one_ulp_change() -> None:
    expected = read_tensors(_GOLDEN)
    with host_agnostic_numerics():
        torch.manual_seed(2021)
        model = tiny_config().model.make()
    # Change one float32 ULP before recording the model.
    with torch.no_grad():
        value = cast(nn.Linear, model.seasonal).weight
        value[0, 0] = torch.nextafter(value[0, 0], torch.tensor(float("inf")))
    with host_agnostic_numerics():
        actual = model_record(model)
    assert "initial/seasonal.weight: 1/15 differ" in mismatches(
        expected,
        golden_record(actual, training=False),
    )


@pytest.mark.parametrize("kernel_size", [0, 2, -3])
def test_moving_average_rejects_invalid_width(kernel_size: int) -> None:
    cfg = MovingAverage.Config()
    cfg.kernel_size = kernel_size
    with pytest.raises(
        ValueError,
        match=r"^Moving-average kernel_size must be positive and odd\.$",
    ):
        cfg.make()


def test_a_one_wide_moving_average_returns_its_input() -> None:
    cfg = MovingAverage.Config()
    cfg.kernel_size = 1
    x = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4)
    assert torch.equal(cfg.make()(x), x)


def test_endpoint_padding_and_gradient() -> None:
    cfg = MovingAverage.Config()
    cfg.kernel_size = 3
    x = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4)
    x.requires_grad_()
    expected = torch.stack(
        [
            (2 * x[:, 0] + x[:, 1]) / 3,
            (x[:, 0] + x[:, 1] + x[:, 2]) / 3,
            (x[:, 1] + x[:, 2] + x[:, 3]) / 3,
            (x[:, 2] + x[:, 3] + x[:, 4]) / 3,
            (x[:, 3] + 2 * x[:, 4]) / 3,
        ],
        dim=1,
    )
    actual = cfg.make()(x)
    assert torch.equal(actual, expected)
    assert torch.equal(torch.autograd.grad(actual.sum(), x)[0], torch.ones_like(x))


def test_moving_average_traces_on_meta_and_keeps_its_devices() -> None:
    config = MovingAverage.Config()
    config.kernel_size = 3
    x = torch.randn(2, 5, 4, requires_grad=True)
    model = config.make()
    assert cost(config, x).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, x)


@pytest.mark.parametrize("config", [ReferenceLinear.Config(), MeanLinear.Config()])
def test_projection_traces_on_meta_and_keeps_its_devices(
    config: ReferenceLinear.Config,
) -> None:
    config = config.copy_tree()
    config.channels_in = 5
    config.channels_out = 3
    x = torch.randn(2, 4, 5, requires_grad=True)
    model = config.make()
    assert cost(config, x).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, x)


def test_dlinear_traces_on_meta_and_keeps_its_devices() -> None:
    config = tiny_config().model
    x = torch.randn(2, 5, 4, requires_grad=True)
    model = config.make()
    assert cost(config, x).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, x)


def _sum_decomposition(model: nn.Module, x: Tensor) -> Tensor:
    seasonal, trend = cast(tuple[Tensor, Tensor], model(x))
    return seasonal + trend


def test_decomposition_traces_on_meta_and_keeps_its_devices() -> None:
    config = SeriesDecomposition.Config()
    x = torch.randn(2, 5, 4, requires_grad=True)
    model = config.make()
    assert cost(config, x).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, x, _sum_decomposition)


@pytest.mark.parametrize("field", ["seq_len", "pred_len", "channels"])
def test_model_rejects_an_empty_dimension(field: str) -> None:
    cfg = tiny_config().model
    setattr(cfg, field, 0)
    with pytest.raises(
        ValueError,
        match=r"^Sequence length, forecast horizon, and channels must be positive\.$",
    ):
        cfg.make()


def test_model_accepts_unit_dimensions_and_keeps_its_geometry() -> None:
    cfg = tiny_config().model
    decomposition = cfg.decomposition
    assert isinstance(decomposition, SeriesDecomposition.Config)
    average = decomposition.moving_average
    assert isinstance(average, MovingAverage.Config)
    average.kernel_size = 1
    cfg.seq_len = cfg.pred_len = cfg.channels = 1
    model = cfg.make()
    assert (model.seq_len, model.pred_len, model.channels) == (1, 1, 1)
    # DLinear.__init__ admits one step, one horizon, and one channel.
    assert model(torch.zeros(2, 1, 1)).shape == (2, 1, 1)
    sized = tiny_config().model.make()
    assert (sized.seq_len, sized.pred_len, sized.channels) == (5, 3, 4)


class DoubleAverage(MovingAverage):
    class Config(Makes["DoubleAverage"], MovingAverage.Config):
        pass

    @override
    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x) * 2


class AlternateDecomposition(SeriesDecomposition):
    class Config(Makes["AlternateDecomposition"], SeriesDecomposition.Config):
        pass


def test_model_uses_injected_children() -> None:
    cfg = tiny_config().model
    decomposition = cfg.decomposition = AlternateDecomposition.Config()
    average = decomposition.moving_average = DoubleAverage.Config()
    average.kernel_size = 3
    for slot in ("seasonal", "trend", "decoder"):
        projection = ReferenceLinear.Config()
        projection.bias = False
        setattr(cfg, slot, projection)
    resolved = cfg.copy_tree().finalize()
    model = resolved.make()
    assert isinstance(model.decomposition, AlternateDecomposition)
    assert isinstance(model.decomposition.moving_average, DoubleAverage)
    assert model.decomposition.moving_average.kernel_size == 3
    assert list(model._modules) == ["decomposition", "seasonal", "trend", "decoder"]
    for layer in (model.seasonal, model.trend, model.decoder):
        assert isinstance(layer, ReferenceLinear)
        assert layer.bias is None
        assert layer.in_features == 5
        assert layer.out_features == 3
    media = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4)
    trend = model.decomposition.moving_average(media)
    expected = cast(Tensor, model.seasonal((media - trend).permute(0, 2, 1))) + cast(
        Tensor,
        model.trend(trend.permute(0, 2, 1)),
    )
    assert torch.equal(model(media), expected.permute(0, 2, 1))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
