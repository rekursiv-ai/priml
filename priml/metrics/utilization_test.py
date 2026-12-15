"""Tests for priml.metrics.utilization."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Final, cast, override

import inspect

from configgle import Fig
from torch import Tensor, nn

import pytest
import torch

from priml.metrics.custom_types import MetricProtocol, RequiresDeviceTiming
from priml.metrics.utilization import Utilization
from priml.model.linear import Linear


WIDTH_IN: Final = 3
WIDTH_OUT: Final = 4


def _root(model_config: object) -> object:
    """Mimic the path ``bind`` reads off a built ``TrainLoop``: ``step.config.model``."""
    return SimpleNamespace(
        step=SimpleNamespace(config=SimpleNamespace(model=model_config)),
    )


def test_utilization_is_a_metric() -> None:
    assert isinstance(Utilization(Utilization.Config()), MetricProtocol)


def test_utilization_requires_completed_device_work() -> None:
    meter = Utilization(Utilization.Config())
    assert meter.requires_device_timing


class _StubMetric:
    """Borrows every ``MetricProtocol`` stub body, which must be inert."""

    update = MetricProtocol.update
    compute = MetricProtocol.compute
    reset = MetricProtocol.reset
    state_dict = MetricProtocol.state_dict
    load_state_dict = MetricProtocol.load_state_dict


def test_metric_protocol_stub_bodies_are_inert() -> None:
    metric: MetricProtocol = _StubMetric()
    assert metric.update(torch.zeros(1), label=torch.zeros(1)) is None
    assert metric.compute() is None
    assert metric.reset() is None


def test_requires_device_timing_stub_body_is_inert() -> None:
    descriptor = cast(
        object,
        inspect.getattr_static(RequiresDeviceTiming, "requires_device_timing"),
    )
    assert isinstance(descriptor, property)
    assert descriptor.fget is not None
    assert descriptor.fget(object()) is None


@pytest.mark.parametrize("peak", [0.0, -1.0, float("nan"), float("inf")])
@pytest.mark.parametrize("vector", [False, True])
def test_utilization_rejects_nonpositive_or_nonfinite_peaks(
    peak: float,
    vector: bool,
) -> None:
    config = Utilization.Config()
    if vector:
        config.peak_vector_flops_per_sec = peak
    else:
        config.peak_flops_per_sec = peak
    with pytest.raises(ValueError, match="positive and finite") as exc_info:
        Utilization(config)
    assert str(exc_info.value) == (
        f"{'peak_vector_flops_per_sec' if vector else 'peak_flops_per_sec'} "
        f"must be positive and finite; got {peak}."
    )


def test_utilization_accepts_positive_subunit_peaks() -> None:
    config = Utilization.Config()
    config.peak_flops_per_sec = 0.5
    config.peak_vector_flops_per_sec = 0.25
    meter = Utilization(config)
    assert meter.peak["matmul"] == 0.5
    assert meter.peak["elementwise"] == 0.25


def test_built_alone_it_is_unbound() -> None:
    """A bare ``make`` binds against the metric itself, which holds no model."""
    with pytest.raises(TypeError, match=r"step\.config\.model"):
        Utilization.Config().make()


def test_mfu_uses_whole_step_flops_over_elapsed_seconds() -> None:
    meter_config = Utilization.Config()
    meter_config.tokens_key = "media"
    meter_config.peak_flops_per_sec = 1e9
    meter = Utilization(meter_config)
    meter.bind(_root(Linear.Config(WIDTH_IN, WIDTH_OUT)))

    meter.update(torch.empty(0), media=torch.zeros(2, WIDTH_IN), step_sec=0.5)
    measured = meter.compute()

    assert measured["tokens_per_sec"] == 2 * WIDTH_IN / 0.5
    products = 2 * 2 * WIDTH_IN * WIDTH_OUT
    assert measured["mfu"] == 2 * products / 0.5 / 1e9


def test_compute_reports_every_silo_against_its_own_ceiling() -> None:
    model = Linear.Config(WIDTH_IN, WIDTH_OUT)
    model.bias = True
    meter_config = Utilization.Config()
    meter_config.tokens_key = "media"
    meter_config.peak_flops_per_sec = 1e3
    meter_config.peak_vector_flops_per_sec = 1e9
    meter = Utilization(meter_config)
    meter.bind(_root(model))

    meter.update(torch.empty(0), media=torch.zeros(2, WIDTH_IN), step_sec=2.0)

    # The bias gradient sums the output gradient over rows: one reduction
    # FLOP per output-gradient element.
    products = 2 * 2 * WIDTH_IN * WIDTH_OUT
    assert meter.compute() == {
        "tokens_per_sec": 2 * WIDTH_IN / 2.0,
        "mfu": 2 * products / 2.0 / 1e3,
        "utilization_elementwise": 0.0,
        "utilization_reduction": 2 * WIDTH_OUT / 2.0 / 1e9,
        "utilization_selection": 0.0,
        "utilization_sort": 0.0,
    }


def test_compute_averages_over_the_updates_since_reset() -> None:
    """Tokens and seconds are summed, so one slow step does not dominate."""
    meter_config = Utilization.Config()
    meter_config.tokens_key = "media"
    meter = Utilization(meter_config)
    meter.bind(_root(Linear.Config(WIDTH_IN, WIDTH_OUT)))

    meter.update(torch.empty(0), media=torch.zeros(4, WIDTH_IN), step_sec=1.0)
    meter.update(torch.empty(0), media=torch.zeros(4, WIDTH_IN), step_sec=3.0)
    assert meter.compute()["tokens_per_sec"] == 2 * 4 * WIDTH_IN / 4.0
    meter.reset()
    meter.update(torch.empty(0), media=torch.zeros(2, WIDTH_IN), step_sec=1.0)
    assert meter.compute()["tokens_per_sec"] == 2 * WIDTH_IN


def test_compute_without_an_update_is_empty() -> None:
    """Nothing timed, nothing reported: a zero here would read as an idle run."""
    meter = Utilization(Utilization.Config())
    meter.bind(_root(Linear.Config(WIDTH_IN, WIDTH_OUT)))
    assert meter.compute() == {}


def test_cost_is_traced_once_per_batch_shape() -> None:
    builds: list[None] = []

    class _Built(nn.Module):
        class Config(Fig["_Built"]):
            pass

        def __init__(self, config: Config) -> None:
            del config
            super().__init__()
            builds.append(None)
            self.scale = nn.Parameter(torch.ones(()))

        @override
        def forward(self, x: Tensor) -> Tensor:
            return x * self.scale

    meter = Utilization(Utilization.Config())
    meter.bind(_root(_Built.Config()))

    meter.update(torch.empty(0), input_ids=torch.zeros(2, 3), step_sec=1.0)
    meter.update(torch.empty(0), input_ids=torch.zeros(2, 3), step_sec=1.0)
    assert len(builds) == 1
    meter.update(torch.empty(0), input_ids=torch.zeros(4, 3), step_sec=1.0)
    assert len(builds) == 2
    meter.update(torch.empty(0), input_ids=torch.zeros(2, 4), step_sec=1.0)
    assert len(builds) == 3


def test_update_traces_the_batch_tensor_under_the_steps_autocast_dtype() -> None:
    seen: list[tuple[tuple[int, ...], torch.dtype | None]] = []

    class _Spy(nn.Module):
        class Config(Fig["_Spy"]):
            pass

        def __init__(self, config: Config) -> None:
            del config
            super().__init__()

        @override
        def forward(self, x: Tensor) -> Tensor:
            dtype = torch.get_autocast_dtype("cpu")
            seen.append(
                (tuple(x.shape), dtype if torch.is_autocast_enabled("cpu") else None),
            )
            return x

    meter = Utilization(Utilization.Config())
    meter.bind(_root(_Spy.Config()))
    meter.update(torch.empty(0), input_ids=torch.zeros(2, 3, 4), step_sec=1.0)
    assert seen[-1] == ((2, 3, 4), None)

    autocast = Utilization(Utilization.Config())
    autocast.bind(
        SimpleNamespace(
            step=SimpleNamespace(
                config=SimpleNamespace(
                    model=_Spy.Config(),
                    dtype_autocast=torch.bfloat16,
                ),
            ),
        ),
    )
    autocast.update(torch.empty(0), input_ids=torch.zeros(2, 3), step_sec=1.0)
    assert seen[-1] == ((2, 3), torch.bfloat16)


def test_parameter_reductions_use_each_updates_actual_rows() -> None:
    model = Linear.Config(WIDTH_IN, WIDTH_OUT)
    model.bias = True
    config = Utilization.Config()
    config.tokens_key = "media"
    config.peak_vector_flops_per_sec = 1_000
    meter = Utilization(config)
    meter.bind(_root(model))

    meter.update(torch.empty(0), media=torch.zeros(2, WIDTH_IN), step_sec=1.0)
    meter.update(torch.empty(0), media=torch.zeros(3, WIDTH_IN), step_sec=1.0)

    assert meter.compute()["utilization_reduction"] == (2 + 3) * WIDTH_OUT / 2 / 1_000


def test_bind_rejects_evaluation_placement() -> None:
    meter = Utilization(Utilization.Config())
    root = SimpleNamespace(
        step=SimpleNamespace(
            config=SimpleNamespace(model=Linear.Config(WIDTH_IN, WIDTH_OUT)),
        ),
        metrics_eval={"utilization": meter},
    )
    with pytest.raises(ValueError, match=r"metrics_train.*metrics_eval"):
        meter.bind(root)


def test_bind_rejects_a_model_config_that_makes_nothing() -> None:
    meter = Utilization(Utilization.Config())
    with pytest.raises(TypeError, match=r"SimpleNamespace has no make\(\)"):
        meter.bind(_root(SimpleNamespace()))


def test_bind_rejects_a_root_without_a_model_config() -> None:
    meter = Utilization(Utilization.Config())
    with pytest.raises(TypeError, match=r"step\.config\.model"):
        meter.bind(SimpleNamespace(step=SimpleNamespace()))


def test_update_before_bind_fails_loudly() -> None:
    meter = Utilization(Utilization.Config())
    with pytest.raises(RuntimeError, match="bind") as exc_info:
        meter.update(torch.empty(0), input_ids=torch.zeros(2, 8), step_sec=1.0)
    assert str(exc_info.value) == (
        "bind() must precede update(); build through make()."
    )


def test_update_rejects_a_non_tensor_token_field() -> None:
    meter_config = Utilization.Config()
    meter_config.tokens_key = "valid_count"
    meter = Utilization(meter_config)
    meter.bind(_root(Linear.Config(WIDTH_IN, WIDTH_OUT)))
    with pytest.raises(TypeError, match="valid_count"):
        meter.update(torch.empty(0), valid_count=4, step_sec=1.0)


def test_update_requires_step_sec() -> None:
    """A bus without ``step_sec`` is a caller that cannot be timed."""
    meter = Utilization(Utilization.Config())
    meter.bind(_root(Linear.Config(WIDTH_IN, WIDTH_OUT)))
    with pytest.raises(TypeError) as exc_info:
        meter.update(torch.empty(0), input_ids=torch.zeros(2, 8))
    assert str(exc_info.value) == (
        "update() needs a floating-point step_sec on the metric bus."
    )


def test_update_reports_the_actual_non_tensor_field_type() -> None:
    config = Utilization.Config()
    config.tokens_key = "valid_count"
    meter = Utilization(config)
    meter.bind(_root(Linear.Config(WIDTH_IN, WIDTH_OUT)))
    with pytest.raises(TypeError, match="valid_count") as exc_info:
        meter.update(torch.empty(0), valid_count=4, step_sec=1.0)
    assert str(exc_info.value) == (
        "batch['valid_count'] is int, not a Tensor; tokens_key must select "
        "the token tensor."
    )


def test_state_round_trips_as_nothing() -> None:
    meter = Utilization(Utilization.Config())
    assert meter.state_dict() == {}
    meter.load_state_dict({"anything": 1})
    assert meter.state_dict() == {}


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
