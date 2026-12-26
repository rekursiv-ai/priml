"""Check history-only forecasting and the shared training controls."""

from __future__ import annotations

from typing import TYPE_CHECKING, override
from unittest import mock

import math

from configgle import Fig, Makeable, PartialConfig
from torch import Tensor, nn

import pytest
import torch

from priml.baselines.oscillator.adaptation import (
    FixedPhysics,
    LastObservation,
    ObservedDLinear,
    ObservedForecaster,
    ObservedHistory,
    ObservedNeuralForecast,
    ObservedRidge,
    RecentPhysics,
)
from priml.baselines.oscillator.regimes import (
    ObservedChange,
    ObservedWindows,
    PositionObservation,
    RegimeData,
    RegimeDynamics,
)
from priml.cost import cost
from priml.model.sequential import Sequential
from priml.model.special import Identity
from priml.model.swiglu import SwiGLU
from priml.train.ema import EMA
from priml.train.grad_clip import GlobalNormClip


if TYPE_CHECKING:
    from collections.abc import Callable


def test_dlinear_adapter_preserves_original_initialization_and_forward() -> None:
    cfg = ObservedDLinear.Config()
    cfg.seq_len, cfg.pred_len, cfg.channels = 7, 3, 2
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(17)
        original = cfg.model.make()
        torch.default_generator.manual_seed(17)
        adapted = cfg.make()
    media = torch.arange(5 * 7 * 2).reshape(5, 7, 2).float() / 13
    assert torch.equal(
        original(media),
        adapted(media=media, label=torch.zeros(5, 3, 2)),
    )
    assert all(
        torch.equal(v, adapted.model.state_dict()[k])
        for k, v in original.state_dict().items()
    )


def test_nonlinear_block_receives_all_observed_geometry() -> None:
    cfg = ObservedHistory.Config(seq_len=7, pred_len=3, channels=2)
    model = cfg.make()
    assert model(torch.ones(5, 7, 2), label=None).shape == (5, 3, 2)
    with pytest.raises(ValueError, match="positive"):
        ObservedHistory.Config(channels=0).make()


@pytest.mark.parametrize("channels", [1, 4])
def test_dlinear_adapter_traces_and_stays_on_its_input_device(channels: int) -> None:
    cfg = ObservedDLinear.Config()
    cfg.seq_len, cfg.pred_len, cfg.channels = 7, 5, channels
    # PositionObservation forces a single visible coordinate in the masked task.
    inputs = torch.randn(3, 7, channels, requires_grad=True)
    module = cfg.make()
    assert cost(cfg, inputs).params == sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("composed", [False, True])
def test_history_traces_and_stays_on_its_input_device(
    channels: int,
    composed: bool,
) -> None:
    cfg = ObservedHistory.Config(seq_len=7, pred_len=5, channels=channels)
    if composed:
        cfg.block = Sequential.Config(
            elements=[
                SwiGLU.Config(channels_hidden=11, channels_out=13, bias=True),
                SwiGLU.Config(channels_hidden=17, bias=True),
            ],
        )
    else:
        assert isinstance(cfg.block, SwiGLU.Config)
        cfg.block.channels_hidden = 11
    # PositionObservation forces one channel; the full physical state has two.
    inputs = torch.randn(3, 7, channels, requires_grad=True)
    module = cfg.make()
    assert cost(cfg, inputs).params == sum(p.numel() for p in module.parameters())


def test_history_finalize_leaves_a_block_that_declares_no_width_alone() -> None:
    """``propagate_attr`` skips a child its width checks reject.

    Those checks read declared members only (``inspect.getattr_static``), while
    ``hasattr`` also asks ``__getattr__``: widths answered only there make the
    one child the checks reject and a check-free propagation would overwrite.
    """

    class Undeclared(nn.Module):
        class Config(Fig["Undeclared"]):
            def __getattr__(self, name: str) -> int:
                if name in {"channels_in", "channels_out"}:
                    return 3
                raise AttributeError(name)

        @override
        def forward(self, x: Tensor) -> Tensor:
            return x

    history = ObservedHistory.Config()
    history.seq_len, history.pred_len, history.channels = 7, 5, 2
    block = history.block = Undeclared.Config()
    history.finalize()
    assert (block.channels_in, block.channels_out) == (3, 3)


def test_history_finalize_gives_the_block_the_flattened_widths() -> None:
    history = ObservedHistory.Config()
    history.seq_len, history.pred_len, history.channels = 7, 5, 2
    block = history.block
    assert isinstance(block, SwiGLU.Config)
    history.finalize()
    assert (block.channels_in, block.channels_out) == (7 * 2, 5 * 2)


def test_pooled_ridge_learns_affine_history_mapping_without_validation_targets() -> (
    None
):
    generator = torch.Generator().manual_seed(31)
    media = torch.randn(37, 5, 2, generator=generator, dtype=torch.float64)
    weights = torch.randn(10, 6, generator=generator, dtype=torch.float64)
    label = (media.flatten(1) @ weights + 0.7).reshape(37, 3, 2)
    windows = ObservedWindows(media=media, label=label)
    cfg = ObservedRidge.Config(penalty=1e-9)
    first, second = cfg.make(), cfg.make()
    dynamics = RegimeDynamics.Config().make()
    first.fit(windows, validation=windows, dynamics=dynamics)
    poisoned = ObservedWindows(media=media + 100, label=label - 100)
    second.fit(windows, validation=poisoned, dynamics=dynamics)
    unseen = torch.randn(7, 5, 2, generator=generator, dtype=torch.float64)
    expected = (unseen.flatten(1) @ weights + 0.7).reshape(7, 3, 2)
    torch.testing.assert_close(first.predict(unseen), expected, atol=1e-8, rtol=1e-8)
    assert torch.equal(first.predict(unseen), second.predict(unseen))


def test_ridge_minimizes_the_penalized_error_of_standardized_histories() -> None:
    generator = torch.Generator().manual_seed(23)
    # Each coordinate has its own spread, so the penalty tells how it was scaled.
    spread = torch.tensor([[0.01, 3.0], [0.2, 0.5], [7.0, 0.04]], dtype=torch.float64)
    media = 5 + spread * torch.randn(9, 3, 2, generator=generator, dtype=torch.float64)
    label = torch.randn(9, 4, 2, generator=generator, dtype=torch.float64)
    windows = ObservedWindows(media=media, label=label)
    model = ObservedRidge.Config(penalty=0.3).make()
    model.fit(windows, validation=windows, dynamics=RegimeDynamics.Config().make())

    raw, target = media.flatten(1), label.flatten(1)
    center = raw.mean(0)
    deviation = (raw - center).square().mean(0).sqrt()
    # Ridge is least squares on the design augmented by sqrt(penalty) * identity.
    weights = torch.linalg.lstsq(
        torch.cat(
            ((raw - center) / deviation, 0.3**0.5 * torch.eye(6, dtype=torch.float64)),
        ),
        torch.cat((target - target.mean(0), torch.zeros(6, 8, dtype=torch.float64))),
    )[0]
    unseen = 5 + spread * torch.randn(7, 3, 2, generator=generator, dtype=torch.float64)
    expected = ((unseen.flatten(1) - center) / deviation) @ weights + target.mean(0)
    prediction = model.predict(unseen)
    torch.testing.assert_close(
        prediction,
        expected.reshape(7, 4, 2),
        rtol=1e-11,
        atol=1e-11,
    )
    assert model.predict(unseen.float()).dtype == torch.float32


@pytest.mark.parametrize("position_only", [False, True])
def test_recent_physics_identifies_a_solvable_observed_change(
    position_only: bool,
) -> None:
    cfg = RegimeData.Config(seq_len=43, pred_len=13)
    cfg.schedule = ObservedChange.Config(recent_steps=(19, 23))
    if position_only:
        cfg.observation = PositionObservation.Config()
    data = cfg.make()
    train = data.sample(count=3, seed=37).windows
    evaluation = data.sample(count=5, seed=41)
    method = RecentPhysics.Config(visible_steps=17).make()
    method.fit(train, validation=train, dynamics=data.dynamics)
    prediction = method.predict(evaluation.windows.media)
    assert prediction.shape == evaluation.windows.label.shape
    assert (
        float((prediction[..., 0] - evaluation.windows.label[..., 0]).square().mean())
        < 1e-5
    )
    if not position_only:
        assert torch.equal(
            method.observed_state(evaluation.windows.media),
            evaluation.windows.media[:, -1],
        )


def test_fixed_physics_uses_no_parameter_identification_solve() -> None:
    cfg = RegimeData.Config(seq_len=7, pred_len=5)
    # Off the defaults: the control must roll out on the data's own time grid.
    cfg.dynamics = RegimeDynamics.Config(step_size=0.1, substeps=3)
    data = cfg.make()
    windows = data.sample(count=3, seed=43).windows
    method = FixedPhysics.Config().make()
    method.fit(windows, validation=windows, dynamics=data.dynamics)
    with mock.patch.object(
        torch.linalg,
        "solve",
        side_effect=AssertionError("hidden fit"),
    ):
        state, coefficients = method.identify(windows.media)
        prediction = method.predict(windows.media)
    assert torch.equal(state, windows.media[:, -1])
    expected = data.dynamics.forecast(state, coefficients=coefficients, steps=5)
    assert torch.equal(prediction, expected)
    assert method.predict(windows.media.float()).dtype == torch.float32


def test_persistence_uses_the_newest_observation_without_storage_aliasing() -> None:
    data = RegimeData.Config(seq_len=11, pred_len=5).make()
    windows = data.sample(count=3, seed=47).windows
    method = LastObservation.Config().make()
    method.fit(windows, validation=windows, dynamics=data.dynamics)
    prediction = method.predict(windows.media)
    assert torch.equal(prediction, windows.media[:, -1:].expand(-1, 5, -1))
    prediction.zero_()
    assert windows.media.any()


@pytest.mark.parametrize(
    "factory",
    [
        ObservedRidge.Config,
        RecentPhysics.Config,
        FixedPhysics.Config,
        LastObservation.Config,
    ],
)
def test_controls_without_gradient_training_report_no_updates(
    factory: Callable[[], Makeable[ObservedForecaster]],
) -> None:
    data = RegimeData.Config(seq_len=7, pred_len=3).make()
    windows = data.sample(count=3, seed=41).windows
    method = factory().make()
    fit = method.fit(windows, validation=windows, dynamics=data.dynamics)
    assert fit == {"attempted_updates": 0}


@pytest.mark.parametrize(
    "factory",
    [
        ObservedRidge.Config,
        RecentPhysics.Config,
        FixedPhysics.Config,
        LastObservation.Config,
        ObservedNeuralForecast.Config,
    ],
)
def test_prediction_requires_a_fit(
    factory: Callable[[], Makeable[ObservedForecaster]],
) -> None:
    with pytest.raises(RuntimeError, match="Fit"):
        factory().make().predict(torch.zeros(3, 7, 2))


def test_training_honors_accumulation_clipping_ema_and_best_checkpoint() -> None:
    data = RegimeData.Config(seq_len=7, pred_len=3).make()
    windows = data.sample(count=5, seed=53).windows
    cfg = ObservedNeuralForecast.Config()
    cfg.seq_len, cfg.pred_len, cfg.channels = 7, 3, 2
    cfg.step.train_budget_steps = 3
    cfg.validation_every = 2
    cfg.batch_size = 4
    cfg.step.accumulate_grad_batches = 2
    clip = cfg.step.clip = GlobalNormClip.Config()
    clip.max_norm = 1e-5
    cfg.step.ema = EMA.Config(decay=0.5)
    method = cfg.make()
    with (
        mock.patch.object(
            method.step,
            "train_step",
            wraps=method.step.train_step,
        ) as train,
        mock.patch.object(
            torch.nn.utils,
            "clip_grads_with_norm_",
            wraps=torch.nn.utils.clip_grads_with_norm_,
        ) as rescale,
    ):
        fit = method.fit(windows, validation=windows, dynamics=data.dynamics)
    assert train.call_count == 6
    assert rescale.call_count == 3
    assert fit["attempted_updates"] == 3
    assert fit["skipped_updates"] == 0
    assert method.step.global_step == fit["best_update"]
    assert method.step.ema.global_step == fit["best_update"]
    assert method.step.accumulation_steps == 0
    assert torch.isfinite(method.predict(windows.media)).all()
    with pytest.raises(RuntimeError, match="fresh"):
        method.fit(windows, validation=windows, dynamics=data.dynamics)


def test_training_uses_configured_compiler() -> None:
    data = RegimeData.Config(seq_len=7, pred_len=3).make()
    windows = data.sample(count=3, seed=59).windows
    cfg = ObservedNeuralForecast.Config()
    cfg.seq_len, cfg.pred_len, cfg.channels = 7, 3, 2
    cfg.step.train_budget_steps = 2
    cfg.validation_every = 3

    def passthrough(model: torch.nn.Module) -> torch.nn.Module:
        return model

    with mock.patch.object(torch, "compile", side_effect=passthrough) as compile_model:
        cfg.step.compile = PartialConfig(torch.compile)
        method = cfg.make()
        method.fit(windows, validation=windows, dynamics=data.dynamics)
    assert compile_model.call_count == 1


def test_nonfinite_gradient_control_skips_updates_without_corrupting_weights() -> None:
    data = RegimeData.Config(seq_len=7, pred_len=3).make()
    windows = data.sample(count=3, seed=79).windows
    cfg = ObservedNeuralForecast.Config()
    cfg.seq_len, cfg.pred_len, cfg.channels = 7, 3, 2
    cfg.step.train_budget_steps = 2
    cfg.step.skip_step_on_nonfinite_grad = True
    method = cfg.make()
    before = {k: v.clone() for k, v in method.step.model.state_dict().items()}
    preprocess = method.step.preprocess_batch

    def corrupt_training_labels(batch: dict[str, object]) -> dict[str, object]:
        processed = preprocess(batch)
        label = processed.get("label")
        if isinstance(label, torch.Tensor):
            processed["label"] = torch.full_like(label, math.nan)
        return processed

    with mock.patch.object(
        method.step,
        "preprocess_batch",
        side_effect=corrupt_training_labels,
    ):
        fit = method.fit(windows, validation=windows, dynamics=data.dynamics)
    assert fit["attempted_updates"] == fit["skipped_updates"] == 2
    assert all(
        torch.equal(value, method.step.model.state_dict()[name])
        for name, value in before.items()
    )


def test_no_finite_validation_checkpoint_is_an_explicit_failure() -> None:
    data = RegimeData.Config(seq_len=7, pred_len=3).make()
    windows = data.sample(count=3, seed=61).windows
    cfg = ObservedNeuralForecast.Config()
    cfg.seq_len, cfg.pred_len, cfg.channels = 7, 3, 2
    cfg.step.train_budget_steps = 2
    method = cfg.make()
    with (
        mock.patch.object(
            method,
            "predict",
            return_value=torch.full_like(windows.label, math.nan),
        ),
        pytest.raises(ValueError, match="No finite"),
    ):
        method.fit(windows, validation=windows, dynamics=data.dynamics)
    with pytest.raises(RuntimeError, match="Fit"):
        method.predict(windows.media)


def test_training_rejects_unmatched_geometry() -> None:
    data = RegimeData.Config(seq_len=11, pred_len=5).make()
    windows = data.sample(count=3, seed=67).windows
    cfg = ObservedNeuralForecast.Config()
    cfg.step.train_budget_steps = 2
    with pytest.raises(ValueError, match="geometry"):
        cfg.make().fit(windows, validation=windows, dynamics=data.dynamics)


@pytest.mark.parametrize("budget", [0.0, 1.5, math.inf])
def test_neural_budget_must_be_finite_and_whole(budget: float) -> None:
    cfg = ObservedNeuralForecast.Config()
    cfg.step.train_budget_steps = budget
    with pytest.raises(ValueError, match="whole count"):
        cfg.make()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("batch_size", 0),
        ("validation_every", 0),
        ("step.train_budget_sec", 5.0),
        ("step.train_budget_epochs", 2.0),
        ("step.dtype_autocast", torch.bfloat16),
    ],
)
def test_neural_rejects_unsupported_controls(field: str, value: object) -> None:
    cfg = ObservedNeuralForecast.Config()
    if field.startswith("step."):
        setattr(cfg.step, field.split(".")[1], value)
    else:
        setattr(cfg, field, value)
    with pytest.raises(ValueError, match=r"positive|counts|updates|autocast"):
        cfg.make()


def test_neural_requires_model_owned_geometry() -> None:
    cfg = ObservedNeuralForecast.Config()
    cfg.step.model = Identity.Config()
    with pytest.raises(TypeError, match="geometry"):
        cfg.make()


@pytest.mark.parametrize("penalty", [0.0, -1.0, math.inf, math.nan])
def test_ridge_penalty_is_positive_and_finite(penalty: float) -> None:
    with pytest.raises(ValueError, match="penalty"):
        ObservedRidge.Config(penalty=penalty).make()
    with pytest.raises(ValueError, match="penalty"):
        RecentPhysics.Config(penalty=penalty).make()


def test_physics_rejects_invalid_history_and_parameter_bounds() -> None:
    data = RegimeData.Config(seq_len=11, pred_len=5).make()
    windows = data.sample(count=3, seed=71).windows
    method = RecentPhysics.Config().make()
    with pytest.raises(RuntimeError, match="Fit"):
        method.observed_state(windows.media)
    with pytest.raises(RuntimeError, match="Fit"):
        method.identify(windows.media)
    method.fit(windows, validation=windows, dynamics=data.dynamics)
    for media in (windows.media[:, :4], windows.media[..., 0], torch.zeros(3, 7, 4)):
        with pytest.raises(ValueError, match="observations"):
            method.identify(media)
        with pytest.raises(ValueError, match="observations"):
            method.observed_state(media)
    with pytest.raises(ValueError, match="seven"):
        RecentPhysics.Config(visible_steps=6).make()
    shortest = RecentPhysics.Config(visible_steps=7).make()
    shortest.fit(windows, validation=windows, dynamics=data.dynamics)
    assert shortest.predict(windows.media[:, -7:]).shape == windows.label.shape


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        ((0.1, -0.2, 0.0), (4.0, 1.0, 2.0)),
        ((0.1, 0.5, 0.0), (4.0, 0.5, 2.0)),
        ((0.1, 0.5, 0.0), (4.0, 0.2, 2.0)),
        ((0.1, 0.0, 0.0), (4.0, 1.0, math.inf)),
        ((0.1, math.nan, 0.0), (4.0, 1.0, 2.0)),
    ],
)
def test_identification_bounds_must_be_finite_and_ordered(
    lower: tuple[float, float, float],
    upper: tuple[float, float, float],
) -> None:
    with pytest.raises(ValueError, match="bounds"):
        RecentPhysics.Config(lower=lower, upper=upper).make()


@pytest.mark.parametrize("field", ["lower", "upper"])
def test_identification_needs_both_bounds_of_every_coefficient(field: str) -> None:
    cfg = RecentPhysics.Config()
    # An override can carry a length the annotation forbids.
    setattr(cfg, field, (0.1, 0.5))
    with pytest.raises(ValueError, match="argument 2 is"):
        cfg.make()


@pytest.mark.parametrize(
    "coefficients",
    [(0.0, 0.1, 0.0), (1.0, -0.1, 0.0), (1.0, 0.1, math.nan), (math.inf, 0.1, 0.0)],
)
def test_the_approximate_force_law_must_be_physical(
    coefficients: tuple[float, float, float],
) -> None:
    with pytest.raises(ValueError, match="physical"):
        FixedPhysics.Config(coefficients=coefficients).make()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
