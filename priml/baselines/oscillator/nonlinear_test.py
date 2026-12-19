"""Check nonlinear capacity, checkpoint selection, and history masking."""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, cast, override
from unittest import mock

import math

from configgle import Fig, Makes, PartialConfig
from torch import Tensor

import pytest
import torch

from priml.baselines.oscillator.benchmark import ForecastStudy
from priml.baselines.oscillator.data import Oscillator, Windows
from priml.baselines.oscillator.experiments import exp014, exp029
from priml.baselines.oscillator.nonlinear import (
    HistoryAblation,
    HistoryNetwork,
    KernelCorrection,
    NeuralForecast,
    PolynomialKernel,
)
from priml.cost import cost
from priml.model.init import unit_fan_in_uniform
from priml.model.sequential import Sequential
from priml.model.swiglu import SwiGLU
from priml.testing.devices import fake_accelerator
from priml.testing.golden import assert_pprint_golden
from priml.train.grad_clip import GlobalNormClip
from priml.train.train_step import TrainStep


if TYPE_CHECKING:
    from priml.baselines.oscillator.train_step import FitReport
    from priml.loss.custom_types import LossOutput
    from priml.train.custom_types import TrainStepOutput


def test_quadratic_kernel_learns_an_interaction_affine_features_cannot() -> None:
    train = _windows()
    method = KernelCorrection.Config().make()
    unused = Windows(
        media=torch.full_like(train.media, float("nan")),
        label=train.label,
    )
    method.fit(
        train,
        validation=unused,
        synthetic=unused,
        simulator=Oscillator.Config().make(),
    )
    prediction = method.predict(train.media * 1.1)
    target = train.label * 1.21
    assert prediction.shape == target.shape
    assert prediction.dtype == target.dtype
    assert (prediction - target).square().mean() < 0.01 * target.square().mean()


def test_kernel_correction_is_the_dual_ridge_solve_on_standardized_histories() -> None:
    """Three training histories of four steps, five-step targets, float64.

    A kernel that scores one for identical histories and zero otherwise makes
    the gram the identity, so the dual weights are the centred residuals over
    ``1 + penalty``: a training history gets its own residual shrunk toward
    the mean residual, an unseen history gets the mean residual. The scale is
    the population deviation of the three training histories.
    """

    class MatchKernel:
        class Config(Fig["MatchKernel"]):
            pass

        def __init__(self, config: Config) -> None:
            del config
            self.calls: list[tuple[Tensor, Tensor]] = []

        def __call__(self, left: Tensor, right: Tensor) -> Tensor:
            self.calls.append((left, right))
            return (left[:, None] == right[None]).all(dim=-1).to(left.dtype)

    media = torch.arange(3 * 4 * 2, dtype=torch.float64).reshape(3, 4, 2).square() / 500
    label = torch.arange(3 * 5 * 2, dtype=torch.float64).reshape(3, 5, 2).sin()
    train = Windows(media=media, label=label)
    cfg = KernelCorrection.Config()
    cfg.kernel = MatchKernel.Config()
    method = cfg.make()
    simulator = Oscillator.Config().make()
    report = method.fit(train, validation=train, synthetic=train, simulator=simulator)
    assert report == {"updates": 0, "best_update": 0, "pretrain_updates": 0}

    flat = media.flatten(start_dim=1)
    mean = flat.sum(dim=0) / 3
    scale = ((flat - mean).square().sum(dim=0) / 3).sqrt()
    kernel = method.kernel
    assert isinstance(kernel, MatchKernel)
    for fitted in kernel.calls[0]:
        torch.testing.assert_close(fitted, (flat - mean) / scale, rtol=0, atol=1e-12)

    queries = torch.cat((media, media[:1] + 1))
    prediction = method.predict(queries)
    residual = (label - simulator.forecast_history(media, steps=5)).flatten(start_dim=1)
    centre = residual.sum(dim=0) / 3
    correction = torch.cat(
        ((residual - centre) / (1 + cfg.penalty) + centre, centre[None]),
    )
    torch.testing.assert_close(
        prediction,
        simulator.forecast_history(queries, steps=5) + correction.reshape(4, 5, 2),
        rtol=0,
        atol=1e-12,
    )
    asked, known = kernel.calls[1]
    torch.testing.assert_close(
        asked,
        (queries.flatten(start_dim=1) - mean) / scale,
        rtol=0,
        atol=1e-12,
    )
    assert torch.equal(known, kernel.calls[0][0])


def test_kernel_gram_is_symmetric_positive_and_degree_changes_features() -> None:
    values = _windows().media.flatten(start_dim=1).double()
    cfg = PolynomialKernel.Config()
    nonlinear = cfg.make()(values, values)
    assert torch.equal(nonlinear, nonlinear.T)
    directions = torch.arange(len(values) * 3).reshape(len(values), 3).double() - 5
    assert ((nonlinear @ directions) * directions).sum(dim=0).min() >= 0
    cfg.degree = 1
    assert not torch.equal(nonlinear, cfg.make()(values, values))
    left, right = values[:2], values[2:5]
    torch.testing.assert_close(
        PolynomialKernel.Config(degree=3, offset=0.5).make()(left, right),
        (0.5 + left @ right.T / values.shape[1]).pow(3),
    )
    cfg.offset = 0.0
    torch.testing.assert_close(
        cfg.make()(left, right),
        left @ right.T / values.shape[1],
    )


@pytest.mark.parametrize(
    ("degree", "offset"),
    [(0, 1.0), (2, -1.0), (2, math.inf), (2, math.nan)],
)
def test_bad_kernel_settings_are_rejected(degree: int, offset: float) -> None:
    cfg = PolynomialKernel.Config()
    cfg.degree = degree
    cfg.offset = offset
    with pytest.raises(
        ValueError,
        match=r"^The kernel needs a positive degree and nonnegative offset\.$",
    ):
        cfg.make()


@pytest.mark.parametrize("penalty", [0.0, -1.0, math.inf, math.nan])
def test_kernel_penalty_must_be_finite_and_positive(penalty: float) -> None:
    cfg = KernelCorrection.Config()
    cfg.penalty = penalty
    with pytest.raises(
        ValueError,
        match=r"^The kernel penalty must be finite and positive\.$",
    ):
        cfg.make()


def test_kernel_prediction_requires_a_fit() -> None:
    with pytest.raises(
        RuntimeError,
        match=r"^Fit the kernel correction before predicting\.$",
    ):
        KernelCorrection.Config().make().predict(_windows().media)


def test_network_geometry_reaches_the_injected_block() -> None:
    cfg = _neural_config().step.model.copy_tree().finalize()
    assert isinstance(cfg.block, SwiGLU.Config)
    assert (cfg.block.channels_in, cfg.block.channels_out) == (3 * 2, 4 * 2)
    assert cfg.block.channels_hidden == 4
    output = cfg.make()(media=_windows().media)
    assert output.shape == _windows().label.shape
    with pytest.raises(ValueError, match="geometry"):
        cfg.make()(media=_windows().media[:, :2])
    cfg.seq_len = 0
    with pytest.raises(ValueError, match="positive"):
        cfg.make()


def test_history_network_takes_one_step_and_rejects_none() -> None:
    config = HistoryNetwork.Config()
    config.seq_len = config.pred_len = 1
    model = config.make()
    assert model.config.seq_len == 1
    config.pred_len = 0
    with pytest.raises(
        ValueError,
        match=r"^History and forecast lengths must be positive\.$",
    ):
        config.make()


def test_history_network_traces_and_stays_on_its_input_device() -> None:
    config = _neural_config().step.model
    inputs = torch.randn(5, 3, 2, requires_grad=True)
    module = config.make()
    assert cost(config, inputs).params == sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize("accumulate", [1, 3])
def test_network_uses_common_updates_and_restores_the_selected_full_state(
    accumulate: int,
) -> None:
    cfg = _neural_config()
    cfg.step.accumulate_grad_batches = accumulate
    clip = cfg.step.clip = GlobalNormClip.Config()
    clip.max_norm = 0.1
    method = cfg.make()
    train = _windows()
    report = method.fit(
        train,
        validation=train,
        synthetic=train,
        simulator=Oscillator.Config().make(),
    )
    assert report["updates"] == 3
    assert report["pretrain_updates"] == 0
    assert 0 < report["best_update"] <= 3
    assert method.step.global_step == report["best_update"]
    assert method.step.accumulation_steps == 0
    assert "validation_scaled_mse" in report
    _, scale = train.channel_stats()
    actual = float(
        ((method.predict(train.media) - train.label) / scale).square().mean(),
    )
    assert actual == pytest.approx(report["validation_scaled_mse"], abs=1e-7)
    assert method.step.last_grad_norm is not None
    assert float(method.step.last_grad_norm) >= 0
    with pytest.raises(RuntimeError, match=r"^Build a fresh network for each run\.$"):
        method.fit(
            train,
            validation=train,
            synthetic=train,
            simulator=Oscillator.Config().make(),
        )


def test_skipped_network_attempts_report_zero_actual_optimizer_updates() -> None:
    cfg = _neural_config()
    cfg.updates = 2
    cfg.step.skip_step_on_nonfinite_grad = True
    cfg.step.loss = PartialConfig(_finite_loss_nan_gradient)
    method = cfg.make()
    before = [parameter.clone() for parameter in method.step.model.parameters()]
    train = _windows()
    report = method.fit(
        train,
        validation=train,
        synthetic=train,
        simulator=Oscillator.Config().make(),
    )
    assert report["updates"] == 0
    assert report["best_update"] == 0
    assert report.get("attempted_updates") == 2
    assert report.get("skipped_updates") == 2
    assert report.get("best_attempt") == 1
    assert method.step.global_step == method.step.skipped_steps == 1
    assert all(
        torch.equal(parameter, original)
        for parameter, original in zip(
            method.step.model.parameters(),
            before,
            strict=True,
        )
    )


@pytest.mark.parametrize("budget", [0.0, -1.0, 1.5, math.inf, math.nan])
def test_network_update_budget_must_be_a_finite_positive_integer(budget: float) -> None:
    cfg = _neural_config()
    cfg.step.train_budget_steps = budget
    with pytest.raises(
        ValueError,
        match=r"^The network needs a finite positive integer update budget\.$",
    ):
        cfg.make()


def test_network_accepts_a_single_update() -> None:
    cfg = _neural_config()
    cfg.updates = 1
    assert cfg.make().config.updates == 1


@pytest.mark.parametrize("bad", ["batch_size", "validation_every"])
def test_network_batch_and_validation_interval_must_be_positive(bad: str) -> None:
    cfg = _neural_config()
    if bad == "batch_size":
        cfg.batch_size = 0
    else:
        cfg.validation_every = 0
    with pytest.raises(
        ValueError,
        match=r"^Batch size and validation interval must be positive\.$",
    ):
        cfg.make()


@pytest.mark.parametrize(
    "control",
    ["dtype_autocast", "train_budget_sec", "train_budget_epochs"],
)
def test_network_rejects_training_controls_it_cannot_honor(control: str) -> None:
    cfg = _neural_config()
    if control == "dtype_autocast":
        cfg.step.dtype_autocast = torch.bfloat16
    elif control == "train_budget_sec":
        cfg.step.train_budget_sec = 1.0
    else:
        cfg.step.train_budget_epochs = 1.0
    with pytest.raises(
        ValueError,
        match=rf"^The history network does not support {control}\.$",
    ):
        cfg.make()


def test_network_rejects_wrong_geometry_and_prediction_before_fitting() -> None:
    method = _neural_config().make()
    train = _windows()
    with pytest.raises(RuntimeError, match=r"^Fit the network before predicting\.$"):
        method.predict(train.media)
    invalid = Windows(media=train.media, label=train.label[:, :3])
    with pytest.raises(
        ValueError,
        match=r"^Data does not match the history network geometry\.$",
    ):
        method.fit(
            invalid,
            validation=train,
            synthetic=train,
            simulator=Oscillator.Config().make(),
        )


def test_network_prediction_standardizes_its_input_and_restores_units() -> None:
    class CountingStep(TrainStep):
        class Config(Makes["CountingStep"], TrainStep.Config[HistoryNetwork.Config]):
            model: HistoryNetwork.Config = field(default_factory=HistoryNetwork.Config)
            """The network the step trains and evaluates."""

        def __init__(self, config: Config) -> None:
            super().__init__(config)
            self.asked: list[Tensor] = []

        @override
        def call_eval(self, *args: object, **kwargs: object) -> object:
            del args
            media = kwargs["media"]
            assert isinstance(media, Tensor)
            self.asked.append(media)
            return torch.arange(len(media) * 4 * 2).reshape(len(media), 4, 2) / 7

    cfg = _neural_config()
    step = CountingStep.Config()
    step.update(cfg.step)
    cfg.step = step
    method = cfg.make()
    base = _windows()
    train = Windows(media=base.media + 0.5, label=base.label - 0.25)
    method.fit(
        train,
        validation=train,
        synthetic=train,
        simulator=Oscillator.Config().make(),
    )
    mean, scale = train.channel_stats()
    media = train.media[:5] * 2
    prediction = method.predict(media)
    assert isinstance(method.step, CountingStep)
    assert torch.equal(method.step.asked[-1], (media - mean) / scale)
    forecast = torch.arange(5 * 4 * 2).reshape(5, 4, 2) / 7
    assert torch.equal(prediction, forecast * scale + mean)


def test_network_prediction_returns_to_the_history_device() -> None:
    class AwayStep(TrainStep):
        class Config(Makes["AwayStep"], TrainStep.Config[HistoryNetwork.Config]):
            model: HistoryNetwork.Config = field(default_factory=HistoryNetwork.Config)
            """The network the step trains and evaluates."""

        def __init__(self, config: Config) -> None:
            super().__init__(config)
            self.away = False

        @override
        def call_eval(self, *args: object, **kwargs: object) -> object:
            output = super().call_eval(*args, **kwargs)
            assert isinstance(output, Tensor)
            return output.cuda() if self.away else output

    cfg = _neural_config()
    step = AwayStep.Config()
    step.update(cfg.step)
    cfg.step = step
    method = cfg.make()
    train = _windows()
    method.fit(
        train,
        validation=train,
        synthetic=train,
        simulator=Oscillator.Config().make(),
    )
    assert isinstance(method.step, AwayStep)
    # Differentiating needs a real device, so only the forecast leaves the host.
    method.step.away = True
    with fake_accelerator("NeuralForecast.predict"):
        prediction = method.predict(train.media[:5])
        assert prediction.device == train.media.device


def test_network_requires_a_finite_validation_checkpoint() -> None:
    cfg = _neural_config()
    step = _ScriptedStep.Config()
    step.update(cfg.step)
    cfg.step = step
    method = cfg.make()
    train = _windows()
    invalid = Windows(
        media=train.media,
        label=torch.full_like(train.label, float("nan")),
    )
    with pytest.raises(
        ValueError,
        match=r"^No finite validation checkpoint was found\.$",
    ):
        method.fit(
            train,
            validation=invalid,
            synthetic=train,
            simulator=Oscillator.Config().make(),
        )
    with pytest.raises(RuntimeError, match=r"^Fit the network before predicting\.$"):
        method.predict(train.media)


def test_history_mask_is_applied_consistently_and_does_not_mutate_inputs() -> None:
    train = _windows()
    original = train.media.clone()
    cfg = HistoryAblation.Config()
    cfg.visible_steps = 1
    method = cfg.make()
    masked = method.mask(train.media)
    assert torch.count_nonzero(masked) == 0
    assert torch.equal(train.media, original)
    method.fit(
        train,
        validation=train,
        synthetic=train,
        simulator=Oscillator.Config().make(),
    )
    prediction = method.predict(train.media)
    torch.testing.assert_close(
        prediction,
        torch.zeros_like(prediction),
        atol=1e-8,
        rtol=0,
    )
    with mock.patch.object(
        method.method,
        "predict",
        wraps=method.method.predict,
    ) as predict:
        method.predict(train.media)
    received = cast(Tensor, predict.call_args.args[0])
    assert torch.equal(received, masked)
    cfg.visible_steps = train.media.shape[1] + 1
    assert torch.equal(cfg.make().mask(train.media), train.media)
    cfg.visible_steps = 0
    with pytest.raises(ValueError, match=r"^The visible history must be positive\.$"):
        cfg.make()


def test_history_ablation_fits_its_method_on_every_masked_history() -> None:
    train = _windows()
    validation = Windows(media=train.media + 1, label=train.label + 2)
    synthetic = Windows(media=train.media - 1, label=train.label - 2)
    counts: FitReport = {"updates": 7, "best_update": 5, "pretrain_updates": 3}

    class Recorder:
        class Config(Fig["Recorder"]):
            pass

        def __init__(self, config: Config) -> None:
            del config
            self.fitted: list[tuple[Windows, Windows, Windows, Oscillator]] = []

        def fit(
            self,
            train: Windows,
            *,
            validation: Windows,
            synthetic: Windows,
            simulator: Oscillator,
        ) -> FitReport:
            self.fitted.append((train, validation, synthetic, simulator))
            return counts

        def predict(self, media: Tensor) -> Tensor:
            return media

    cfg = HistoryAblation.Config()
    cfg.visible_steps = 2
    cfg.method = Recorder.Config()
    method = cfg.make()
    simulator = Oscillator.Config().make()
    report = method.fit(
        train,
        validation=validation,
        synthetic=synthetic,
        simulator=simulator,
    )
    assert report is counts
    assert isinstance(method.method, Recorder)
    ((*received, passed),) = method.method.fitted
    for got, given in zip(received, (train, validation, synthetic), strict=True):
        assert torch.equal(got.media, method.mask(given.media))
        assert got.label is given.label
    assert passed is simulator


def test_history_ablation_forwards_study_geometry_to_a_wrapped_network() -> None:
    cfg = ForecastStudy.Config()
    cfg.data.seq_len, cfg.data.pred_len = 5, 3
    cfg.method = HistoryAblation.Config(method=NeuralForecast.Config())
    wrapper = cfg.copy_tree().finalize().method
    assert isinstance(wrapper, HistoryAblation.Config)
    assert isinstance(wrapper.method, NeuralForecast.Config)
    assert (wrapper.method.seq_len, wrapper.method.pred_len) == (5, 3)
    kernel = HistoryAblation.Config(seq_len=5, pred_len=3).finalize()
    assert kernel.method == KernelCorrection.Config()


def test_network_batches_pass_through_the_step_preprocessor() -> None:
    method = _neural_config().make()
    train = _windows()
    with mock.patch.object(
        method.step,
        "preprocess_batch",
        wraps=method.step.preprocess_batch,
    ) as preprocess:
        method.fit(
            train,
            validation=train,
            synthetic=train,
            simulator=Oscillator.Config().make(),
        )
    assert preprocess.call_count == 6


def test_neural_config_is_fully_printable(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="exp014",
        config=exp014(),
    )


def test_two_block_config_is_fully_printable(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="exp029",
        config=exp029(),
    )


def test_bias_free_single_gate_has_only_a_quadratic_even_part() -> None:
    cfg = SwiGLU.Config(channels_in=4, channels_out=3, channels_hidden=5)
    cfg.init_weight_out = unit_fan_in_uniform
    block = cfg.make().double()
    bits = torch.arange(3, -1, -1)[None]
    signs = 1 - 2 * ((torch.arange(16)[:, None] >> bits) & 1)
    values = signs.double() * torch.tensor([0.2, 0.4, 0.7, 0.9])
    projected = block.up_proj(values)
    gate, up = projected.chunk(2, dim=-1)
    actual = block(values) + block(-values)
    expected = block.down_proj(gate * up)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    target = signs.prod(dim=-1).double()
    torch.testing.assert_close(
        block(values).T @ target,
        torch.zeros(3),
        atol=1e-12,
        rtol=0,
        check_dtype=False,
    )
    biased_cfg = cfg.copy_tree()
    biased_cfg.bias = True
    biased = biased_cfg.make().double()
    assert biased.up_proj.bias is not None
    with torch.no_grad():
        biased.up_proj.bias.fill_(0.3)
    assert (biased(values).T @ target).abs().max() > 1e-8


def test_composed_blocks_receive_gradients_and_inherit_geometry() -> None:
    cfg = _neural_config()
    cfg.step.model.block = Sequential.Config(
        elements=[
            SwiGLU.Config(
                channels_hidden=5,
                channels_out=7,
                init_weight_out=unit_fan_in_uniform,
            ),
            SwiGLU.Config(channels_hidden=4),
        ],
    )
    method = cfg.make()
    assert isinstance(method.step.model, HistoryNetwork)
    assert isinstance(method.step.model.block, Sequential)
    first = method.step.model.block[0]
    assert isinstance(first, SwiGLU)
    before = first.up_proj.weight.clone()
    train = _windows()
    report = method.fit(
        train,
        validation=train,
        synthetic=train,
        simulator=Oscillator.Config().make(),
    )
    assert report["updates"] == 3
    assert not torch.equal(first.up_proj.weight, before)
    assert method.predict(train.media).shape == train.label.shape


def test_scripted_updates_restore_an_earlier_checkpoint_and_use_training_stats() -> (
    None
):
    cfg = _neural_config()
    cfg.validation_every = 2
    step = _ScriptedStep.Config()
    step.update(cfg.step)
    cfg.step = step
    method = cfg.make()
    train = _windows()
    report = method.fit(
        train,
        validation=Windows(media=train.media * 3, label=train.label * 3),
        synthetic=train,
        simulator=Oscillator.Config().make(),
    )
    assert report["updates"] == 3
    assert report["best_update"] == method.step.global_step == 2
    assert all(
        torch.count_nonzero(value) == 0 for value in method.step.model.parameters()
    )
    assert isinstance(method.step, _ScriptedStep)
    mean, scale = train.channel_stats()
    generator = torch.Generator().manual_seed(cfg.sample_seed)
    for media, label in method.step.batches:
        indices = torch.randint(
            len(train.media),
            (cfg.batch_size,),
            generator=generator,
        )
        assert torch.equal(media, (train.media[indices] - mean) / scale)
        assert torch.equal(label, (train.label[indices] - mean) / scale)
    with pytest.raises(RuntimeError, match=r"^Build a fresh network for each run\.$"):
        method.fit(
            train,
            validation=train,
            synthetic=train,
            simulator=Oscillator.Config().make(),
        )


def test_the_final_update_is_validated_off_the_interval() -> None:
    cfg = _neural_config()
    cfg.validation_every = 2
    step = _ScriptedStep.Config()
    step.update(cfg.step)
    step.final_is_best = True
    cfg.step = step
    train = _windows()
    report = cfg.make().fit(
        train,
        validation=train,
        synthetic=train,
        simulator=Oscillator.Config().make(),
    )
    assert report["best_update"] == report["updates"] == 3


class _ScriptedStep(TrainStep):
    """Exercise checkpoint selection without an optimizer trajectory."""

    class Config(Makes["_ScriptedStep"], TrainStep.Config[HistoryNetwork.Config]):
        model: HistoryNetwork.Config = field(default_factory=HistoryNetwork.Config)
        """Small network whose weights are supplied by the test."""

        final_is_best: bool = False
        """Give the final update the zero weights instead of the large ones."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.batches: list[tuple[Tensor, Tensor]] = []
        self.final_is_best = config.final_is_best

    @override
    def train_step(self, **preprocessed_batch: object) -> TrainStepOutput:
        media, label = preprocessed_batch["media"], preprocessed_batch["label"]
        assert isinstance(media, Tensor)
        assert isinstance(label, Tensor)
        self.batches.append((media.clone(), label.clone()))
        self.timer_step.global_count += 1
        final = self.global_step == self.config.train_budget_steps
        value = 100.0 if final != self.final_is_best else 0.0
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.fill_(value)
        return self.train_loss(**preprocessed_batch)


def _windows() -> Windows:
    magnitudes = torch.tensor([[0.4, 0.3], [0.8, 0.5], [1.2, 0.7]])
    signs = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    factors = (magnitudes[:, None] * signs[None]).reshape(12, 2)
    media = torch.zeros(12, 3, 2)
    media[:, 0, 0], media[:, 1, 1] = factors.unbind(dim=-1)
    shape = torch.arange(1, 9).reshape(4, 2).float() / 10
    return Windows(media=media, label=factors.prod(dim=-1)[:, None, None] * shape)


def _neural_config() -> NeuralForecast.Config:
    cfg = NeuralForecast.Config()
    cfg.seq_len, cfg.pred_len = 3, 4
    cfg.updates = 3
    cfg.batch_size = 5
    cfg.validation_every = 1
    assert isinstance(cfg.step.model.block, SwiGLU.Config)
    cfg.step.model.block.channels_hidden = 4
    return cfg


def _finite_loss_nan_gradient(output: object, **kwargs: object) -> LossOutput:
    del kwargs
    assert isinstance(output, Tensor)
    return {
        "loss": torch.where(
            torch.ones_like(output, dtype=torch.bool),
            output.square(),
            output * float("nan"),
        ),
    }


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
