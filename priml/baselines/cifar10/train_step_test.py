"""Tests for the CIFAR-10 training step."""

from __future__ import annotations

from pathlib import Path
from pickle import UnpicklingError
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, Literal, cast, override
from unittest.mock import Mock

from configgle import InlineConfig, Makeable, PartialConfig
from torch import Tensor, nn, serialization

import pytest
import torch

from priml.baselines.cifar10.model import ConvBlock, ResNet, SpeedNet
from priml.baselines.cifar10.train_step import Cifar10TrainStep, _tta_logits
from priml.math.probability import weyl_randint, weyl_randn
from priml.math.schedules import cosine, polynomial
from priml.optimizers import CompositeOptimizer, Muon, learning_rate
from priml.optimizers.parameter_filter import complement, excluding
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.devices import DeviceOnly
from priml.timer import CheckpointableStepTimer
from priml.train.custom_types import OptimizerProtocol
from priml.train.grad_clip import GlobalNormClip
from priml.train.parallelism import NoParallel


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


_CWD: Final[Path] = Path(__file__).resolve().parent


def tiny_step(
    *,
    model_kind: Literal["resnet", "speednet"] = "resnet",
) -> Cifar10TrainStep.Config:
    """Return the smallest train-step config that still runs every branch."""
    config = Cifar10TrainStep.Config()
    if model_kind == "resnet":
        model = ResNet.Config(channels_in=3, channels_out=2)
        model.channels_hidden = (2, 3)
        model.blocks_per_stage = 1
        config.model = model
    else:
        speed = SpeedNet.Config(channels_in=3, channels_out=2)
        speed.channels_hidden = (2, 3, 4)
        block = speed.block = ConvBlock.Config()
        block.num_convs = 1
        config.model = speed
    config.total_train_steps = 4
    config.parallelism = NoParallel.Config(device="cpu")
    config.compile = None
    config.translate_pad = 1
    config.whiten_num_images = 4
    return config


def muon_optimizer() -> CompositeOptimizer.Config:
    """Return the split Muon/SGD optimizer recipe ``exp002`` injects."""
    on_muon = excluding(Muon.eligible_tensor, "head")
    split = CompositeOptimizer.Config()
    split.select = [complement(on_muon), on_muon]
    sgd = PartialConfig(torch.optim.SGD)
    sgd.lr = 0.67
    muon = Muon.Config()
    muon.lr = 0.24
    muon.ns_steps = 3
    split.optimizers = [sgd, muon]
    return split


def tiny_batch(*, size: int = 2, image: int = 4, seed: int = 0) -> dict[str, Tensor]:
    """Return a deterministic batch of noise images and labels."""
    return {
        "media": weyl_randn(size, 3, image, image, salt=seed),
        "label": weyl_randint(0, 2, (size,), salt=1),
    }


def test_train_step_returns_per_example_loss_and_logits() -> None:
    step = tiny_step().make()
    out = step.train_step(**tiny_batch())
    assert out["loss"].shape == (2,)
    assert out["model"].shape == (2, 2)


def test_train_step_advances_the_step_counters() -> None:
    step = tiny_step().make()
    for _ in range(3):
        step.train_step(**tiny_batch())
    assert step.global_step == 3
    assert step.local_step == 3


def test_train_step_updates_the_weights() -> None:
    step = tiny_step().make()
    before: Tensor = _head(step).weight.detach().clone()
    step.train_step(**tiny_batch())
    assert not torch.equal(before, _head(step).weight)


def test_loss_decreases_on_a_memorizable_batch() -> None:
    torch.manual_seed(0)
    config = tiny_step()
    config.total_train_steps = 4
    config.translate_pad = 0
    config.label_smoothing = 0.0
    step = config.make()
    batch = tiny_batch()
    losses = [float(step.train_step(**batch)["loss"].mean()) for _ in range(4)]
    assert losses[-1] < losses[0]


def test_muon_stack_splits_convolutions_from_the_rest() -> None:
    config = tiny_step()
    config.optimizer = muon_optimizer()
    step = config.make()
    assert isinstance(step.optimizer, CompositeOptimizer)
    sgd, muon = step.optimizer.optimizers
    assert isinstance(sgd, torch.optim.SGD)
    assert isinstance(muon, Muon)
    # Muon orthogonalizes a matrix-shaped update, which is meaningless for the
    # 1-D norm parameters; those and the head stay on SGD.
    assert {p.ndim for p in _group_parameters(muon.param_groups[0])} == {4}
    named = dict(_model(step).named_parameters())
    on_sgd = {id(p) for p in _group_parameters(sgd.param_groups[0])}
    assert id(named["head.weight"]) in on_sgd
    assert id(named["head.bias"]) in on_sgd


def test_every_parameter_lands_in_exactly_one_optimizer_group() -> None:
    config = tiny_step()
    config.optimizer = muon_optimizer()
    step = config.make()
    owned = [
        id(p) for group in step.optimizer.param_groups for p in _group_parameters(group)
    ]
    assert sorted(owned) == sorted(id(p) for p in _model(step).parameters())


def test_a_split_recipe_still_presents_one_optimizer() -> None:
    """The step holds one optimizer whatever the recipe does.

    That is the composite's purpose: a step written for a single optimizer
    drives a split recipe with no branch, and nothing downstream iterates.
    """
    config = tiny_step()
    config.optimizer = muon_optimizer()
    assert isinstance(config.make().optimizer, torch.optim.Optimizer)


def test_adamw_stack_is_a_single_optimizer() -> None:
    optimizer = tiny_step().make().optimizer
    assert isinstance(optimizer, CompositeOptimizer)
    assert [type(o) for o in optimizer.optimizers] == [torch.optim.AdamW]


def test_schedule_warms_up_then_decays() -> None:
    step = object.__new__(Cifar10TrainStep)
    step.config = Cifar10TrainStep.Config(total_train_steps=100, warmup_fraction=0.1)
    step.schedule = cosine
    step.timer_step = CheckpointableStepTimer()
    step.optimizer = cast(
        OptimizerProtocol,
        SimpleNamespace(param_groups=[{"initial_lr": 1.0, "lr": 1.0}]),
    )
    peak = 1.0

    rates: list[float] = []
    for global_step in (0, 9, 50, 99):
        step.timer_step.global_count = global_step
        step._apply_schedule()
        rates.append(learning_rate(step.optimizer))

    assert rates[0] < peak  # Warming up.
    assert rates[1] == pytest.approx(peak, rel=0.05)
    assert rates[-1] < rates[2] < rates[1]


def test_warmup_ramps_the_scheduled_rate_and_ends_at_it() -> None:
    config = tiny_step()
    config.warmup_fraction = 0.5
    config.schedule = PartialConfig(_constant_half)
    step = config.make()
    rates: list[float] = []
    for _ in range(3):
        step.train_step(**tiny_batch())
        rates.append(learning_rate(step.optimizer))
    peak = 0.5 * 1e-3
    assert rates == pytest.approx([peak / 2, peak, peak])


def test_the_injected_schedule_drives_the_learning_rate() -> None:
    def trace(schedule: PartialConfig[float]) -> list[float]:
        config = tiny_step()
        config.total_train_steps = 3
        config.warmup_fraction = 0.0
        config.schedule = schedule
        step = config.make()
        out: list[float] = []
        for _ in range(config.total_train_steps):
            step.train_step(**tiny_batch())
            out.append(learning_rate(step.optimizer))
        return out

    assert trace(PartialConfig(cosine)) != trace(PartialConfig(polynomial, power=1.2))


def test_an_arbitrary_callable_serves_as_a_schedule() -> None:
    """A schedule is injected, so it need not come from the library at all."""
    config = tiny_step()
    config.warmup_fraction = 0.0

    def constant_half(progress: float) -> float:
        del progress
        return 0.5

    config.schedule = PartialConfig(constant_half)
    step = config.make()
    step.train_step(**tiny_batch())
    group = cast(dict[str, float], step.optimizer.param_groups[0])
    assert group["lr"] == pytest.approx(0.5 * group["initial_lr"])


def test_whitening_is_fitted_from_the_first_batch_only() -> None:
    step = tiny_step(model_kind="speednet").make()
    assert not step._whitened
    step.train_step(**tiny_batch(image=32))
    assert step._whitened
    fitted: Tensor = _whitening_weight(step).detach().clone()
    step.train_step(**tiny_batch(image=32, seed=1))
    assert torch.equal(fitted, _whitening_weight(step))


@pytest.mark.parametrize("folder", [".", "caches/cifar10"], ids=["existing", "new"])
def test_whitening_weights_survive_a_cache_round_trip(
    tmp_path: Path,
    folder: str,
) -> None:
    config = tiny_step(model_kind="speednet")
    config.whiten_cache_path = tmp_path / folder / "whiten.pt"
    first = config.make()
    first.train_step(**tiny_batch(image=32))

    second = config.make()
    second.train_step(**tiny_batch(image=32, seed=7))
    assert torch.equal(_whitening_weight(first), _whitening_weight(second))


def test_whitening_weights_cached_on_a_gpu_load_on_the_steps_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tiny_step(model_kind="speednet")
    config.whiten_cache_path = tmp_path / "whiten.pt"
    step = config.make()
    weight = weyl_randn(*_whitening_weight(step).shape)
    monkeypatch.setattr(serialization, "location_tag", Mock(return_value="cuda:0"))
    torch.save(weight, config.whiten_cache_path)
    step.train_step(**tiny_batch(image=32))
    assert torch.equal(_whitening_weight(step), weight)


def test_a_whitening_cache_holding_code_is_refused(tmp_path: Path) -> None:
    config = tiny_step(model_kind="speednet")
    config.whiten_cache_path = tmp_path / "whiten.pt"
    torch.save(SimpleNamespace(weight=torch.ones(2)), config.whiten_cache_path)
    step = config.make()
    with pytest.raises(UnpicklingError):
        step.train_step(**tiny_batch(image=32))


def test_whitening_uses_the_injected_decomposition() -> None:
    def identity(centered: Tensor) -> tuple[Tensor, Tensor]:
        width = centered.shape[1]
        return torch.ones(width), torch.eye(width)

    config = tiny_step(model_kind="speednet")
    config.whiten_decompose = identity
    step = config.make()
    step.train_step(**tiny_batch(image=32))
    coordinates_read = _whitening_weight(step).flatten(1).count_nonzero(dim=1)
    assert coordinates_read.eq(1).all()


def test_augmentation_preserves_the_image_shape() -> None:
    step = tiny_step().make()
    batch = tiny_batch()
    assert step._augment(batch["media"]).shape == batch["media"].shape


def test_derandomized_flip_alternates_with_the_step() -> None:
    config = tiny_step()
    config.derandomized_flip = True
    config.translate_pad = 0
    step = config.make()
    media = tiny_batch()["media"]

    # Driven through the step timer, which is what ``global_step`` reads: the
    # counter is derived, so a test that could assign it would be pinning the
    # flip against a position training cannot actually reach.
    assert step.global_step == 0
    for position in range(4):
        step.timer_step.global_count = position
        expected = media.flip(-1) if position in (1, 3) else media
        assert torch.equal(step._augment(media), expected)


def test_cutout_zeroes_part_of_the_image() -> None:
    torch.manual_seed(0)
    config = tiny_step()
    config.cutout_size = 4
    config.translate_pad = 0
    step = config.make()
    media = tiny_batch()["media"]
    assert (step._augment(media) == 0).any()


def test_tta_averages_exact_crops_and_mirrors() -> None:
    class SpatialValues(nn.Module):
        @override
        def forward(self, media: Tensor) -> Tensor:
            return media.flatten(1)

    # _tta_logits uses the image width for both spatial crop axes.
    media = torch.arange(2 * 3 * 5 * 5, dtype=torch.float32).reshape(2, 3, 5, 5)
    size = media.shape[-1]
    padded = torch.nn.functional.pad(media, (1, 1, 1, 1), "reflect")
    views = (
        media,
        padded[..., 0:size, 0:size],
        padded[..., 2 : size + 2, 2 : size + 2],
    )

    actual = _tta_logits(SpatialValues(), media)
    expected = torch.stack(
        [(view + view.flip(-1)).flatten(1) / 2 for view in views],
    ).mean(dim=0)

    assert torch.equal(actual, expected)


def test_tta_crops_use_width_on_both_axes_for_rectangular_images() -> None:
    class SpatialSum(nn.Module):
        @override
        def forward(self, media: Tensor) -> Tensor:
            return media.sum(dim=(-2, -1))

    media = torch.arange(2 * 3 * 6 * 4, dtype=torch.float32).reshape(2, 3, 6, 4)
    size = media.shape[-1]
    padded = torch.nn.functional.pad(media, (1, 1, 1, 1), "reflect")
    views = (
        media,
        padded[..., 0:size, 0:size],
        padded[..., 2 : size + 2, 2 : size + 2],
    )
    expected = torch.stack(
        [(view + view.flip(-1)).sum(dim=(-2, -1)) / 2 for view in views],
    ).mean(dim=0)

    assert torch.equal(_tta_logits(SpatialSum(), media), expected)


def test_tta_matches_the_plain_forward_for_a_shift_invariant_model() -> None:
    config = tiny_step()
    config.use_tta = True
    step = config.make()
    constant = _ConstantModel()
    step._model = constant
    media = tiny_batch()["media"]
    actual = step.call_eval(media=media)
    expected = constant(media)
    assert isinstance(actual, Tensor)
    assert torch.allclose(actual, expected)


def test_gradient_clipping_shrinks_the_gradients() -> None:
    """Clipping caps the gradient norm the optimizer sees.

    Asserted on the gradients, not on the weight delta: AdamW normalizes by
    the second moment, so its first update has magnitude ~lr whatever the
    gradient scale, and a weight-space check would pass with clipping removed.
    """

    def grad_norm(max_norm: float | None) -> float:
        torch.manual_seed(0)
        config = tiny_step()
        if max_norm is not None:
            clip = config.clip = GlobalNormClip.Config()
            clip.max_norm = max_norm
        step = config.make()
        batch = tiny_batch()
        # Reproduce the step's forward and clip, stopping before the optimizer
        # consumes (and zeroes) the gradients.
        media = step._augment(batch["media"])
        loss = step._loss(_model(step)(media), batch["label"])
        loss.sum().backward()
        if step.clip is not None:
            step.clip(_model(step).parameters())
        return float(
            torch.cat(
                [
                    p.grad.flatten()
                    for p in _model(step).parameters()
                    if p.grad is not None
                ],
            ).norm(),
        )

    assert grad_norm(1e-4) == pytest.approx(1e-4, rel=1e-3)
    assert grad_norm(None) > 1e-3


def test_train_step_clips_the_model_parameters_once() -> None:
    seen: list[list[Tensor]] = []

    def recording_clip(parameters: Iterable[Tensor]) -> Tensor:
        seen.append(list(parameters))
        return torch.tensor(0.0)

    config = tiny_step()
    config.clip = InlineConfig(lambda: recording_clip)
    step = config.make()

    step.train_step(**tiny_batch())

    assert seen == [list(_model(step).parameters())]


def test_call_eval_rejects_positional_arguments() -> None:
    step = tiny_step().make()
    with pytest.raises(ValueError, match=r"^call_eval takes keyword batches only\.$"):
        step.call_eval(tiny_batch()["media"])


def test_train_loss_scores_without_backward() -> None:
    step = tiny_step().make()
    before: Tensor = _head(step).weight.detach().clone()
    out = step.train_loss(**tiny_batch())
    assert out["loss"].shape == (2,)
    assert torch.equal(before, _head(step).weight)
    assert step.global_step == 0


def test_autocast_runs_the_forward_in_the_configured_dtype() -> None:
    config = tiny_step()
    config.dtype_autocast = torch.bfloat16
    step = config.make()
    # Evaluated, not trained: this CPU's oneDNN has no bf16 backward, and the
    # autocast context is what is under test, not the backward kernel.
    output = step.call_eval(**tiny_batch())
    assert isinstance(output, Tensor)
    assert output.dtype == torch.bfloat16


def test_full_precision_is_the_default() -> None:
    step = tiny_step().make()
    output = step.call_eval(**tiny_batch())
    assert isinstance(output, Tensor)
    assert output.dtype == torch.float32


def test_gradient_clipping_is_skipped_when_disabled() -> None:
    # The default is empty, so no clip and no norm runs at all; a filled default
    # would silently rescale every baseline's updates or add a reduction.
    assert tiny_step().clip is None


def test_eval_loss_does_not_train() -> None:
    step = tiny_step().make()
    before: Tensor = _head(step).weight.detach().clone()
    step.eval_loss(**tiny_batch())
    assert torch.equal(before, _head(step).weight)
    assert step.global_step == 0


def test_state_dict_round_trip_restores_weights_and_progress() -> None:
    step = tiny_step().make()
    for _ in range(2):
        step.train_step(**tiny_batch())
    saved = step.state_dict()

    restored = tiny_step().make()
    restored.load_state_dict(saved)
    assert restored.global_step == 2
    for a, b in zip(
        _model(step).state_dict().values(),
        _model(restored).state_dict().values(),
        strict=True,
    ):
        assert torch.equal(a, b)


def test_resume_continues_the_same_trajectory() -> None:
    """A resumed run matches an uninterrupted one, given the loop's RNG state.

    Augmentation draws from the global generator, so reproducing a trajectory
    needs both the step's state dict and that generator. The step deliberately
    checkpoints only its own state: ``TrainLoop`` owns the RNG and restores it
    alongside, and duplicating it here would let the two disagree.
    """
    batches = [tiny_batch(seed=i) for i in range(4)]

    torch.manual_seed(0)
    reference = tiny_step().make()
    for batch in batches:
        reference.train_step(**batch)

    torch.manual_seed(0)
    interrupted = tiny_step().make()
    for batch in batches[:2]:
        interrupted.train_step(**batch)
    rng_state = torch.get_rng_state()

    resumed = tiny_step().make()
    resumed.load_state_dict(interrupted.state_dict())
    torch.set_rng_state(rng_state)
    for batch in batches[2:]:
        resumed.train_step(**batch)

    assert torch.equal(_head(reference).weight, _head(resumed).weight)


def test_rejects_nonpositive_horizon() -> None:
    config = tiny_step()
    config.total_train_steps = 0
    with pytest.raises(ValueError, match="total_train_steps must be positive"):
        config.make()


def test_a_one_step_horizon_is_accepted() -> None:
    config = tiny_step()
    config.total_train_steps = 1
    assert config.make().config.total_train_steps == 1


@pytest.mark.parametrize(("device", "channels_last"), [("cpu", True), ("mps", False)])
def test_convolutions_go_channels_last_except_on_mps(
    device: str,
    channels_last: bool,
) -> None:
    config = tiny_step()
    config.parallelism = DeviceOnly.Config(device=device)
    step = config.make()
    kernels = [
        p
        for p in _model(step).parameters()
        if p.ndim == 4 and p.shape[1] > 1 and p.shape[2] > 1
    ]
    assert kernels
    assert all(
        p.is_contiguous(memory_format=torch.channels_last) == channels_last
        for p in kernels
    )


def test_rejects_out_of_range_warmup() -> None:
    config = tiny_step()
    config.warmup_fraction = 1.0
    with pytest.raises(ValueError, match="warmup_fraction"):
        config.make()


def test_adamw_train_steps_bfb(regenerate_b4b: bool) -> None:
    _assert_train_bfb(
        testdata_name="adamw_three_steps",
        optimizer=None,
        regenerate=regenerate_b4b,
    )


def test_muon_train_steps_bfb(regenerate_b4b: bool) -> None:
    _assert_train_bfb(
        testdata_name="muon_three_steps",
        optimizer=muon_optimizer(),
        regenerate=regenerate_b4b,
    )


# Wrapping a train step rather than a forward is what makes the golden cover the recipe:
# the loss, the augmentation draws, the schedule, and the optimizer arithmetic all reach
# the post-run state the harness compares.
def _assert_train_bfb(
    *,
    testdata_name: str,
    optimizer: Makeable[Callable[..., torch.optim.Optimizer]] | None,
    regenerate: bool,
) -> None:
    """Pin three optimizer steps: loss, logits, and every resulting weight."""

    def build() -> nn.Module:
        config = tiny_step()
        if optimizer is not None:
            config.optimizer = optimizer
        return _TrainStepModule(config)

    assert_bfb_against_golden(
        regenerate=regenerate,
        golden_dir=_CWD / "testdata",
        golden_name=testdata_name,
        build_module=build,
        build_input=tiny_batch,
        seed=42,
    )


class _TrainStepModule(nn.Module):
    """Adapts a train step to the module interface the golden harness drives.

    The harness randomizes parameters and compares ``state_dict`` before and
    after, so the step's model must BE this module's parameters -- hence the
    delegating ``state_dict``.
    """

    def __init__(self, config: Cifar10TrainStep.Config) -> None:
        super().__init__()
        self.step = config.make()
        self.inner = _model(self.step)

    @override
    def forward(self, media: Tensor, label: Tensor) -> Tensor:
        losses = [
            self.step.train_step(media=media, label=label)["loss"] for _ in range(3)
        ]
        return torch.stack(losses)


def _constant_half(progress: float) -> float:
    del progress
    return 0.5


def _model(step: Cifar10TrainStep) -> ResNet | SpeedNet:
    """Return the concrete model hidden behind the train-step protocol."""
    model = step.model
    assert isinstance(model, (ResNet, SpeedNet))
    return model


class _ConstantModel(nn.Module):
    """Returns the same logits for any input, so averaging views is a no-op."""

    @override
    def forward(self, media: Tensor) -> Tensor:
        return torch.ones(len(media), 2)

    @override
    def eval(self) -> _ConstantModel:
        return self


def _head(step: Cifar10TrainStep) -> nn.Linear:
    model = _model(step)
    assert isinstance(model, ResNet)
    head = model.head
    assert isinstance(head, nn.Linear)
    return head


def _whitening_weight(step: Cifar10TrainStep) -> Tensor:
    model = _model(step)
    assert isinstance(model, SpeedNet)
    return model.whiten.weight


def _group_parameters(group: dict[str, object]) -> list[nn.Parameter]:
    raw = group["params"]
    assert isinstance(raw, list)
    parameters: list[nn.Parameter] = []
    for parameter in cast(list[object], raw):
        assert isinstance(parameter, nn.Parameter)
        parameters.append(parameter)
    return parameters


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
