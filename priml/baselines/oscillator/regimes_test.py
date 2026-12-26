"""Check paired regimes, observed information, and reference continuation."""

from dataclasses import replace

import math

import pytest
import torch

from priml.baselines.oscillator.regimes import (
    DynamicsDomain,
    ObservedChange,
    ObservedWindows,
    PositionObservation,
    RegimeData,
    RegimeDynamics,
    StateObservation,
)


def test_observations_declare_the_channels_they_expose() -> None:
    states = torch.zeros(3, 7, 2)
    for config in (StateObservation.Config(), PositionObservation.Config()):
        observation = config.make()
        assert observation.channels == config.channels == observation(states).shape[-1]


def test_initial_states_fill_their_declared_ranges() -> None:
    cfg = RegimeData.Config(seq_len=7, pred_len=1, amplitude=(0.5, 1.5), velocity=0.25)
    states = cfg.make().sample(count=256, seed=17).states
    position, velocity = states[:, 0].unbind(1)
    for value, low, high in ((position.abs(), 0.5, 1.5), (velocity, -0.25, 0.25)):
        margin = 0.05 * (high - low)
        assert low <= float(value.min()) < low + margin
        assert high - margin < float(value.max()) <= high
    assert 0.4 < float((position > 0).double().mean()) < 0.6


def test_an_episode_s_quantities_are_drawn_independently() -> None:
    cfg = RegimeData.Config(seq_len=16, pred_len=1)
    cfg.schedule = ObservedChange.Config(recent_steps=(5, 14))
    episode = cfg.make().sample(count=512, seed=17)
    position, velocity = episode.states[:, 0].unbind(1)
    quantities = (position.abs(), position.sign(), velocity, episode.change_at)
    correlations = torch.corrcoef(torch.stack(quantities)) - torch.eye(4)
    assert float(correlations.abs().max()) < 0.25


def test_a_seed_always_names_the_same_episode() -> None:
    cfg = RegimeData.Config(seq_len=16, pred_len=1)
    cfg.schedule = ObservedChange.Config(recent_steps=(5, 14))
    episode = cfg.make().sample(count=1, seed=18)
    assert episode.change_at.tolist() == [2]
    for actual, expected in (
        (episode.states[:, 0], [-0.5114601671, -0.2286687614]),
        (episode.before, [1.949676091, 0.0921286145, 0.2254938825]),
        (episode.after, [1.113162214, 0.143330646, 0.1674751315]),
    ):
        torch.testing.assert_close(
            actual,
            torch.tensor([expected], dtype=torch.float64),
        )


def test_generator_accepts_its_smallest_geometry_and_every_valid_seed() -> None:
    cfg = RegimeData.Config(seq_len=7, pred_len=1, amplitude=(0.0, 0.5), velocity=0.0)
    data = cfg.make()
    for seed in (0, 2**32 - 1):
        episode = data.sample(count=1, seed=seed)
        assert episode.states.shape == (1, 8, 2)
        assert episode.states[0, 0, 1] == 0
        assert episode.change_at.dtype == torch.long


def test_a_change_leaves_every_declared_count_of_recent_states() -> None:
    schedule = ObservedChange.Config(recent_steps=(5, 7)).make()
    draws = torch.tensor([0.0, 0.3, 0.4, 0.6, 0.7, 0.999])
    recent = 19 - schedule(draws, seq_len=19)
    assert recent.tolist() == [5, 5, 6, 6, 7, 7]
    fixed = ObservedChange.Config(recent_steps=(5, 5)).make()
    assert fixed(draws, seq_len=6).tolist() == [6 - 5] * 6


def test_domains_map_draws_in_their_own_precision() -> None:
    domain = DynamicsDomain.Config(
        stiffness=(1.0, 3.0),
        damping=(0.0, 0.5),
        cubic=(0.25, 0.25),
    ).make()
    draws = torch.tensor([[0.25, 0.5, 0.75], [1.0, 0.0, 0.5]])
    coefficients = domain(draws)
    assert coefficients.dtype == torch.float32
    assert coefficients.tolist() == [[1.5, 0.25, 0.25], [3.0, 0.0, 0.25]]


def test_position_mask_preserves_motion_without_hidden_storage() -> None:
    full = RegimeData.Config(seq_len=11, pred_len=5)
    masked = full.copy_tree()
    masked.observation = PositionObservation.Config()
    before = torch.get_rng_state().clone()
    state = full.make().sample(count=3, seed=17)
    position = masked.make().sample(count=3, seed=17)
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(position.states, state.states)
    assert torch.equal(position.windows.media, state.windows.media[..., :1])
    assert torch.equal(position.windows.label, state.windows.label[..., :1])
    assert position.windows.media.untyped_storage().nbytes() == 3 * 11 * 8
    assert position.windows.label.untyped_storage().nbytes() == 3 * 5 * 8
    saved = position.states.clone()
    position.windows.media.fill_(123)
    position.windows.label.fill_(-123)
    assert torch.equal(saved, position.states)


def test_episode_count_is_nested_and_independent_streams_are_distinct() -> None:
    data = RegimeData.Config(seq_len=11, pred_len=5).make()
    small = data.sample(count=3, seed=17)
    large = data.sample(count=7, seed=17)
    other = data.sample(count=3, seed=18)
    assert torch.equal(small.states, large.states[:3])
    assert torch.equal(small.after, large.after[:3])
    assert not torch.equal(small.states, other.states)
    assert not torch.equal(small.before, small.after)
    assert small.after.unique(dim=0).shape[0] == 3


@pytest.mark.parametrize("position_only", [False, True])
def test_observed_change_leaves_evidence_and_no_unannounced_future_switch(
    position_only: bool,
) -> None:
    cfg = RegimeData.Config(seq_len=19, pred_len=5)
    cfg.schedule = ObservedChange.Config(recent_steps=(7, 11))
    if position_only:
        cfg.observation = PositionObservation.Config()
    data = cfg.make()
    episode = data.sample(count=3, seed=19)
    recent = cfg.seq_len - episode.change_at
    assert ((recent >= 7) & (recent <= 11)).all()
    assert (episode.change_at > 0).all()
    for index in range(1, cfg.seq_len + cfg.pred_len):
        coefficients = torch.where(
            (index >= episode.change_at)[:, None],
            episode.after,
            episode.before,
        )
        assert torch.equal(
            episode.states[:, index],
            data.dynamics.advance(episode.states[:, index - 1], coefficients),
        )
    oracle = data.dynamics.forecast(
        episode.states[:, cfg.seq_len - 1],
        coefficients=episode.after,
        steps=cfg.pred_len,
    )
    assert torch.equal(oracle, episode.states[:, cfg.seq_len :])


def test_stationary_control_matches_future_coefficients_and_initial_states() -> None:
    cfg = RegimeData.Config(seq_len=19, pred_len=5)
    stationary = cfg.make().sample(count=3, seed=23)
    cfg.schedule = ObservedChange.Config(recent_steps=(7, 11))
    changed = cfg.make().sample(count=3, seed=23)
    assert torch.equal(stationary.after, changed.after)
    assert torch.equal(stationary.states[:, 0], changed.states[:, 0])
    assert not stationary.change_at.any()
    assert not torch.equal(stationary.states[:, 1:], changed.states[:, 1:])


def test_domain_changes_only_future_draw_mapping() -> None:
    data = RegimeData.Config(seq_len=11, pred_len=5).make()
    ordinary = data.sample(count=3, seed=29)
    domain = DynamicsDomain.Config(stiffness=(2.2, 3.2))
    shifted = data.sample(count=3, seed=29, domain=domain)
    assert torch.equal(ordinary.before, shifted.before)
    assert torch.equal(ordinary.states[:, 0], shifted.states[:, 0])
    assert torch.equal(ordinary.after[:, 1:], shifted.after[:, 1:])
    assert ((shifted.after[:, 0] >= 2.2) & (shifted.after[:, 0] <= 3.2)).all()


def test_integrator_matches_explicit_batched_update_and_refines() -> None:
    cfg = RegimeDynamics.Config(substeps=1)
    # Each physical state has exactly two coordinates and three coefficients.
    state = torch.tensor([[0.2, -0.1], [0.4, 0.3]], dtype=torch.float64)
    coefficients = torch.tensor([[1.1, 0.2, 0.4], [0.9, 0.1, 0.3]])
    position, velocity = state.unbind(-1)
    k, c, b = coefficients.unbind(-1)
    velocity = velocity + cfg.step_size * (
        -k * position - c * velocity - b * position**3
    )
    expected = torch.stack((position + cfg.step_size * velocity, velocity), -1)
    assert torch.equal(cfg.make().advance(state, coefficients), expected)
    forecasts: list[torch.Tensor] = []
    for substeps in (2, 8, 32):
        cfg.substeps = substeps
        forecasts.append(cfg.make().forecast(state, coefficients=coefficients, steps=7))
    assert (forecasts[1] - forecasts[2]).abs().max() < (
        forecasts[0] - forecasts[2]
    ).abs().max()
    with pytest.raises(ValueError, match="positive"):
        cfg.make().forecast(state, coefficients=coefficients, steps=0)


def test_each_substep_advances_its_share_of_the_interval() -> None:
    state = torch.tensor([[0.2, -0.1], [0.4, 0.3], [-0.7, 0.0]], dtype=torch.float64)
    coefficients = torch.tensor([[1.0, 0.25, 0.5], [0.5, 0.125, 0.25], [2.0, 0.0, 0.0]])
    whole = RegimeDynamics.Config(step_size=0.5, substeps=4).make()
    share = RegimeDynamics.Config(step_size=0.125, substeps=1).make()
    stepped = state
    for _ in range(4):
        stepped = share.advance(stepped, coefficients)
    assert torch.equal(whole.advance(state, coefficients), stepped)
    one = whole.forecast(state, coefficients=coefficients, steps=1)
    assert torch.equal(one, stepped[:, None])


def test_a_lone_episode_advances_as_it_does_in_a_batch() -> None:
    state = torch.tensor([[0.2, -0.1], [0.4, 0.3], [-0.7, 0.0]])
    coefficients = torch.tensor([[1.0, 0.25, 0.5], [0.5, 0.125, 0.25], [2.0, 0.0, 0.0]])
    dynamics = RegimeDynamics.Config().make()
    batch = dynamics.advance(state, coefficients)
    assert torch.equal(dynamics.advance(state[1], coefficients[1]), batch[1])


def test_training_scales_include_only_the_supplied_windows() -> None:
    media = torch.arange(3 * 7 * 2).reshape(3, 7, 2).double()
    label = torch.arange(3 * 5 * 2).reshape(3, 5, 2).double() + 2
    windows = ObservedWindows(media=media, label=label)
    mean, scale = windows.channel_stats()
    values = torch.cat((media, label), 1)
    assert torch.equal(mean, values.mean((0, 1), keepdim=True))
    assert torch.equal(scale, values.std((0, 1), correction=0, keepdim=True))
    zero = ObservedWindows(media=torch.zeros_like(media), label=torch.zeros_like(label))
    assert (zero.channel_stats()[1] == 1e-6).all()


@pytest.mark.parametrize(
    "which",
    [
        "shape",
        "label_shape",
        "empty",
        "empty_media",
        "channel",
        "batch",
        "integer",
        "integer_label",
        "nan_media",
        "nan",
        "inf",
    ],
)
def test_observed_windows_reject_invalid_cells_and_geometry(which: str) -> None:
    media = torch.zeros(3, 7, 2)
    label = torch.zeros(3, 5, 2)
    if which == "shape":
        media = media[0]
    elif which == "label_shape":
        label = label[:, 0]
    elif which == "empty":
        label = label[:, :0]
    elif which == "empty_media":
        media = media[:, :0]
    elif which == "channel":
        label = label[..., :1]
    elif which == "batch":
        label = label[:2]
    elif which == "integer":
        media = media.long()
    elif which == "integer_label":
        label = label.long()
    elif which == "nan_media":
        media[0, 0, 0] = math.nan
    else:
        label[0, 0, 0] = float(which)
    with pytest.raises(ValueError, match="finite paired"):
        ObservedWindows(media=media, label=label)


@pytest.mark.parametrize("field", ["stiffness", "damping", "cubic"])
@pytest.mark.parametrize(
    "bounds",
    [(-0.1, 1.0), (2.0, 1.0), (0.5, math.inf), (math.nan, 1.0)],
)
def test_domains_reject_invalid_ranges(field: str, bounds: tuple[float, float]) -> None:
    cfg = DynamicsDomain.Config()
    setattr(cfg, field, bounds)
    with pytest.raises(ValueError, match=rf"^The {field} range "):
        cfg.make()


def test_domains_accept_a_single_point_range() -> None:
    domain = DynamicsDomain.Config(damping=(0.2, 0.2), cubic=(0.0, 0.0)).make()
    draws = torch.tensor([[0.0, 0.5, 1.0], [1.0, 0.25, 0.0]], dtype=torch.float64)
    assert domain(draws)[:, 1:].tolist() == [[0.2, 0.0], [0.2, 0.0]]


def test_zero_stiffness_and_invalid_schedule_are_rejected() -> None:
    with pytest.raises(ValueError, match=r"^The stiffness range is not physical"):
        DynamicsDomain.Config(stiffness=(0, 1)).make()
    for recent in ((4, 7), (8, 7)):
        with pytest.raises(ValueError, match="at least five"):
            ObservedChange.Config(recent_steps=recent).make()
    with pytest.raises(ValueError, match="earlier regime"):
        ObservedChange.Config(recent_steps=(7, 11)).make()(torch.zeros(3), seq_len=11)


@pytest.mark.parametrize(("count", "seed"), [(0, 1), (3, -1), (3, 2**32)])
def test_sampling_rejects_invalid_streams(count: int, seed: int) -> None:
    with pytest.raises(ValueError, match="count and random seed"):
        RegimeData.Config().make().sample(count=count, seed=seed)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seq_len", 6),
        ("pred_len", 0),
        ("velocity", -1.0),
        ("velocity", math.inf),
        ("amplitude", (1.0, 0.5)),
        ("amplitude", (1.0, 1.0)),
        ("amplitude", (-1.0, 1.0)),
    ],
)
def test_generator_rejects_invalid_geometry_and_bounds(
    field: str,
    value: object,
) -> None:
    cfg = RegimeData.Config()
    setattr(cfg, field, value)
    with pytest.raises(ValueError, match="geometry"):
        cfg.make()


@pytest.mark.parametrize(("step_size", "substeps"), [(0.0, 2), (math.inf, 2), (0.1, 0)])
def test_integrator_rejects_invalid_time_geometry(
    step_size: float,
    substeps: int,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        RegimeDynamics.Config(step_size=step_size, substeps=substeps).make()


def test_dataclass_replacement_still_validates_windows() -> None:
    windows = ObservedWindows(media=torch.zeros(3, 7, 2), label=torch.zeros(3, 5, 2))
    with pytest.raises(ValueError, match="finite paired"):
        replace(windows, label=torch.full_like(windows.label, math.nan))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
