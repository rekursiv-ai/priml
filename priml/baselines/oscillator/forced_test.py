"""Check the driven generator, its glitchy sensor, schedule, and shooting reference."""

from typing import override

import math

from torch import Tensor

import pytest
import torch

from priml.baselines.oscillator.chained import ChainedDynamics
from priml.baselines.oscillator.forced import (
    COEFFICIENTS,
    OBSERVED_TERMS,
    ForcedData,
    ForcedDomain,
    ForcedDynamics,
    ForcedShooting,
    GlitchySensor,
)
from priml.baselines.oscillator.hidden import HiddenDynamics
from priml.baselines.oscillator.regimes import ObservedWindows


def small(**changes: object) -> ForcedData.Config:
    cfg = ForcedData.Config(
        seq_len=96,
        pred_len=8,
        recent_steps=(16, 24),
        segment_steps=(16, 24),
    )
    # Two substeps, not the default eight: integration accuracy is no subject here, and
    # two still accumulate a sample's substeps.
    cfg.dynamics.substeps = 2
    for key, value in changes.items():
        setattr(cfg, key, value)
    return cfg


def test_domain_bounds_keep_double_precision() -> None:
    assert ForcedDomain.bounds(ForcedDomain.Config()).dtype == torch.float64


def test_pool_is_nested_and_streams_are_distinct() -> None:
    data = small().make()
    before = torch.get_rng_state().clone()
    pool = data.sample(count=3, seed=17)
    larger = data.sample(count=9, seed=17)
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(pool.states, larger.states[:3])
    assert torch.equal(pool.windows.media, larger.windows.media[:3])
    assert not torch.equal(pool.states, data.sample(count=3, seed=18).states)


def test_initial_states_fill_their_declared_ranges() -> None:
    cfg = small(amplitude=(0.5, 1.5), velocity=0.25, partner=2.0)
    cfg.seq_len, cfg.pred_len, cfg.changes = 25, 1, (1.0,)
    states = cfg.make().sample(count=256, seed=17).states
    x1, v1, x2, v2, phase = states[:, 0].unbind(1)
    for value, low, high in (
        (x1.abs(), 0.5, 1.5),
        (v1, -0.25, 0.25),
        (x2, -2.0, 2.0),
        (v2, -0.25, 0.25),
        (phase, 0.0, 2 * math.pi),
    ):
        margin = 0.05 * (high - low)
        assert low <= float(value.min()) < low + margin
        assert high - margin < float(value.max()) <= high
    assert 0.4 < float((x1 > 0).double().mean()) < 0.6


@pytest.mark.parametrize("changes", [(0.0, 1.0), (0.5, 0.5)])
def test_an_episode_s_quantities_are_drawn_independently(
    changes: tuple[float, float],
) -> None:
    cfg = ForcedData.Config(seq_len=16, pred_len=1, changes=changes)
    cfg.recent_steps, cfg.segment_steps, cfg.dynamics.substeps = (5, 15), (1, 1), 1
    cfg.observation = GlitchySensor.Config(noise=(0, 1), spike_rate=0, quantum=0)
    episode = cfg.make().sample(count=512, seed=17)
    x1, *hidden = episode.states[:, 0].unbind(1)
    noise = episode.windows.media[..., 0] - episode.states[:, :16, 0]
    quantities = (x1.abs(), x1.sign(), *hidden, episode.change_at, noise.std(1))
    correlations = torch.corrcoef(torch.stack(quantities)) - torch.eye(8)
    assert float(correlations.abs().max()) < 0.25


def test_a_seed_always_names_the_same_twice_changed_episode() -> None:
    cfg = ForcedData.Config(seq_len=16, pred_len=1, changes=(0.2, 0.3, 0.5))
    cfg.recent_steps, cfg.segment_steps = (5, 9), (1, 4)
    episode = cfg.make().sample(count=1, seed=19)
    assert episode.change_at.tolist() == [11]
    start = [-0.4260736888, -0.3623924891, -0.7534777082, -0.1347053652, 5.22278517]
    end = [-0.589406511, -0.141322706, -0.5711159069, 0.5428684363, 5.971804939]
    before = [-0.4795487594, 0.05067965754, 0.6490132071, 0.04552622469, 0, 0]
    after = [-0.9084490615, 0.08906425369, 0.7602131335, 0.0439020477, 0, 0]
    hidden = [0.1428032256, 1.181709011, 0.07721892159, 0.39215405, 0.9362747111]
    for actual, expected in (
        (episode.states[:, 0], start),
        (episode.states[:, -1], end),
        (episode.before, [*before, *hidden]),
        (episode.after, [*after, *hidden]),
    ):
        torch.testing.assert_close(
            actual,
            torch.tensor([expected], dtype=torch.float64),
        )


def test_each_state_follows_the_regime_in_force() -> None:
    cfg = ForcedData.Config(seq_len=24, pred_len=2, changes=(0.0, 0.0, 1.0))
    cfg.recent_steps, cfg.segment_steps = (6, 8), (3, 5)
    cfg.dynamics.substeps = 1
    data = cfg.make()
    episode = data.sample(count=40, seed=17)
    assert set(episode.change_at.tolist()) == {24 - 8, 24 - 7, 24 - 6}
    previous, states = episode.states[:, :-1], episode.states[:, 1:]
    before, after = (
        (data.dynamics.advance(previous, regime[:, None]) == states).all(-1)
        for regime in (episode.before, episode.after)
    )
    index = torch.arange(1, 26)
    last_segment = before.sum(1)
    assert set(last_segment.tolist()) == {3, 4, 5}
    earlier = index >= (episode.change_at - last_segment)[:, None]
    assert torch.equal(after, index >= episode.change_at[:, None])
    assert torch.equal(before, earlier & ~after)


def test_episodes_draw_their_noise_from_the_declared_range() -> None:
    cfg = small()
    cfg.observation = GlitchySensor.Config(noise=(0.2, 1.0), spike_rate=0, quantum=0)
    episode = cfg.make().sample(count=40, seed=17)
    noise = episode.windows.media[..., 0] - episode.states[:, :96, 0]
    assert abs(float(noise.mean())) < 0.05
    deviation = noise.std(1)
    assert 0.1 < float(deviation.min()) < 0.35
    assert 0.8 < float(deviation.max()) < 1.3


def test_extra_draws_leave_the_original_stream_in_place() -> None:
    cfg = small()
    extended = _Extended(cfg.finalized()).sample(count=2, seed=17)
    plain = cfg.make().sample(count=1, seed=17)
    assert torch.equal(extended.states[:1], plain.states)


class _Extended(ForcedData):
    extra_draws = 2

    @override
    def initial_state(self, u: Tensor, extra: Tensor) -> Tensor:
        assert extra.shape == (len(u), 2)
        return super().initial_state(u, extra)


def test_readings_add_noise_signed_glitches_and_rounding() -> None:
    sensor = GlitchySensor.Config(noise=(0.1, 0.3), spike=(0.5, 2.5))
    sensor.spike_rate, sensor.quantum = 0.25, 0.125
    generator = torch.Generator().manual_seed(3)
    states, draws = (
        torch.rand(3, 104, width, generator=generator, dtype=torch.float64)
        for width in (5, 3)
    )
    level = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.float64)
    normal, chance, size = draws.unbind(-1)
    glitch = torch.where(
        size < 0.5,
        -(0.5 + 2 * (1 - 2 * size)),
        0.5 + 2 * (2 * size - 1),
    ) * (chance < 0.25)
    noise = (0.1 + 0.2 * level) * torch.special.ndtri(normal)
    exact = states[..., 0] + noise + glitch
    readings = sensor.make()(states, level=level[:, 0], draws=draws)
    torch.testing.assert_close(readings[..., 0], (exact * 8).round() / 8)


def test_a_reading_survives_the_ends_of_its_uniform_draws() -> None:
    sensor = GlitchySensor.Config(noise=(0.5, 0.5), spike_rate=0.0, quantum=0.0).make()
    steps = [[0.0, 0.5, 0.5], [1.0, 0.5, 0.5], [0.5, 0.5, 0.5]]
    draws = torch.tensor([steps, steps], dtype=torch.float64)
    reading = sensor(torch.zeros(2, 3, 5), level=torch.zeros(2), draws=draws)
    assert torch.isfinite(reading).all()
    assert reading[0, 0, 0] < -3
    assert reading[0, 1, 0] > 3


def test_one_substep_applies_each_force_to_its_own_mass() -> None:
    dynamics = ForcedDynamics.Config(step_size=0.5, substeps=1, stick_velocity=0.25)
    state = torch.tensor(
        [[0.5, -0.25, 1.5, 0.75, 0.3], [-1.0, 0.5, 0.25, -0.5, 2.0]],
        dtype=torch.float64,
    )
    coefficients = torch.tensor(
        [
            [2.0, 0.3, 0.7, 0.1, 0.6, 0.9, 0.4, 1.5, 0.2, 0.8, 1.1],
            [-0.5, 0.1, 0.4, 0.3, -0.2, 0.5, 0.2, 0.8, 0.6, 0.3, 0.7],
        ],
        dtype=torch.float64,
    )
    x1, v1, x2, v2, phase = state.unbind(1)
    k1, c1, a1, mu, q1, e1, kc, k2, c2, drive, omega = coefficients.unbind(1)
    restoring = k1 * x1 + q1 * x1 * x1 + a1 * x1 * x1 * x1 + kc * (x1 - x2)
    resisting = (c1 + e1 * x1 * x1) * v1 + mu * torch.tanh(4 * v1)
    v1 = v1 + 0.5 * (drive * torch.cos(phase) - restoring - resisting)
    v2 = v2 - 0.5 * (k2 * x2 + kc * (x2 - x1) + c2 * v2)
    expected = (x1 + 0.5 * v1, v1, x2 + 0.5 * v2, v2, phase + 0.5 * omega)
    advanced = dynamics.make().advance(state, coefficients)
    torch.testing.assert_close(advanced, torch.stack(expected, dim=1))


def test_restarts_draw_the_partner_around_rest_and_any_phase() -> None:
    start = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 0.75, 0.25]])
    expected = [[-1.0, -0.5, 0.0], [0.0, 0.0, math.pi], [1.0, 0.25, math.pi / 2]]
    torch.testing.assert_close(ForcedShooting.latent(start), torch.tensor(expected))


def test_generator_accepts_every_bound_and_valid_seed() -> None:
    cfg = small(seq_len=9, pred_len=1, recent_steps=(5, 6), segment_steps=(1, 2))
    cfg.changes, cfg.amplitude = (0.0, 0.5, 0.5), (0.0, 0.5)
    for seed in (0, 2**32 - 1):
        episode = cfg.make().sample(count=2, seed=seed)
        assert episode.states.shape == (2, 10, 5)
        assert set(episode.change_at.tolist()) <= {9 - 6, 9 - 5}


def test_sensor_accepts_its_bounds() -> None:
    for sensor in (
        GlitchySensor.Config(spike_rate=1.0, noise=(0.1, 0.1), spike=(0.5, 0.5)),
        GlitchySensor.Config(noise=(0.0, 0.0), spike=(0.0, 0.0)),
    ):
        assert sensor.make().channels == sensor.channels == 1


def test_sensor_glitches_and_quantizes_but_never_touches_the_state() -> None:
    cfg = small()
    noisy = cfg.make().sample(count=64, seed=5)
    cfg.observation = GlitchySensor.Config(noise=(0, 0), spike_rate=0, quantum=0)
    clean = cfg.make().sample(count=64, seed=5)
    assert torch.equal(noisy.states, clean.states)
    assert torch.equal(clean.windows.media[..., 0], clean.states[:, :96, 0])
    media = noisy.windows.media[..., 0]
    assert torch.allclose(media, (media / 0.01).round() * 0.01)
    spikes = (media - noisy.states[:, :96, 0]).abs() > 0.4
    assert 0.005 < float(spikes.double().mean()) < 0.04


def test_schedule_places_every_change_in_the_history() -> None:
    episode = small().make().sample(count=400, seed=11)
    changed = episode.change_at > 0
    assert 0.08 < float((~changed).double().mean()) < 0.25
    recent = 96 - episode.change_at[changed]
    assert int(recent.min()) >= 16
    assert int(recent.max()) <= 24
    assert torch.equal(
        episode.before[:, OBSERVED_TERMS:],
        episode.after[:, OBSERVED_TERMS:],
    )
    assert not torch.equal(episode.before[changed, :6], episode.after[changed, :6])
    assert torch.equal(episode.before[~changed], episode.after[~changed])


def test_reserved_domain_moves_only_the_final_regime() -> None:
    domain = ForcedDomain.Config(quadratic=(0.3, 0.8))
    episode = small().make().sample(count=50, seed=3, domain=domain)
    changed = episode.change_at > 0
    quadratic = ForcedDomain.names.index("quadratic")
    assert float(episode.after[:, quadratic].min()) >= 0.3
    assert float(episode.before[changed, quadratic].abs().max()) == 0


def test_oracle_continuation_reproduces_targets_exactly() -> None:
    data = small().make()
    episode = data.sample(count=5, seed=2)
    oracle = data.dynamics.forecast(
        episode.states[:, 95],
        coefficients=episode.after,
        steps=8,
    )
    assert torch.equal(oracle, episode.states[:, 96:])


def test_hidden_drive_changes_the_observed_motion() -> None:
    data = small().make()
    episode = data.sample(count=8, seed=8)
    undriven = episode.after.clone()
    undriven[:, ForcedDomain.names.index("drive")] = 0
    path = data.dynamics.forecast(episode.states[:, 95], coefficients=undriven, steps=8)
    assert not torch.allclose(path[..., 0], episode.states[:, 96:, 0])


def test_shooting_recovers_clean_stationary_motion_and_rejects_other_physics() -> None:
    cfg = small(seq_len=24, pred_len=6, changes=(1.0,), recent_steps=(12, 12))
    cfg.observation = GlitchySensor.Config(noise=(0, 0), spike_rate=0, quantum=0)
    cfg.dynamics.substeps = 1
    data = cfg.make()
    episode = data.sample(count=3, seed=21)
    method = ForcedShooting.Config(visible_steps=12, iterations=50, restarts=2).make()
    method.fit(episode.windows, validation=episode.windows, dynamics=data.dynamics)
    prediction = method.predict(episode.windows.media)
    assert prediction.shape == episode.windows.label.shape
    error = (prediction[..., 0] - episode.states[:, 24:, 0]).square().mean()
    persistence = episode.windows.media[:, -1:, 0] - episode.states[:, 24:, 0]
    assert float(error) < 0.05 * float(persistence.square().mean())
    with pytest.raises(TypeError):
        method.fit(
            episode.windows,
            validation=episode.windows,
            dynamics=HiddenDynamics(HiddenDynamics.Config()),
        )


def test_shooting_refuses_a_subclass_of_its_equation_form() -> None:
    # One channel: LibraryShooting.predict accepts position-only histories alone.
    windows = ObservedWindows(media=torch.zeros(2, 5, 1), label=torch.zeros(2, 3, 1))
    method = ForcedShooting.Config().make()
    with pytest.raises(TypeError, match="declared equation form"):
        method.fit(
            windows,
            validation=windows,
            dynamics=ChainedDynamics.Config().make(),
        )


@pytest.mark.parametrize(
    "change",
    [
        {"recent_steps": (4, 10)},
        {"segment_steps": (40, 60)},
        {"changes": (0.5, 0.4)},
        {"changes": ()},
        {"changes": (-0.5, 1.5)},
        {"recent_steps": (24, 16)},
        {"segment_steps": (24, 16)},
        {"segment_steps": (0, 16)},
        {"seq_len": 24 + 2 * 24},
        {"pred_len": 0},
        {"velocity": 0.0},
        {"partner": 0.0},
        {"amplitude": (-0.1, 1.0)},
        {"amplitude": (1.0, 1.0)},
    ],
)
def test_invalid_geometry_is_rejected(change: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="must be valid"):
        small(**change).make()


def test_invalid_components_and_unbounded_draws_are_rejected() -> None:
    with pytest.raises(ValueError, match="physical"):
        ForcedDomain.Config(cubic=(-1.0, 0.5)).make()
    with pytest.raises(ValueError, match="positive"):
        ForcedDynamics.Config(substeps=0).make()
    for stick_velocity in (0.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="friction velocity"):
            ForcedDynamics.Config(stick_velocity=stick_velocity).make()
    for sensor in (
        GlitchySensor.Config(spike_rate=2.0),
        GlitchySensor.Config(noise=(0.2, 0.1)),
        GlitchySensor.Config(noise=(-0.1, 0.1)),
        GlitchySensor.Config(spike=(1.5, 0.5)),
        GlitchySensor.Config(quantum=math.nan),
    ):
        with pytest.raises(ValueError, match="nonnegative"):
            sensor.make()
    data = small().make()
    with pytest.raises(ValueError, match="positive"):
        data.dynamics.forecast(
            torch.zeros(2, 5),
            coefficients=torch.ones(2, COEFFICIENTS),
            steps=0,
        )
    for count, seed in ((0, 1), (3, -1), (3, 2**32)):
        with pytest.raises(ValueError, match="must be valid"):
            data.sample(count=count, seed=seed)
    runaway = ForcedDomain.Config(stiffness=(-200.0, -200.0), cubic=(0.0, 0.0))
    with pytest.raises(ValueError, match="unbounded"):
        data.sample(count=2, seed=1, domain=runaway)


def test_a_slow_mass_beyond_the_position_limit_is_rejected() -> None:
    still = dict.fromkeys(("stiffness", "damping", "cubic", "friction"), (0.0, 0.0))
    free = ForcedDomain.Config(coupling=(0.0, 0.0), **still)
    with pytest.raises(ValueError, match="unbounded"):
        small(amplitude=(2e3, 3e3), domain=free).make().sample(count=2, seed=1)


def test_each_substep_advances_its_share_of_the_interval() -> None:
    # The generator tests above integrate with two substeps; this pins that the
    # default's eight each advance their share of the observation interval.
    episode = small().make().sample(count=2, seed=2)
    start, coefficients = episode.states[:, 95], episode.after
    whole = ForcedDynamics.Config().make()
    substeps = whole.config.substeps
    assert substeps > 2
    share = ForcedDynamics.Config(
        step_size=whole.config.step_size / substeps,
        substeps=1,
    ).make()
    stepped = start
    for _ in range(substeps):
        stepped = share.advance(stepped, coefficients)
    assert torch.equal(whole.advance(start, coefficients), stepped)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
