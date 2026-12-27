"""Check the hidden-partner generator, its latent information, and the reference."""

import math

import pytest
import torch

from priml.baselines.oscillator.adaptation import RecentPhysics
from priml.baselines.oscillator.hidden import (
    COEFFICIENTS,
    OBSERVED_TERMS,
    HiddenData,
    HiddenDomain,
    HiddenDynamics,
    LibraryShooting,
    NoisyPosition,
)
from priml.baselines.oscillator.regimes import ObservedWindows, RegimeDynamics


def test_domain_bounds_keep_double_precision() -> None:
    assert HiddenDomain.bounds(HiddenDomain.Config()).dtype == torch.float64


def test_pool_is_nested_and_streams_are_distinct() -> None:
    data = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40)).make()
    before = torch.get_rng_state().clone()
    small = data.sample(count=3, seed=17)
    large = data.sample(count=9, seed=17)
    other = data.sample(count=3, seed=18)
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(small.states, large.states[:3])
    assert torch.equal(small.windows.media, large.windows.media[:3])
    assert not torch.equal(small.states, other.states)


def test_initial_states_fill_their_declared_ranges() -> None:
    cfg = HiddenData.Config(seq_len=7, pred_len=1, recent_steps=(5, 6))
    cfg.amplitude, cfg.velocity, cfg.partner = (0.5, 1.5), 0.25, 2.0
    states = cfg.make().sample(count=256, seed=17).states
    x1, v1, x2, v2 = states[:, 0].unbind(1)
    for value, low, high in (
        (x1.abs(), 0.5, 1.5),
        (v1, -0.25, 0.25),
        (x2, -2.0, 2.0),
        (v2, -0.25, 0.25),
    ):
        margin = 0.05 * (high - low)
        assert low <= float(value.min()) < low + margin
        assert high - margin < float(value.max()) <= high
    assert 0.4 < float((x1 > 0).double().mean()) < 0.6


@pytest.mark.parametrize("stationary", [0.0, 0.5])
def test_an_episode_s_quantities_are_drawn_independently(stationary: float) -> None:
    cfg = HiddenData.Config(seq_len=16, pred_len=1, recent_steps=(5, 15))
    cfg.observation = NoisyPosition.Config(noise=(0.0, 1.0))
    cfg.stationary, cfg.dynamics.substeps = stationary, 1
    episode = cfg.make().sample(count=512, seed=17)
    x1, v1, x2, v2 = episode.states[:, 0].unbind(1)
    noise = episode.windows.media[..., 0] - episode.states[:, :16, 0]
    quantities = (x1.abs(), x1.sign(), v1, x2, v2, episode.change_at, noise.std(1))
    correlations = torch.corrcoef(torch.stack(quantities)) - torch.eye(7)
    assert float(correlations.abs().max()) < 0.25


def test_a_seed_always_names_the_same_episode() -> None:
    cfg = HiddenData.Config(seq_len=16, pred_len=1, recent_steps=(5, 15))
    episode = cfg.make().sample(count=1, seed=17)
    assert episode.change_at.tolist() == [3]
    partner = [0.2928745711, 1.337345625, 0.07218975038]
    before = [1.210894953, 0.1034171199, 0.1407414118, 0.001198585575]
    after = [1.752080653, 0.02011002149, 0.4813593983, 0.01518320792]
    for actual, expected in (
        (episode.states[:, 0], [-1.31354913, 0.48680788, 0.4142811772, -0.2333829985]),
        (episode.before, [*before, *partner]),
        (episode.after, [*after, *partner]),
    ):
        torch.testing.assert_close(
            actual,
            torch.tensor([expected], dtype=torch.float64),
        )


def test_each_state_follows_the_regime_in_force() -> None:
    cfg = HiddenData.Config(seq_len=16, pred_len=2, recent_steps=(6, 8))
    cfg.stationary, cfg.dynamics.substeps = 0.5, 1
    data = cfg.make()
    episode = data.sample(count=40, seed=17)
    assert set(episode.change_at.tolist()) == {0, 16 - 8, 16 - 7, 16 - 6}
    previous, states = episode.states[:, :-1], episode.states[:, 1:]
    changed = torch.arange(1, 18) >= episode.change_at[:, None]
    for regime, active in ((episode.before, ~changed), (episode.after, changed)):
        advanced = data.dynamics.advance(previous, regime[:, None])
        assert torch.equal((advanced == states).all(-1), active)


def test_episodes_draw_their_noise_from_the_declared_range() -> None:
    cfg = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40))
    cfg.observation = NoisyPosition.Config(noise=(0.2, 1.0))
    episode = cfg.make().sample(count=40, seed=17)
    noise = episode.windows.media[..., 0] - episode.states[:, :60, 0]
    assert abs(float(noise.mean())) < 0.05
    deviation = noise.std(1)
    assert 0.1 < float(deviation.min()) < 0.35
    assert 0.8 < float(deviation.max()) < 1.3


def test_the_sensor_scales_noise_by_its_level_and_reads_only_the_first_mass() -> None:
    sensor = NoisyPosition.Config(noise=(0.25, 0.75)).make()
    states = torch.arange(2.0 * 3 * 4).reshape(2, 3, 4)
    noise = torch.tensor([[1.0, -2.0, 0.0], [4.0, 0.5, -1.0]])
    readings = sensor(states, level=torch.tensor([0.0, 0.5]), noise=noise)
    assert readings[..., 0].tolist() == [[0.25, 3.5, 8.0], [14.0, 16.25, 19.5]]


def test_generator_accepts_every_bound_and_valid_seed() -> None:
    cfg = HiddenData.Config(seq_len=7, pred_len=1, recent_steps=(5, 6))
    cfg.amplitude = (0.0, 0.5)
    for stationary in (0.0, 1.0):
        cfg.stationary = stationary
        for seed in (0, 2**32 - 1):
            episode = cfg.make().sample(count=1, seed=seed)
            assert episode.states.shape == (1, 8, 4)
            assert (episode.change_at > 0).all() == (stationary == 0)


def test_one_substep_applies_each_force_to_its_own_mass() -> None:
    dynamics = HiddenDynamics.Config(step_size=0.5, substeps=1, stick_velocity=0.25)
    state = torch.tensor([[0.5, -0.25, 1.5, 0.75], [-1.0, 0.5, 0.25, -0.5]]).double()
    coefficients = torch.tensor(
        [[2.0, 0.3, 0.7, 0.1, 0.4, 1.5, 0.2], [0.5, 0.1, 0.0, 0.3, 0.2, 0.8, 0.6]],
        dtype=torch.float64,
    )
    x1, v1, x2, v2 = state.unbind(1)
    k1, c1, a1, mu, kc, k2, c2 = coefficients.unbind(1)
    restoring = k1 * x1 + a1 * x1 * x1 * x1 + kc * (x1 - x2)
    resisting = c1 * v1 + mu * torch.tanh(4 * v1)
    v1 = v1 - 0.5 * (restoring + resisting)
    v2 = v2 - 0.5 * (k2 * x2 + kc * (x2 - x1) + c2 * v2)
    advanced = dynamics.make().advance(state, coefficients)
    torch.testing.assert_close(
        advanced,
        torch.stack((x1 + 0.5 * v1, v1, x2 + 0.5 * v2, v2), dim=1),
    )


def test_noise_is_observed_but_never_part_of_the_state() -> None:
    cfg = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40))
    noisy = cfg.make().sample(count=4, seed=5)
    cfg.observation = NoisyPosition.Config(noise=(0.0, 0.0))
    clean = cfg.make().sample(count=4, seed=5)
    assert torch.equal(noisy.states, clean.states)
    assert torch.equal(clean.windows.media[..., 0], clean.states[:, :60, 0])
    residual = noisy.windows.media[..., 0] - noisy.states[:, :60, 0]
    assert 0.005 < float(residual.std()) < 0.05
    assert noisy.windows.media.shape[-1] == cfg.observation.make().channels == 1
    saved = noisy.states.clone()
    noisy.windows.media.fill_(9)
    noisy.windows.label.fill_(9)
    assert torch.equal(saved, noisy.states)


def test_schedule_mixes_stationary_and_changed_without_future_switches() -> None:
    cfg = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40))
    episode = cfg.make().sample(count=200, seed=11)
    changed = episode.change_at > 0
    assert 0.1 < float((~changed).double().mean()) < 0.4
    recent = 60 - episode.change_at[changed]
    assert int(recent.min()) >= 20
    assert int(recent.max()) <= 40
    assert torch.equal(
        episode.before[:, OBSERVED_TERMS:],
        episode.after[:, OBSERVED_TERMS:],
    )
    assert not torch.equal(
        episode.before[:, :OBSERVED_TERMS],
        episode.after[:, :OBSERVED_TERMS],
    )


def test_reserved_domain_moves_only_the_after_regime() -> None:
    cfg = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40))
    domain = HiddenDomain.Config(friction=(0.06, 0.12))
    episode = cfg.make().sample(count=50, seed=3, domain=domain)
    friction = HiddenDomain.names.index("friction")
    assert float(episode.after[:, friction].min()) >= 0.06
    assert float(episode.before[:, friction].max()) <= 0.02


def test_oracle_continuation_reproduces_targets_exactly() -> None:
    data = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40)).make()
    episode = data.sample(count=5, seed=2)
    oracle = data.dynamics.forecast(
        episode.states[:, 59],
        coefficients=episode.after,
        steps=8,
    )
    assert torch.equal(oracle, episode.states[:, 60:])


def test_partner_is_hidden_but_changes_the_observed_motion() -> None:
    data = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40)).make()
    episode = data.sample(count=4, seed=8)
    state = episode.states[:, 59].clone()
    state[:, 2:] = 0
    decoupled = data.dynamics.forecast(state, coefficients=episode.after, steps=8)
    assert not torch.allclose(decoupled[..., 0], episode.states[:, 60:, 0])


def test_shooting_recovers_noiseless_motion_and_rejects_other_physics() -> None:
    cfg = HiddenData.Config(seq_len=20, pred_len=6, recent_steps=(12, 12))
    cfg.observation = NoisyPosition.Config(noise=(0.0, 0.0))
    cfg.stationary = 1.0
    cfg.dynamics.substeps = 1
    data = cfg.make()
    episode = data.sample(count=3, seed=21)
    method = LibraryShooting.Config(visible_steps=12, iterations=50, restarts=4).make()
    method.fit(episode.windows, validation=episode.windows, dynamics=data.dynamics)
    prediction = method.predict(episode.windows.media)
    assert prediction.shape == episode.windows.label.shape
    error = (prediction[..., 0] - episode.states[:, 20:, 0]).square().mean()
    persistence = episode.windows.media[:, -1:, 0] - episode.states[:, 20:, 0]
    assert float(error) < 0.05 * float(persistence.square().mean())
    with pytest.raises(TypeError, match="equation form"):
        method.fit(
            episode.windows,
            validation=episode.windows,
            dynamics=RegimeDynamics(RegimeDynamics.Config()),
        )


def test_predictions_repeat_in_the_input_dtype_and_leave_the_global_rng() -> None:
    method = LibraryShooting.Config(visible_steps=8, restarts=2, iterations=1).make()
    # LibraryShooting.predict reads one channel, the visible displacement.
    media = torch.linspace(0, 1, 16, dtype=torch.float64).reshape(2, 8, 1)
    windows = ObservedWindows(media=media, label=torch.zeros(2, 3, 1))
    report = method.fit(
        windows,
        validation=windows,
        dynamics=HiddenDynamics.Config(substeps=1).make(),
    )
    assert report == {"attempted_updates": 0}
    before = torch.get_rng_state()
    prediction = method.predict(media)
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(method.predict(media), prediction)
    assert method.predict(media.float()).dtype == torch.float32


def test_shooting_follows_its_configured_seed_and_step_size() -> None:
    # LibraryShooting.predict reads one channel, the visible displacement.
    media = torch.linspace(0, 1, 16, dtype=torch.float64).reshape(2, 8, 1)
    windows = ObservedWindows(media=media, label=torch.zeros(2, 3, 1))
    predictions: list[torch.Tensor] = []
    for seed, lr in ((0, 0.02), (1, 0.02), (0, 0.5)):
        cfg = LibraryShooting.Config(visible_steps=8, restarts=2, iterations=1)
        cfg.seed, cfg.lr = seed, lr
        method = cfg.make()
        dynamics = HiddenDynamics.Config(substeps=1).make()
        method.fit(windows, validation=windows, dynamics=dynamics)
        predictions.append(method.predict(media))
    base, other_seed, other_step = predictions
    assert not torch.equal(base, other_seed)
    assert not torch.equal(base, other_step)


def test_tight_bounds_hold_the_fit_to_the_declared_coefficients() -> None:
    dynamics = HiddenDynamics.Config(substeps=1).make()
    start = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.5, 1.0, 0.0, 0.0]]).double()
    lower = (4.0, 0.1, 0.5, 0.0, 0.0, 1.0, 0.0)
    coefficients = torch.tensor([lower] * 2, dtype=torch.float64)
    path = dynamics.forecast(start, coefficients=coefficients, steps=12)[..., :1]
    windows = ObservedWindows(media=path[:, :8], label=path[:, 8:])
    cfg = LibraryShooting.Config(visible_steps=8, restarts=1, iterations=50)
    cfg.lower, cfg.upper = lower, tuple(bound + 1e-6 for bound in lower)
    method = cfg.make()
    method.fit(windows, validation=windows, dynamics=dynamics)
    prediction = method.predict(windows.media)
    torch.testing.assert_close(prediction, windows.label, rtol=0, atol=0.05)


def test_the_restart_that_fits_the_window_best_makes_the_forecast() -> None:
    cfg = HiddenData.Config(seq_len=20, pred_len=6, recent_steps=(12, 12))
    cfg.observation = NoisyPosition.Config(noise=(0.0, 0.0))
    cfg.stationary = 1.0
    cfg.dynamics.substeps = 1
    data = cfg.make()
    windows = data.sample(count=24, seed=21).windows
    errors: list[float] = []
    for restarts in (1, 32):
        shooting = LibraryShooting.Config(visible_steps=20, restarts=restarts)
        shooting.iterations = 1
        method = shooting.make()
        method.fit(windows, validation=windows, dynamics=data.dynamics)
        forecast = method.predict(windows.media)
        errors.append(float((forecast - windows.label).square().mean()))
    assert errors[1] < errors[0] / 4, errors


def test_restarts_draw_the_partner_around_rest() -> None:
    start = torch.tensor([[0.0, 0.0], [0.5, 0.5], [1.0, 0.75]])
    latent = LibraryShooting.latent(start)
    assert latent.tolist() == [[-1.0, -0.5], [0.0, 0.0], [1.0, 0.25]]


@pytest.mark.parametrize(
    "cfg",
    [
        LibraryShooting.Config(visible_steps=7),
        LibraryShooting.Config(restarts=0),
        LibraryShooting.Config(iterations=0),
        LibraryShooting.Config(lr=0.0),
        LibraryShooting.Config(lr=math.nan),
        LibraryShooting.Config(robust=-0.1),
        LibraryShooting.Config(lower=(0.0,)),
        LibraryShooting.Config(lower=(0.05, 0.0, 0.0, 0.0, 0.0, 0.05, 0.5)),
    ],
)
def test_shooting_rejects_each_invalid_setting(cfg: LibraryShooting.Config) -> None:
    with pytest.raises(ValueError, match="ordered bounds"):
        cfg.make()


def test_shooting_scores_the_same_residual_with_both_losses() -> None:
    data = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40)).make()
    episode = data.sample(count=2, seed=21)
    state = episode.states[:, 0]
    coefficients = torch.zeros_like(episode.before)
    path = data.dynamics.forecast(state, coefficients=coefficients, steps=2)
    offsets = torch.tensor([[2.0], [4.0]])
    target = torch.cat((state[:, None, 0], path[..., 0]), dim=1) + offsets
    for robust, expected in (
        (0.0, [4.0, 16.0]),
        (0.5, [math.log(17), math.log(65)]),
        (2.0, [math.log(2), math.log(5)]),
    ):
        method = LibraryShooting.Config(robust=robust).make()
        method.fit(episode.windows, validation=episode.windows, dynamics=data.dynamics)
        loss = method.residual(
            coefficients,
            state,
            target,
            -1 + coefficients,
            1 + coefficients,
            dynamics=data.dynamics,
        )
        torch.testing.assert_close(loss, torch.tensor(expected, dtype=torch.float64))


def test_part_two_physics_prior_still_runs_on_the_coupled_data() -> None:
    data = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40)).make()
    episode = data.sample(count=3, seed=4)
    method = RecentPhysics.Config().make()
    method.fit(episode.windows, validation=episode.windows, dynamics=data.dynamics)
    prediction = method.predict(episode.windows.media)
    assert prediction.shape == episode.windows.label.shape
    assert torch.isfinite(prediction).all()


@pytest.mark.parametrize(
    "change",
    [
        {"recent_steps": (4, 10)},
        {"recent_steps": (20, 60)},
        {"recent_steps": (21, 20)},
        {"stationary": 1.5},
        {"stationary": -0.5},
        {"stationary": math.nan},
        {"pred_len": 0},
        {"velocity": 0.0},
        {"partner": 0.0},
        {"amplitude": (-0.1, 1.0)},
        {"amplitude": (1.0, 1.0)},
    ],
)
def test_invalid_geometry_is_rejected(change: dict[str, object]) -> None:
    cfg = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40))
    for key, value in change.items():
        setattr(cfg, key, value)
    with pytest.raises(ValueError, match="must be valid"):
        cfg.make()


def test_invalid_components_and_premature_prediction_are_rejected() -> None:
    with pytest.raises(ValueError, match="physical"):
        HiddenDomain.Config(stiffness=(0.0, 1.0)).make()
    with pytest.raises(ValueError, match="positive"):
        HiddenDynamics.Config(substeps=0).make()
    for stick_velocity in (0.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="friction velocity"):
            HiddenDynamics.Config(stick_velocity=stick_velocity).make()
    for noise in ((0.2, 0.1), (-0.1, 0.1), (0.1, math.inf), (math.nan, 0.1)):
        with pytest.raises(ValueError, match="ordered"):
            NoisyPosition.Config(noise=noise).make()
    data = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40)).make()
    with pytest.raises(ValueError, match="positive"):
        data.dynamics.forecast(
            torch.zeros(2, 4),
            coefficients=torch.ones(2, COEFFICIENTS),
            steps=0,
        )
    for count, seed in ((0, 1), (3, -1), (3, 2**32)):
        with pytest.raises(ValueError, match="must be valid"):
            data.sample(count=count, seed=seed)
    with pytest.raises(ValueError, match="ordered bounds"):
        LibraryShooting.Config(visible_steps=4).make()
    method = LibraryShooting.Config(visible_steps=40).make()
    # One channel: LibraryShooting.predict accepts position-only histories alone.
    with pytest.raises(RuntimeError, match="Fit"):
        method.predict(torch.zeros(2, 60, 1))
    episode = data.sample(count=2, seed=1)
    method.fit(episode.windows, validation=episode.windows, dynamics=data.dynamics)
    for shape in ((2, 20, 1), (2, 39, 1), (2, 60), (2, 60, 2)):
        with pytest.raises(ValueError, match="covering"):
            method.predict(torch.zeros(shape))


def test_each_substep_advances_its_share_of_the_interval() -> None:
    # Every other test compares the dynamics with themselves, which cannot tell
    # how many of the default's eight substeps run.
    data = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40)).make()
    episode = data.sample(count=2, seed=2)
    start, coefficients = episode.states[:, 59], episode.after
    whole = HiddenDynamics.Config().make()
    substeps = whole.config.substeps
    assert substeps > 2
    share = HiddenDynamics.Config(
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
