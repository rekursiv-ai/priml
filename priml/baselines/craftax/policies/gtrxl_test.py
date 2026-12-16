"""Tests for the gated Transformer-XL actor-critic at tiny sizes on the CPU."""

from __future__ import annotations

from pathlib import Path
from typing import Final, cast

from torch import Tensor, nn

import pytest
import torch

from priml.baselines.craftax.policies.gtrxl import (
    GTrXLBlock,
    GTrXLPolicy,
    _sinusoidal_positions,
)
from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.devices import assert_forward_placed


_CWD: Final[Path] = Path(__file__).resolve().parent

OBSERVATION_SIZE: Final = 9
NUM_ACTIONS: Final = 8
WIDTH: Final = 6
MEMORY: Final = 7
QKV: Final = 2 * 5
"""Two heads of 5: distinct from the windows' 3 rows and 4 steps."""
CARRY: Final = 2 * WIDTH + 1
"""Two layers' inputs, then the written flag."""


def test_the_config_propagates_its_widths() -> None:
    config = _config().copy_tree().finalize()
    assert (config.proj_in.channels_in, config.proj_in.channels_out) == (9, 6)
    assert config.block.channels_hidden == WIDTH
    assert (config.decoder.observation_size, config.decoder.num_actions) == (
        WIDTH,
        NUM_ACTIONS,
    )
    assert config.decoder.dtype == config.dtype


def test_the_memory_starts_empty_and_fills_a_row_per_step_then_slides() -> None:
    model = _config().make()
    state = model.initial_state(3)
    assert state.shape == (MEMORY, 3, CARRY)
    assert not state.any()
    written: list[int] = []
    rows: list[Tensor] = []
    for _ in range(MEMORY + 2):
        decoded, state = model.forward_fused(torch.randn(3, 9), state, None)
        assert decoded.shape == (3, NUM_ACTIONS + 1)
        written.append(int(state[:, 0, -1].sum()))
        rows.append(state[-1].clone())
    assert written == [1, 2, 3, 4, 5, 6, 7, 7, 7]
    assert torch.equal(state[-2], rows[-2])
    assert torch.equal(state[0], rows[-MEMORY])


def test_an_episode_start_empties_that_environment_only() -> None:
    # Memory that crossed an episode boundary would let a policy condition on a
    # world it is no longer in.
    model = _config().make()
    state = model.initial_state(2)
    for _ in range(3):
        _, state = model.forward_fused(torch.randn(2, 9), state, None)
    _, state = model.forward_fused(torch.randn(2, 9), state, torch.tensor([1.0, 0.0]))
    assert state[..., -1].sum(dim=0).tolist() == [1.0, 4.0]
    assert not state[:-1, 0].any()


def test_a_given_carry_is_advanced_in_place() -> None:
    """The rollout hands its carry as ``carry``, which its captured graph addresses."""
    model = _config().make()
    state = model.initial_state(2)
    _, state = model.forward_fused(torch.randn(2, 9), state, None)
    observations = torch.randn(2, 9)
    expected = model.forward_fused(observations, state, None)
    decoded, carry = model.forward_fused(observations, state, None, carry=state)
    assert carry is state
    assert torch.equal(decoded, expected[0])
    assert torch.equal(carry, expected[1])


@pytest.mark.parametrize("warmup", [0, 3], ids=["cold", "warm"])
def test_a_window_equals_its_steps_taken_one_at_a_time(warmup: int) -> None:
    """The whole reason both exist: one trains, one acts, and they must agree.

    Exact up to rounding while the memory holds every step either path reads
    (warmup plus the window within ``memory_length``): one attention per step
    and one over the window reduce in different orders, so the paths agree in
    float64 to 1e-12, where float32 would blur a real disagreement into a
    plausible tolerance. A start mid-window checks the episode mask.
    """
    model = _config(dtype=torch.float64).make()
    torch.manual_seed(0)
    state = model.initial_state(3)
    for _ in range(warmup):
        _, state = model.forward_fused(torch.randn(3, 9), state, None)
    observations = torch.randn(3, 4, 9, dtype=torch.float64)
    starts = torch.zeros(3, 4)
    starts[1, 2] = 1.0
    stepped, stepped_state = _steps(model, observations, state, starts)
    decoded, final, loss = model.forward_sequence(observations, state, starts)
    torch.testing.assert_close(decoded, stepped, rtol=0, atol=1e-12)
    torch.testing.assert_close(final, stepped_state, rtol=0, atol=1e-12)
    assert float(loss) == 0.0
    assert loss.dtype == torch.float32


def test_the_memory_changes_the_prediction() -> None:
    # If it did not, every mechanism in the module would be dead weight.
    model = _config().make()
    torch.manual_seed(2)
    observations = torch.randn(3, 9)
    state = model.initial_state(3)
    cold, _ = model.forward_fused(observations, state, None)
    for _ in range(4):
        _, state = model.forward_fused(torch.randn(3, 9), state, None)
    warm, _ = model.forward_fused(observations, state, None)
    assert not torch.allclose(cold, warm)


def test_the_gates_start_closed() -> None:
    """An untrained layer is the identity, which is what makes it trainable.

    With the gate open at initialization, the first high-variance policy
    gradients pass through a randomly initialized transformer and destroy the
    representation before it carries anything.
    """
    config = _config()
    config.block.gating_bias = 20.0
    block = config.make().blocks[0]
    hidden = torch.randn(2, 3, WIDTH)
    keys = torch.randn(2, 5, WIDTH)
    # The 1 is the heads axis: ``GTrXLPolicy.forward`` builds the mask as
    # ``[batch, 1, time, keys]``, one mask every head broadcasts.
    mask = torch.ones(2, 1, 3, 5, dtype=torch.bool)
    positional = torch.randn(5, WIDTH)
    torch.testing.assert_close(
        block(keys, hidden, positional, mask),
        hidden,
        rtol=0,
        atol=1e-6,
    )


def test_a_lag_is_encoded_the_same_wherever_the_window_sits() -> None:
    """The property that makes a sliding memory attendable at all.

    One layer and a memory of one step, so the remembered row is the encoder's
    output for the same context in both runs and only the absolute time
    differs. With more layers a deeper row also depends on what its step
    attended, a real difference in history rather than in position.
    """
    config = _config(dtype=torch.float64)
    config.num_layers = 1
    config.memory_length = 1
    model = config.make()
    torch.manual_seed(5)
    steps = torch.randn(9, 2, OBSERVATION_SIZE, dtype=torch.float64)
    cold = _probe(model, steps[6:])
    warm = _probe(model, steps)
    torch.testing.assert_close(cold, warm, rtol=0, atol=1e-12)


def test_a_step_cannot_see_the_future() -> None:
    # Changing a later observation must not move an earlier prediction, or the
    # value target would be fit against information the policy lacked.
    model = _config(dtype=torch.float64).make()
    torch.manual_seed(3)
    observations = torch.randn(2, 4, 9, dtype=torch.float64)
    state, starts = model.initial_state(2), torch.zeros(2, 4)
    before = model(observations, state, starts)[0]
    altered = observations.clone()
    altered[:, 3] = torch.randn(2, 9, dtype=torch.float64)
    after = model(altered, state, starts)[0]
    torch.testing.assert_close(before[:, :3], after[:, :3], rtol=0, atol=1e-12)
    assert not torch.allclose(before[:, 3], after[:, 3])


def test_a_window_does_not_read_across_an_episode_start() -> None:
    model = _config(dtype=torch.float64).make()
    torch.manual_seed(4)
    state = model.initial_state(2)
    _, state = model.forward_fused(torch.randn(2, 9), state, None)
    observations = torch.randn(2, 4, 9, dtype=torch.float64)
    starts = torch.zeros(2, 4)
    starts[0, 2] = 1.0
    before = model(observations, state, starts)[0]
    altered = observations.clone()
    altered[0, 0] = torch.randn(9, dtype=torch.float64)
    after = model(altered, state, starts)[0]
    torch.testing.assert_close(before[0, 2:], after[0, 2:], rtol=0, atol=1e-12)
    assert not torch.allclose(before[0, 1], after[0, 1])
    emptied = model(observations, torch.zeros_like(state), starts)[0]
    torch.testing.assert_close(before[0, 2:], emptied[0, 2:], rtol=0, atol=1e-12)


def test_gradients_reach_every_parameter() -> None:
    model = _config().make()
    state = model.initial_state(2)
    _, state = model.forward_fused(torch.randn(2, 9), state, None)
    decoded, _, _ = model.forward_sequence(
        torch.randn(2, 3, 9),
        state,
        torch.zeros(2, 3),
    )
    decoded.sum().backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert missing == []


@torch.no_grad()
def test_the_policy_head_starts_near_uniform() -> None:
    # The 0.01 output gain: a policy that commits to an action before any
    # reward has been seen never recovers within the budget.
    model = _config().make()
    decoded, _ = model.forward_fused(torch.randn(64, 9), model.initial_state(64), None)
    assert float(decoded[:, :NUM_ACTIONS].std()) < 0.1
    assert bool(decoded.isfinite().all())


@pytest.mark.parametrize("name", ["num_layers", "memory_length"])
def test_a_policy_without_layers_or_memory_is_refused(name: str) -> None:
    config = _config()
    setattr(config, name, 0)
    with pytest.raises(
        ValueError,
        match=r"^num_layers and memory_length must be positive$",
    ):
        config.make()


@pytest.mark.parametrize(
    ("owner", "name"),
    [("policy", "channels_hidden"), ("block", "heads"), ("block", "channels_head")],
)
def test_a_block_without_width_or_heads_is_refused(owner: str, name: str) -> None:
    config = _config()
    setattr(config if owner == "policy" else config.block, name, 0)
    with pytest.raises(
        ValueError,
        match=r"^GTrXL block widths and heads must be positive$",
    ):
        config.make()


def test_a_block_of_one_head_is_built() -> None:
    config = _block()
    # One head: the smallest ``GTrXLBlock.__init__`` accepts.
    config.heads = 1
    assert config.make().attention.heads == 1


def test_the_projections_draw_the_references_fan_in_normal() -> None:
    """Torch's uniform never passes ``1/sqrt(fan_in)``; the normal's deviation is that."""
    torch.manual_seed(0)
    model = _config().make()
    block = model.blocks[0]
    for weight in (
        model.proj_in.weight,
        block.attention.query.weight,
        block.gate_mlp.reset_x.weight,
    ):
        bound = cast(float, weight.shape[-1] ** -0.5)
        assert float(weight.detach().abs().max()) > bound


def test_the_default_decoder_is_the_references_two_relu_layers_of_256() -> None:
    decoder = GTrXLPolicy.Config().decoder
    assert (decoder.channels_hidden, decoder.num_layers) == (256, 2)
    assert decoder.activation is torch.relu


def test_the_memory_is_made_where_and_as_asked() -> None:
    model = _config(dtype=torch.float64).make()
    assert model.initial_state(2).dtype == torch.float64
    assert model.initial_state(2, device="meta").device.type == "meta"


def test_the_positions_are_computed_in_fp32_whatever_the_default_dtype() -> None:
    """The window's rows match the actor's bit for bit only at one precision."""
    expected = _sinusoidal_positions(5, channels=6, device="cpu", dtype=torch.float64)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        positions = _sinusoidal_positions(
            5,
            channels=6,
            device="cpu",
            dtype=torch.float64,
        )
    finally:
        torch.set_default_dtype(default)
    assert torch.equal(positions, expected)


def test_a_feature_is_refused() -> None:
    model = _config().make()
    state = model.initial_state(2)
    with pytest.raises(ValueError, match=r"^GTrXLPolicy reads no feature$"):
        model.forward_fused(torch.randn(2, 9), state, None, features=torch.ones(2, 3))
    with pytest.raises(ValueError, match=r"^GTrXLPolicy reads no feature$"):
        model.forward_sequence(
            torch.randn(2, 3, 9),
            state,
            torch.zeros(2, 3),
            features=torch.ones(2, 3, 5),
        )


def test_a_step_is_placed() -> None:
    inputs = (torch.randn(3, OBSERVATION_SIZE), torch.randn(MEMORY, 3, CARRY))
    assert_forward_placed(_config().make(), inputs, _stepped)


def test_a_window_is_placed_and_traces() -> None:
    config = _config()
    inputs = (torch.randn(3, 4, OBSERVATION_SIZE), torch.randn(MEMORY, 3, CARRY))
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    assert cost(config, *inputs, torch.zeros(3, 4)).params == params
    assert_forward_placed(module, inputs, _windowed)


def test_a_block_is_placed_and_traces() -> None:
    """A block alone: 3 windows of 4 queries over 9 keys, every key row differentiated."""
    config = _block()
    inputs = (
        torch.randn(3, 9, WIDTH, requires_grad=True),
        torch.randn(3, 4, WIDTH, requires_grad=True),
        torch.randn(9, WIDTH),
        # The 1 is the heads axis: ``GTrXLPolicy.forward`` builds the mask as
        # ``[batch, 1, time, keys]``, one mask every head broadcasts.
        torch.ones(3, 1, 4, 9, dtype=torch.bool),
    )
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    assert cost(config, *inputs).params == params


def test_the_tiny_policy_matches_its_bfb_golden(regenerate_b4b: bool) -> None:
    """A window over a part-filled memory with starts, its gradients, then a step."""
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="gtrxl_policy_tiny",
        build_module=_config().make,
        build_input=_bfb_inputs,
        run=_score,
    )


def _config(*, dtype: torch.dtype = torch.float32) -> GTrXLPolicy.Config:
    """Return the policy at test size: 2 layers of 6, 2 heads of 5, 7 rows, towers of 10."""
    config = GTrXLPolicy.Config()
    config.observation_size = OBSERVATION_SIZE
    config.num_actions = NUM_ACTIONS
    config.channels_hidden = WIDTH
    config.memory_length = MEMORY
    config.block.heads = 2
    config.block.channels_head = QKV // 2
    config.decoder.channels_hidden = 10
    config.dtype = dtype
    return config


def _block() -> GTrXLBlock.Config:
    """Return the tiny policy's block alone: width 6, 2 heads of 5."""
    config = GTrXLBlock.Config()
    config.channels_hidden = WIDTH
    config.heads = 2
    config.channels_head = QKV // 2
    return config


def _steps(
    model: GTrXLPolicy,
    observations: Tensor,
    state: Tensor,
    starts: Tensor,
) -> tuple[Tensor, Tensor]:
    """Drive the rollout's path one step at a time; return the rows and the memory."""
    decoded: list[Tensor] = []
    for index in range(observations.shape[1]):
        row, state = model.forward_fused(
            observations[:, index],
            state,
            starts[:, index],
        )
        decoded.append(row)
    return torch.stack(decoded, dim=1), state


def _probe(model: GTrXLPolicy, steps: Tensor) -> Tensor:
    """Step the policy through all but the last of ``steps``; score the last."""
    state = model.initial_state(steps.shape[1])
    for observations in steps[:-1]:
        _, state = model.forward_fused(observations, state, None)
    return model.forward_fused(steps[-1], state, None)[0]


def _stepped(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
    """Take one step over a full memory; reduce the fused row."""
    assert isinstance(module, GTrXLPolicy)
    observations, state = inputs
    return module.forward_fused(observations, state, None)[0].sum()


def _windowed(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
    """Score a window over a full memory; reduce the fused rows."""
    assert isinstance(module, GTrXLPolicy)
    observations, state = inputs
    starts = torch.zeros(observations.shape[:2], device=observations.device)
    return module.forward_sequence(observations, state, starts)[0].sum()


def _bfb_inputs() -> dict[str, Tensor]:
    """Draw 3 windows of 4 steps, a memory written 0, 3 and 7 rows deep, two starts."""
    state = weyl_randn(MEMORY, 3, CARRY)
    written = torch.arange(MEMORY)[:, None] >= torch.tensor([MEMORY, MEMORY - 3, 0])
    state = torch.where(written[..., None], state, 0.0)
    state[..., -1] = written.float()
    starts = torch.zeros(3, 4)
    starts[1, 2] = starts[2, 0] = 1.0
    return {
        "observations": weyl_randn(3, 4, 9, salt=1),
        "state": state,
        "starts": starts,
    }


def _score(module: nn.Module, inputs: dict[str, Tensor]) -> Tensor:
    """Return the window, its final memory and a step, then every gradient."""
    assert isinstance(module, GTrXLPolicy)
    observations, state, starts = (
        inputs["observations"],
        inputs["state"],
        inputs["starts"],
    )
    decoded, final, _ = module.forward_sequence(observations, state, starts)
    weights = torch.linspace(-1.0, 1.0, decoded.numel()).reshape(decoded.shape)
    (decoded * weights).sum().backward()
    with torch.no_grad():
        step, following = module.forward_fused(observations[:, 0], state, starts[:, 0])
    gradients: list[Tensor] = []
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, name
        gradients.append(parameter.grad.flatten())
    outputs = (decoded, final, step, following)
    return torch.cat([output.flatten() for output in outputs] + gradients)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
