"""Tests for EMA -- the single class covering both full-module.

Default) and parameter-only (TRM-style) shadows.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, cast

import math
import weakref

from torch import Tensor, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

import pytest
import torch
import torch.distributed as dist

from priml.optimizers.parameter_filter import complement, everything, matching
from priml.runtime import best_device
from priml.train import ema as ema_module
from priml.train.checkpointer import Checkpointer
from priml.train.ema import EMA, NoEMA, _clone_module_state, _StateDict, karras_decay


if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


@pytest.fixture(scope="module")
def warm_device_kernels() -> None:
    """Run one elementwise op on the test device, billed as setup.

    CUDA loads a kernel family's cubin lazily on first launch (~0.6s for
    ``mul_``); uncached that lands on the call time of the first accelerator
    test in the module. A no-op on the CPU.
    """
    torch.ones(1, device=best_device()).mul_(2.0).add_(1.0)


@pytest.fixture
def single_rank_group(tmp_path: Path) -> Generator[None, None, None]:
    """Initialize a 1-rank gloo process group for DTensor-shadow tests.

    A file rendezvous, not TCP: an OS-assigned port is still not collision
    free, because it is chosen by binding ``127.0.0.1:0`` and closing while
    ``TCPStore`` listens on the WILDCARD address. A port held by another
    process on a non-loopback address passes that probe and fails the listen
    (``DistNetworkError ... EADDRINUSE``). A per-test file cannot collide.
    """
    dist.init_process_group(
        backend="gloo",
        init_method=(tmp_path / "gloo-rendezvous").resolve().as_uri(),
        rank=0,
        world_size=1,
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


# -- baseline: legacy full-module shadow --------------------------------------


def test_ema_lerps_parameters_after_warmup() -> None:
    model = nn.Linear(1, 1, bias=True)
    assert model.bias is not None
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.fill_(0.0)
    ema = EMA.Config(decay=0.5).make()

    # First call lazy-initializes shadow at current params.
    ema(model)
    assert ema.shadow_model is not None
    shadow = cast(nn.Linear, ema.shadow_model)
    torch.testing.assert_close(shadow.weight, torch.full_like(model.weight, 1.0))

    with torch.no_grad():
        model.weight.fill_(3.0)
    ema(model)
    # Shadow = 0.5*1 + 0.5*3 = 2.0.
    torch.testing.assert_close(shadow.weight, torch.full_like(model.weight, 2.0))


def test_ema_initialize_seeds_before_first_optimizer_update() -> None:
    """Explicit initialization captures weights before the first update."""
    model = nn.Linear(2, 3)
    assert model.bias is not None
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.fill_(2.0)
    ema = EMA.Config(decay=0.25).make()

    ema.initialize(model)
    ema.initialize(model)
    with torch.no_grad():
        model.weight.fill_(5.0)
        model.bias.fill_(6.0)
    ema(model)

    assert ema.shadow_model is not None
    shadow = cast(nn.Linear, ema.shadow_model)
    torch.testing.assert_close(shadow.weight, torch.full_like(model.weight, 4.0))
    torch.testing.assert_close(shadow.bias, torch.full_like(model.bias, 5.0))


@pytest.mark.parametrize("shadow_kind", ["module", "param_dict"])
def test_ema_initialize_can_reseed_loaded_model_weights(
    shadow_kind: Literal["module", "param_dict"],
) -> None:
    """An explicit reseed replaces stale shadows without advancing counters."""
    model = nn.Linear(2, 3)
    ema = EMA.Config(decay=0.25, shadow_kind=shadow_kind).make()
    ema.initialize(model)
    ema.global_step = 7
    ema.local_step = 5
    with torch.no_grad():
        model.weight.fill_(3.0)
        assert model.bias is not None
        model.bias.fill_(4.0)

    ema.initialize(model, reset=True)

    state = ema.state_dict()
    shadow = state.get("shadow_model", state.get("shadow_params"))
    assert shadow is not None
    assert shadow.keys() == model.state_dict().keys()
    for name, value in model.state_dict().items():
        assert torch.equal(shadow[name], value)
    assert (ema.global_step, ema.local_step) == (7, 5)


@pytest.mark.parametrize("shadow_kind", ["module", "param_dict"])
def test_ema_reset_before_first_update_discards_restored_state(
    shadow_kind: Literal["module", "param_dict"],
) -> None:
    model = nn.Linear(2, 3)
    config = EMA.Config()
    config.shadow_kind = shadow_kind
    source = config.make()
    source.initialize(model)
    restored = config.make()
    restored.load_state_dict(source.state_dict())
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(4)
    restored.initialize(model, reset=True)
    state = restored.state_dict()
    shadow = state.get("shadow_model", state.get("shadow_params"))
    assert shadow is not None
    assert shadow.keys() == model.state_dict().keys()
    for name, value in model.state_dict().items():
        assert torch.equal(shadow[name], value)
    assert (restored.global_step, restored.local_step) == (0, 0)


def _source_order_update(shadow: Tensor, live: Tensor, decay: float) -> None:
    """Apply the source multiply/add expression without in-place reordering."""
    shadow.copy_((1 - decay) * live + decay * shadow)


def test_ema_accepts_an_explicit_update_expression() -> None:
    """An injected expression controls shadow arithmetic while seeding stays."""
    model = nn.Linear(2, 3)
    ema = EMA.Config(decay=0.25, update_fn=_source_order_update).make()
    ema.initialize(model)
    assert ema.shadow_model is not None
    shadow = cast(nn.Linear, ema.shadow_model)
    expected = shadow.weight.detach().clone()
    live = torch.arange(6, dtype=model.weight.dtype).reshape_as(model.weight)
    with torch.no_grad():
        model.weight.copy_(live)
    expected.copy_((1 - 0.25) * live + 0.25 * expected)

    ema(model)

    assert torch.equal(shadow.weight, expected)


def test_ema_respects_update_after_step() -> None:
    model = nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema = EMA.Config(decay=0.5, update_after_step=1).make()

    with torch.no_grad():
        model.weight.fill_(3.0)
    ema(model)
    # Initial call: lazy init, no update due to update_after_step=1.
    assert ema.shadow_model is not None
    shadow = cast(nn.Linear, ema.shadow_model)
    torch.testing.assert_close(shadow.weight, torch.full_like(model.weight, 3.0))

    ema(model)
    # Second call: still no update; counter advances to threshold.
    torch.testing.assert_close(shadow.weight, torch.full_like(model.weight, 3.0))


def test_ema_copies_buffers_when_track_buffers_true() -> None:
    """Default ``track_buffers=True`` copies buffers verbatim (no lerp)."""
    model = nn.BatchNorm1d(2)
    assert model.running_mean is not None
    with torch.no_grad():
        model.weight.fill_(2.0)
        model.running_mean.fill_(0.5)
    ema = EMA.Config(decay=0.5).make()
    ema(model)
    with torch.no_grad():
        model.running_mean.fill_(4.5)
    ema(model)
    assert ema.shadow_model is not None
    assert isinstance(ema.shadow_model, nn.BatchNorm1d)
    assert ema.shadow_model.running_mean is not None
    torch.testing.assert_close(
        ema.shadow_model.running_mean,
        torch.full_like(model.running_mean, 4.5),
    )


@pytest.mark.parametrize(("decay", "delta"), [(0.0, 6), (0.5, 3.875), (1.0, 0)])
def test_persistent_state_policy_averages_float_state_and_copies_integers(
    decay: float,
    delta: float,
) -> None:
    model = nn.Sequential(nn.Linear(2, 3), nn.BatchNorm1d(3))
    model.register_parameter(
        "discrete",
        nn.Parameter(torch.arange(4), requires_grad=False),
    )
    model[0].register_buffer("derived", torch.arange(5).float(), persistent=False)
    model[0].requires_grad_(False)
    with torch.no_grad():
        for value in model.state_dict().values():
            if value.is_floating_point():
                value.copy_(torch.arange(value.numel()).reshape(value.shape) / 8)
    initial = {name: value.clone() for name, value in model.state_dict().items()}
    config = EMA.Config()
    config.decay = decay
    config.select = everything
    config.update_fn = ema_module.average_floating_state
    config.buffer_update_fn = ema_module.average_persistent_buffers
    ema = config.make()
    ema.initialize(model)
    shadow = ema.shadow_model
    assert shadow is not None
    assert shadow is not model
    assert not shadow.training
    assert all(not parameter.requires_grad for parameter in shadow.parameters())
    assert any(parameter.requires_grad for parameter in model.parameters())
    for step in range(1, 4):
        with torch.no_grad():
            for value in model.state_dict().values():
                value.add_(step)
            model.get_buffer("0.derived").add_(step)
        ema(model)
    for name, value in shadow.state_dict().items():
        assert torch.equal(
            value,
            initial[name] + (delta if value.is_floating_point() else 6),
        )
    assert torch.equal(shadow.get_buffer("0.derived"), torch.arange(5).float())
    assert torch.equal(model.get_buffer("0.derived"), torch.arange(5).float() + 6)
    assert model.training
    assert (ema.global_step, ema.local_step) == (3, 3)


# -- TRM-style: parameter-only shadow -----------------------------------------


def test_ema_track_buffers_false_skips_buffers() -> None:
    """With ``track_buffers=False`` buffers are not propagated on update.

    Demonstrated by mutating the live buffer AFTER lazy-init and
    confirming the shadow does NOT follow.
    """
    model = nn.BatchNorm1d(2)
    assert model.running_mean is not None
    ema = EMA.Config(decay=0.5, track_buffers=False).make()
    ema(model)  # lazy-init shadow.
    assert ema.shadow_model is not None
    shadow_bn = cast(nn.BatchNorm1d, ema.shadow_model)
    assert shadow_bn.running_mean is not None
    snapshot = shadow_bn.running_mean.detach().clone()

    with torch.no_grad():
        model.running_mean.fill_(7.0)
    ema(model)
    torch.testing.assert_close(shadow_bn.running_mean, snapshot)


# -- apply_to context manager -------------------------------------------------


def test_ema_apply_to_swaps_params_and_restores() -> None:
    model = nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema = EMA.Config(decay=0.0).make()  # `shadow` := live at first call.
    ema(model)
    with torch.no_grad():
        model.weight.fill_(7.0)

    pre = model.weight.detach().clone()
    with ema.apply_to(model):
        # Inside: model's weight is shadow's value (1.0).
        torch.testing.assert_close(model.weight, torch.full_like(model.weight, 1.0))
    # After: model restored to 7.0.
    torch.testing.assert_close(model.weight, pre)


@pytest.mark.parametrize("shadow_kind", ["module", "param_dict"])
def test_ema_apply_to_swaps_averaged_buffers_and_restores(
    shadow_kind: Literal["module", "param_dict"],
) -> None:
    model = nn.BatchNorm1d(2)
    assert model.running_mean is not None
    config = EMA.Config(decay=0.0)
    config.shadow_kind = shadow_kind
    config.buffer_update_fn = ema_module.average_persistent_buffers
    ema = config.make()
    ema(model)
    with torch.no_grad():
        model.running_mean.fill_(9.0)
    with ema.apply_to(model):
        torch.testing.assert_close(model.running_mean, torch.zeros(2))
    torch.testing.assert_close(model.running_mean, torch.full((2,), 9.0))


def test_ema_apply_to_does_not_swap_buffers() -> None:
    """``apply_to`` must leave buffers at live-model values."""
    model = nn.BatchNorm1d(2)
    assert model.running_mean is not None
    with torch.no_grad():
        model.running_mean.fill_(0.5)
    ema = EMA.Config(decay=0.0).make()
    ema(model)
    with torch.no_grad():
        model.running_mean.fill_(9.0)
    with ema.apply_to(model):
        # Inside: buffer must still be the live value, not shadowed.
        assert model.running_mean is not None
        torch.testing.assert_close(
            model.running_mean,
            torch.full_like(model.running_mean, 9.0),
        )


def test_ema_apply_to_uses_preallocated_backup() -> None:
    """``apply_to`` reuses pre-allocated backup buffers across calls.

    Verifies by capturing the backup tensors' storage pointers after
    lazy init and confirming they don't change after subsequent
    ``apply_to`` calls (no fresh allocations).
    """
    model = nn.Linear(4, 4)
    ema = EMA.Config(decay=0.0).make()
    ema(model)  # Lazy init populates EMA._backup.
    backup_ptrs_before = {name: t.data_ptr() for name, t in ema._backup.items()}
    assert backup_ptrs_before, "backup buffers should be pre-allocated"

    for _ in range(3):
        with ema.apply_to(model):
            pass

    backup_ptrs_after = {name: t.data_ptr() for name, t in ema._backup.items()}
    assert backup_ptrs_after == backup_ptrs_before, (
        "apply_to re-allocated backup buffers"
    )


# -- select -------------------------------------------------------------------


def test_ema_select_excludes_matching_params() -> None:
    """``select`` returning False excludes the param from the shadow."""
    model = nn.Sequential(
        nn.Linear(2, 2),  # Named "0"
        nn.Linear(2, 2),  # Named "1"
    )

    ema = EMA.Config(decay=0.0, select=complement(matching("1."))).make()
    ema(model)
    # Mutate the excluded layer's weights; EMA should not track.
    layer_1_live = model[1]
    with torch.no_grad():
        layer_1_live.weight.fill_(9.0)
    ema(model)
    # Shadow's layer-1 weight stays at its initial value (whatever init was).
    # Concretely: shadow_model[1].weight must NOT equal 9.0.
    assert ema.shadow_model is not None
    shadow_weight = dict(ema.shadow_model.named_parameters())["1.weight"]
    diff = (shadow_weight - layer_1_live.weight).abs().max().item()
    assert diff > 0.0, "select did not exclude layer 1"


# -- everything ---------------------------------------------------------------


def test_ema_everything_averages_frozen_parameters() -> None:
    """``everything`` averages a frozen parameter; the default skips it."""
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    model.weight.requires_grad_(False)
    tracked = EMA.Config(decay=0.5, select=everything).make()
    skipped = EMA.Config(decay=0.5).make()
    for ema in (tracked, skipped):
        ema(model)
    # Moved by hand: nothing trains a frozen parameter, but a recipe that
    # averages every ``named_parameter`` still lerps toward its live value.
    with torch.no_grad():
        model.weight.fill_(3.0)
    for ema in (tracked, skipped):
        ema(model)
    assert tracked.shadow_model is not None
    assert skipped.shadow_model is not None
    averaged = dict(tracked.shadow_model.named_parameters())["weight"]
    untouched = dict(skipped.shadow_model.named_parameters())["weight"]
    assert torch.equal(averaged, torch.full_like(model.weight, 2.0))
    assert torch.equal(untouched, torch.full_like(model.weight, 1.0))


# -- state_dict independence (REAL-6 carryover) -------------------------------


def test_ema_state_dict_returns_independent_tensors() -> None:
    model = nn.Linear(1, 1)
    ema = EMA.Config().make()
    ema(model)  # Lazy init shadow.
    state = ema.state_dict()
    # state["shadow_model"] is a state_dict (mapping); each tensor must be
    # an independent clone of the live shadow_model's parameter storage.
    assert ema.shadow_model is not None
    live_state = ema.shadow_model.state_dict()
    assert "shadow_model" in state
    for name, value in state["shadow_model"].items():
        live = live_state[name]
        assert value.data_ptr() != live.data_ptr(), (
            f"state_dict()[shadow_model][{name}] aliases live shadow"
        )


def test_ema_two_instances_loaded_from_one_state_are_independent() -> None:
    model = nn.Linear(1, 1)
    src = EMA.Config().make()
    src(model)
    state = src.state_dict()

    a = EMA.Config().make()
    b = EMA.Config().make()
    a(model)  # Init structure.
    b(model)
    a.load_state_dict(state)
    b.load_state_dict(state)

    assert a.shadow_model is not None
    assert b.shadow_model is not None
    a_state = a.shadow_model.state_dict()
    b_state = b.shadow_model.state_dict()
    for name in a_state:
        assert a_state[name].data_ptr() != b_state[name].data_ptr(), (
            f"a.shadow_model[{name}] aliases b.shadow_model[{name}]"
        )


# -- config defaults ---------------------------------------------------------


def test_ema_config_make() -> None:
    ema = EMA.Config(decay=0.25).make()
    assert ema.decay == 0.25


def test_ema_config_defaults() -> None:
    cfg = EMA.Config()
    assert cfg.track_buffers is True
    assert cfg.decay == 0.9999
    assert cfg.update_after_step == 0
    assert cfg.update_every == 1


# -- Regression tests (Issue#286 EMA group) ----------------------------------


def test_ema_state_dict_preserves_metadata() -> None:
    """T-002: state_dict must preserve ``_metadata`` for versioned load."""
    model = nn.Linear(2, 2)
    ema = EMA.Config().make()
    ema(model)  # Lazy init shadow.

    state = ema.state_dict()
    assert "shadow_model" in state
    shadow_sd = cast(_StateDict, state["shadow_model"])

    # nn.Module.state_dict attaches _metadata used by load_state_dict
    # (module-version hooks). Round-tripping through a plain dict drops it.
    assert hasattr(shadow_sd, "_metadata"), (
        "EMA.state_dict() dropped shadow_model _metadata"
    )
    assert ema.shadow_model is not None
    source_sd = cast(_StateDict, ema.shadow_model.state_dict())
    assert shadow_sd._metadata == source_sd._metadata


def test_ema_module_shadow_resumes_through_the_checkpointer(tmp_path: Path) -> None:
    model = nn.Linear(2, 3)
    ema = EMA.Config(decay=0.5).make()
    ema(model)
    with torch.no_grad():
        model.weight.add_(1.0)
    ema(model)
    Checkpointer.Config(working_dir=str(tmp_path)).make().save(ema, step=4)

    restored = EMA.Config(decay=0.5).make()
    assert (
        Checkpointer.Config(working_dir=str(tmp_path))
        .make()
        .load(restored, max_steps=4)
    )
    restored.initialize(nn.Linear(2, 3))

    assert ema.shadow_model is not None
    assert restored.shadow_model is not None
    expected = cast(_StateDict, ema.shadow_model.state_dict())
    restored_state = restored.state_dict()
    assert "shadow_model" in restored_state
    actual = cast(_StateDict, restored_state["shadow_model"])
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert torch.equal(actual[name], value), name
    assert actual._metadata == expected._metadata
    assert (restored.global_step, restored.local_step) == (2, 2)


def test_ema_apply_to_raises_on_missing_tracked_param() -> None:
    """T-003: a tracked param absent at swap time must not be silently skipped."""
    model = nn.Linear(2, 2)
    ema = EMA.Config(decay=0.0).make()
    ema(model)  # Lazy init; tracks weight + bias.

    # Inject a phantom tracked name absent from both live and shadow.
    ema._tracked_names.add("nonexistent.weight")

    with pytest.raises((KeyError, RuntimeError)), ema.apply_to(model):
        pass


def test_ema_apply_to_rolls_back_on_mid_swap_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#338 regression: a mid-swap failure must leave the live model UN-swapped.

    The swap loop mutates live params in place. If the swap fails partway
    through, the params already swapped must be restored -- otherwise the live
    model is left partially EMA-swapped, silently corrupting subsequent
    training. Drive the shadow away from live, then force the SECOND swap to
    raise (after the first param is already swapped) and assert every param is
    bit-for-bit its pre-swap LIVE value.
    """
    model = nn.Linear(3, 3, bias=True)
    ema = EMA.Config(decay=0.5, shadow_kind="param_dict").make()
    ema(model)  # Lazy init seeds shadow at current weights.
    # Mutate live so shadow != live: a leaked swap would be detectable.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(5.0)

    pre = {name: p.detach().clone() for name, p in model.named_parameters()}

    # Force the second swap to raise, guaranteeing the first param is already
    # swapped when the failure occurs (deterministic regardless of set order).
    real_shadow_param = ema._shadow_param
    calls = {"n": 0}

    def failing_shadow_param(name: str) -> Tensor:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("forced mid-swap failure")
        return real_shadow_param(name)

    monkeypatch.setattr(ema, "_shadow_param", failing_shadow_param)

    with pytest.raises(RuntimeError), ema.apply_to(model):
        pass

    # Every param must be restored to its pre-swap live value (no param left
    # holding a shadow value).
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, pre[name], rtol=0, atol=0)


# -- param-dict (name-keyed) shadow: FSDP/DTensor-survivable ------------------


def test_ema_param_dict_lerps_after_warmup() -> None:
    """param_dict mode lerps tracked params the same as module mode."""
    model = nn.Linear(1, 1, bias=True)
    assert model.bias is not None
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.fill_(0.0)
    ema = EMA.Config(decay=0.5, shadow_kind="param_dict").make()

    ema(model)  # Lazy init seeds shadow at current params.
    assert ema.shadow_model is None, "param_dict mode must not clone a module"
    torch.testing.assert_close(
        ema.shadow_params["weight"],
        torch.full_like(model.weight, 1.0),
    )

    with torch.no_grad():
        model.weight.fill_(3.0)
    ema(model)
    # Shadow = 0.5*1 + 0.5*3 = 2.0.
    torch.testing.assert_close(
        ema.shadow_params["weight"],
        torch.full_like(model.weight, 2.0),
    )


def test_ema_param_dict_apply_to_swaps_and_restores() -> None:
    """param_dict mode's apply_to swaps shadow values in and restores."""
    model = nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema = EMA.Config(decay=0.0, shadow_kind="param_dict").make()
    ema(model)
    with torch.no_grad():
        model.weight.fill_(7.0)

    pre = model.weight.detach().clone()
    with ema.apply_to(model):
        torch.testing.assert_close(model.weight, torch.full_like(model.weight, 1.0))
    torch.testing.assert_close(model.weight, pre)


def test_ema_param_dict_excludes_buffers() -> None:
    """param_dict mode never shadows parameters that are buffers."""
    model = nn.BatchNorm1d(2)
    ema = EMA.Config(decay=0.5, shadow_kind="param_dict").make()
    ema(model)
    # running_mean / running_var are buffers, not parameters: absent from shadow.
    assert "running_mean" not in ema.shadow_params
    assert "running_var" not in ema.shadow_params
    assert "weight" in ema.shadow_params


def test_ema_param_dict_round_trips_under_dtensor(single_rank_group: None) -> None:
    """param_dict shadow clones LOCAL shards (no module deepcopy) for DTensor.

    A deepcopy-clone shadow breaks under ``fully_shard``; the param-dict
    shadow must clone ``param.detach()`` (the local shard) and round-trip.
    """
    del single_rank_group
    mesh = init_device_mesh("cpu", (1,))

    model = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.arange(6, dtype=torch.float32).reshape(2, 3))
        model.weight = nn.Parameter(distribute_tensor(model.weight, mesh, [Shard(0)]))

    ema = EMA.Config(decay=0.5, shadow_kind="param_dict").make()
    ema(model)  # Must NOT deepcopy the sharded module.
    shadow = ema.shadow_params["weight"]
    assert isinstance(shadow, DTensor)
    live = model.weight
    assert isinstance(live, DTensor)
    # Shadow holds a DTensor cloned from the local shard; values match live.
    torch.testing.assert_close(shadow.to_local(), live.to_local())

    with torch.no_grad():
        model.weight.copy_(torch.full_like(model.weight, 8.0))
    ema(model)
    # 0.5*orig + 0.5*8 elementwise.
    expected = 0.5 * torch.arange(6, dtype=torch.float32).reshape(2, 3) + 4.0
    torch.testing.assert_close(shadow.to_local(), expected)


# -- warmup-seed --------------------------------------------------------------


def test_ema_warmup_seed_copies_live_at_boundary() -> None:
    """warmup_seed copies live weights AT the warmup boundary before averaging.

    Without seeding, the shadow holds the (stale) values captured at the
    first call. With seeding, the shadow is reset to the live weights at
    the warmup boundary, then averaging begins.
    """
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema = EMA.Config(
        decay=0.5,
        shadow_kind="param_dict",
        update_after_step=2,
        warmup_seed=True,
    ).make()

    ema(model)  # `step` 0: warmup, shadow seeded at 1.0.
    with torch.no_grad():
        model.weight.fill_(5.0)
    ema(model)  # `step` 1: warmup.
    with torch.no_grad():
        model.weight.fill_(9.0)
    ema(model)  # `step` 2: boundary -> seed shadow to live (9.0), no lerp yet.
    torch.testing.assert_close(
        ema.shadow_params["weight"],
        torch.full_like(model.weight, 9.0),
    )

    with torch.no_grad():
        model.weight.fill_(11.0)
    ema(model)  # `step` 3: lerp 0.5*9 + 0.5*11 = 10.0.
    torch.testing.assert_close(
        ema.shadow_params["weight"],
        torch.full_like(model.weight, 10.0),
    )


def test_ema_no_warmup_seed_keeps_initial_shadow() -> None:
    """Without warmup_seed the boundary lerps against the first-call shadow."""
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema = EMA.Config(
        decay=0.5,
        shadow_kind="param_dict",
        update_after_step=1,
        warmup_seed=False,
    ).make()

    ema(model)  # `step` 0: warmup, shadow = 1.0.
    with torch.no_grad():
        model.weight.fill_(3.0)
    ema(model)  # `step` 1: boundary, lerp 0.5*1 + 0.5*3 = 2.0.
    torch.testing.assert_close(
        ema.shadow_params["weight"],
        torch.full_like(model.weight, 2.0),
    )


# -- Karras / step-warmup decay schedule --------------------------------------


def test_ema_karras_decay_grows_with_step() -> None:
    """Karras schedule: effective decay = min(decay, (1+t)/(10+t)) per step.

    Hand-computed against the live update. ``t`` is the post-warmup local
    step index used in the averaging call (0-based).
    """
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(0.0)
    ema = EMA.Config(
        decay=0.99,
        shadow_kind="param_dict",
        decay_schedule=karras_decay,
    ).make()

    # Reference mirrors the implementation op sequence (mul_ then add_) so
    # the comparison is bit-for-bit against the hand-derived karras decays.
    # With update_after_step=0 the first call IS averaging step t=0
    # (decay 1/10) against live=0.0 -> shadow stays 0.0, local_step -> 1.
    ref = torch.zeros_like(model.weight)
    ema(model)  # Averaging step t=0: eff = 1/10, live 0.0 -> shadow 0.0.
    ref.mul_(1 / 10).add_(model.weight.detach(), alpha=1 - 1 / 10)
    torch.testing.assert_close(ema.shadow_params["weight"], ref, rtol=0, atol=0)

    # Averaging step t=1: eff = min(0.99, 2/11) = 2/11.
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema(model)
    ref.mul_(2 / 11).add_(model.weight.detach(), alpha=1 - 2 / 11)
    torch.testing.assert_close(ema.shadow_params["weight"], ref, rtol=0, atol=0)

    # Averaging step t=2: eff = min(0.99, 3/12) = 3/12.
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema(model)
    ref.mul_(3 / 12).add_(model.weight.detach(), alpha=1 - 3 / 12)
    torch.testing.assert_close(ema.shadow_params["weight"], ref, rtol=0, atol=0)


def test_ema_karras_resume_continues_the_ramp() -> None:
    """A resumed karras run must average as if never interrupted.

    The schedule reads ``local_step``; omitting it from the checkpoint
    restarts the ramp and diverges the shadow.
    """

    def advance(ema: EMA, model: nn.Linear, values: list[float]) -> None:
        for value in values:
            with torch.no_grad():
                model.weight.fill_(value)
            ema(model)

    model = nn.Linear(1, 1, bias=False)
    uninterrupted = EMA.Config(
        decay=0.99,
        shadow_kind="param_dict",
        decay_schedule=karras_decay,
    ).make()
    advance(uninterrupted, model, [0.0, 1.0, 2.0, 3.0])

    source = EMA.Config(
        decay=0.99,
        shadow_kind="param_dict",
        decay_schedule=karras_decay,
    ).make()
    advance(source, model, [0.0, 1.0, 2.0])
    resumed = EMA.Config(
        decay=0.99,
        shadow_kind="param_dict",
        decay_schedule=karras_decay,
    ).make()
    resumed.load_state_dict(source.state_dict())
    advance(resumed, model, [3.0])

    torch.testing.assert_close(
        resumed.shadow_params["weight"],
        uninterrupted.shadow_params["weight"],
        rtol=0,
        atol=0,
    )


def test_ema_rejects_a_schedule_outside_the_unit_interval() -> None:
    """A decay above 1 extrapolates the shadow instead of averaging it.

    ``decay`` is validated to ``[0, 1]``, but the schedule's result is what
    the lerp uses.
    """

    def overshoot(decay: float, step: int) -> float:
        del decay, step
        return 2.0

    model = nn.Linear(1, 1, bias=False)
    ema = EMA.Config(
        decay=0.9,
        shadow_kind="param_dict",
        decay_schedule=overshoot,
    ).make()

    with pytest.raises(ValueError, match="decay"):
        ema(model)


def test_ema_karras_schedule_helper_values() -> None:
    """The schedule helper returns hand-computed effective decay values."""
    ema = EMA.Config(decay=0.999, decay_schedule=karras_decay).make()
    assert ema.effective_decay(0) == pytest.approx(1 / 10)
    assert ema.effective_decay(5) == pytest.approx(6 / 15)
    assert ema.effective_decay(90) == pytest.approx(91 / 100)
    # Caps at the configured decay.
    assert ema.effective_decay(1_000_000) == pytest.approx(0.999)


def test_ema_constant_schedule_ignores_step() -> None:
    """Default constant schedule returns the configured decay at every step."""
    ema = EMA.Config(decay=0.9).make()
    assert ema.effective_decay(0) == pytest.approx(0.9)
    assert ema.effective_decay(10_000) == pytest.approx(0.9)


# -- param-dict state_dict round-trip -----------------------------------------


def test_ema_param_dict_state_dict_round_trips() -> None:
    """param_dict mode checkpoints name-keyed shadow and reloads cleanly."""
    model = nn.Linear(2, 2)
    src = EMA.Config(decay=0.5, shadow_kind="param_dict").make()
    src(model)
    with torch.no_grad():
        model.weight.fill_(4.0)
    src(model)
    state = src.state_dict()

    dst = EMA.Config(decay=0.5, shadow_kind="param_dict").make()
    dst(model)
    dst.load_state_dict(state)
    for name, value in src.shadow_params.items():
        torch.testing.assert_close(dst.shadow_params[name], value)
        # Independent storage.
        assert dst.shadow_params[name].data_ptr() != value.data_ptr()


def test_ema_param_dict_load_before_init_is_immediately_queryable() -> None:
    """load_state_dict on a FRESH.

    Uninitialized) param_dict EMA populates the shadow at once -- no first ``__call__``
    required.

        Regression for the resume bug: the load used to defer a param_dict shadow
        into pending state until the next update, so ``shadow_params`` was EMPTY
        right after a resume. Eval-on-resume (which reads the shadow before any
        training step) then saw nothing. A param_dict shadow is self-describing, so
        it must be adopted directly on load.
    """
    model = nn.Linear(2, 2)
    src = EMA.Config(decay=0.5, shadow_kind="param_dict").make()
    src(model)
    with torch.no_grad():
        model.weight.fill_(4.0)
    src(model)
    state = src.state_dict()

    # Fresh EMA, never called -> uninitialized. Load must populate immediately.
    dst = EMA.Config(decay=0.5, shadow_kind="param_dict").make()
    dst.load_state_dict(state)

    assert dst.shadow_params, "shadow empty after load (deferred until first step?)"
    assert dst.shadow_params.keys() == src.shadow_params.keys()
    for name, value in src.shadow_params.items():
        torch.testing.assert_close(dst.shadow_params[name], value)

    # A subsequent update continues the RESTORED moving average rather than
    # re-cloning the live weights: shadow := loaded*decay + live*(1-decay).
    loaded = {n: t.detach().clone() for n, t in dst.shadow_params.items()}
    with torch.no_grad():
        model.weight.fill_(10.0)
    live = {n: t.detach().clone() for n, t in model.named_parameters()}
    dst(model)
    for name, prev in loaded.items():
        expected = prev * 0.5 + live[name] * 0.5
        torch.testing.assert_close(dst.shadow_params[name], expected)


def test_ema_param_dict_apply_to_after_load_before_init_swaps_shadow() -> None:
    """Eval-only resume swaps a restored param_dict shadow before any update."""
    source_model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        source_model.weight.fill_(1.0)
    src = EMA.Config(decay=0.0, shadow_kind="param_dict").make()
    src(source_model)
    with torch.no_grad():
        source_model.weight.fill_(4.0)
    src(source_model)
    state = src.state_dict()

    eval_model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        eval_model.weight.fill_(10.0)
    dst = EMA.Config(decay=0.5, shadow_kind="param_dict").make()
    dst.load_state_dict(state)

    with dst.apply_to(eval_model):
        torch.testing.assert_close(
            eval_model.weight,
            torch.full_like(eval_model.weight, 4.0),
        )
    torch.testing.assert_close(
        eval_model.weight,
        torch.full_like(eval_model.weight, 10.0),
    )


def test_ema_module_apply_to_after_load_before_init_swaps_shadow() -> None:
    """Eval-only resume swaps a restored module shadow before any update."""
    source_model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        source_model.weight.fill_(1.0)
    src = EMA.Config(decay=0.0, shadow_kind="module").make()
    src(source_model)
    with torch.no_grad():
        source_model.weight.fill_(4.0)
    src(source_model)
    state = src.state_dict()

    eval_model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        eval_model.weight.fill_(10.0)
    dst = EMA.Config(decay=0.5, shadow_kind="module").make()
    dst.load_state_dict(state)

    with dst.apply_to(eval_model):
        torch.testing.assert_close(
            eval_model.weight,
            torch.full_like(eval_model.weight, 4.0),
        )
    torch.testing.assert_close(
        eval_model.weight,
        torch.full_like(eval_model.weight, 10.0),
    )


@pytest.mark.gpu_torch_cuda
@pytest.mark.usefixtures("warm_device_kernels")
def test_ema_loaded_shadow_moves_to_live_param_device() -> None:
    """A shadow restored on the wrong device re-devices to the live params.

    Regression for the multi-rank resume crash: a checkpoint is saved by rank 0
    (shadow on ``cuda:0``), and ``torch.load`` without remapping restores that
    device on EVERY rank. Rank 4's first EMA update then mixes ``cuda:0``
    shadow tensors with ``cuda:4`` live params and raises a cross-device
    RuntimeError. The lazy-init of a loaded shadow must re-device each tensor
    to its live counterpart.

    The checkpoint is built on the CPU and the live model on ``best_device()``,
    so the two differ whenever an accelerator exists. On a CPU-only host both
    sides are the CPU and the device assertion holds trivially.
    """
    cpu_model = nn.Linear(2, 2)
    src = EMA.Config(decay=0.5, shadow_kind="param_dict").make()
    src(cpu_model)
    state = src.state_dict()  # `shadow` tensors live on CPU.

    live_model = nn.Linear(2, 2).to(best_device())
    dst = EMA.Config(decay=0.5, shadow_kind="param_dict").make()
    dst.load_state_dict(state)

    # First update must not raise a cross-device error and must land the
    # shadow on the live device.
    dst(live_model)
    for name, tensor in dst.shadow_params.items():
        assert tensor.device == live_model.get_parameter(name).device


# -- bit-for-bit regression: constant-decay CLONE path unchanged --------------


def test_ema_clone_path_bit_for_bit_default_config() -> None:
    """INVARIANT: default (module clone, constant decay) shadow is unchanged.

    Drives ten updates with deterministic params and asserts the shadow
    values match the closed-form constant-decay EMA bit-for-bit. Guards
    against the param-dict/karras/warmup additions altering the default.
    """
    torch.manual_seed(0)
    model = nn.Linear(3, 3)
    ema = EMA.Config().make()  # All defaults: module clone, decay=0.9999.

    ema(model)  # Seed.
    assert ema.shadow_model is not None
    shadow = cast(nn.Linear, ema.shadow_model)
    expected = shadow.weight.detach().clone()
    decay = 0.9999
    for k in range(1, 11):
        with torch.no_grad():
            model.weight.copy_(torch.full_like(model.weight, float(k)))
        ema(model)
        # Mirror the implementation's exact op sequence (mul_ then add_)
        # so the comparison is bit-for-bit, not algebraically rearranged.
        expected.mul_(decay).add_(model.weight.detach(), alpha=1 - decay)
        torch.testing.assert_close(shadow.weight, expected, rtol=0, atol=0)


# -- NoEMA uniform interface --------------------------------------------------


def test_no_ema_state_dict_round_trips_counters() -> None:
    ema = NoEMA()
    assert ema.shadow_model is None
    assert ema.global_step == 0
    assert ema.local_step == 0
    assert ema.state_dict() == {"global_step": 0, "local_step": 0}

    ema.load_state_dict({"global_step": 8})
    assert ema.state_dict() == {"global_step": 8, "local_step": 0}
    ema.load_state_dict({"global_step": 12, "local_step": 3})
    assert ema.state_dict() == {"global_step": 12, "local_step": 3}


def test_clone_plain_module_state_without_metadata() -> None:
    source = {"weight": torch.tensor([2.0, 3.0])}
    cloned = _clone_module_state(source)
    assert torch.equal(cloned["weight"], source["weight"])
    assert cloned["weight"].data_ptr() != source["weight"].data_ptr()
    assert not hasattr(cloned, "_metadata")


def test_no_ema_apply_to_is_noop() -> None:
    """NoEMA.apply_to yields without swapping any weights."""
    model = nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.fill_(3.0)
    ema = NoEMA()
    ema(model)
    pre = model.weight.detach().clone()
    with ema.apply_to(model):
        torch.testing.assert_close(model.weight, pre)
    torch.testing.assert_close(model.weight, pre)


def test_ema_update_every_skips_off_cycle_calls() -> None:
    """Only every Nth post-warmup call lerps; the others just count."""
    model = nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema = EMA.Config(decay=0.5, update_every=2, shadow_kind="param_dict").make()
    ema(model)  # Call 0: lerps against itself, shadow 1.0.
    with torch.no_grad():
        model.weight.fill_(3.0)
    ema(model)  # Call 1: off-cycle, shadow untouched.
    torch.testing.assert_close(ema.shadow_params["weight"], torch.ones(3, 2))
    assert (ema.global_step, ema.local_step) == (2, 1)
    ema(model)  # Call 2: 0.5 * 1 + 0.5 * 3.
    torch.testing.assert_close(ema.shadow_params["weight"], torch.full((3, 2), 2.0))


def test_ema_update_cadence_starts_at_the_warmup_boundary() -> None:
    model = nn.Linear(2, 3, bias=False)
    config = EMA.Config()
    config.decay = 0.5
    config.update_after_step = 1
    config.update_every = 3
    config.shadow_kind = "param_dict"
    ema = config.make()

    for live, expected in [
        (1.0, 1.0),
        (5.0, 3.0),
        (9.0, 3.0),
        (13.0, 3.0),
        (17.0, 10.0),
    ]:
        with torch.no_grad():
            model.weight.fill_(live)
        ema(model)
        assert torch.equal(
            ema.shadow_params["weight"],
            torch.full_like(model.weight, expected),
        )
    assert (ema.global_step, ema.local_step) == (5, 2)


def test_ema_warmup_seed_averages_persistent_buffers_with_configured_decay() -> None:
    model = nn.BatchNorm1d(2)
    config = EMA.Config()
    config.decay = 0.5
    config.update_after_step = 1
    config.warmup_seed = True
    config.buffer_update_fn = ema_module.average_persistent_buffers
    ema = config.make()
    ema(model)
    with torch.no_grad():
        model.get_buffer("running_mean").fill_(8.0)
    ema(model)

    assert ema.shadow_model is not None
    assert torch.equal(
        ema.shadow_model.get_buffer("running_mean"),
        torch.full((2,), 4.0),
    )
    assert torch.equal(model.get_buffer("running_mean"), torch.full((2,), 8.0))
    assert (ema.global_step, ema.local_step) == (2, 1)


def test_ema_before_first_update_is_a_noop_and_saves_counters_only() -> None:
    model = nn.Linear(2, 3)
    with torch.no_grad():
        model.weight.fill_(4.0)
    ema = EMA.Config().make()

    with ema.apply_to(model):
        torch.testing.assert_close(model.weight, torch.full((3, 2), 4.0))

    assert ema.shadow_params == {}
    assert ema.state_dict() == {"global_step": 0, "local_step": 0}


def test_ema_param_dict_load_into_initialized_copies_buffers() -> None:
    """Loading into an initialized param_dict EMA overwrites shadow buffers too."""
    src = EMA.Config(decay=0.0, shadow_kind="param_dict").make()
    source_model = nn.BatchNorm1d(2)
    assert source_model.running_mean is not None
    with torch.no_grad():
        source_model.running_mean.fill_(6.0)
    src(source_model)

    dst = EMA.Config(decay=0.0, shadow_kind="param_dict").make()
    dst(nn.BatchNorm1d(2))
    dst.load_state_dict(src.state_dict())

    torch.testing.assert_close(
        dst._shadow_buffers["running_mean"],
        torch.full((2,), 6.0),
    )


def test_ema_loads_a_checkpoint_from_before_local_steps_and_buffers() -> None:
    weight = torch.arange(6.0).reshape(3, 2)
    ema = EMA.Config(shadow_kind="param_dict").make()
    ema.load_state_dict({"global_step": 4, "shadow_params": {"weight": weight}})
    assert (ema.global_step, ema.local_step) == (4, 0)
    assert ema.shadow_params.keys() == {"weight"}
    assert torch.equal(ema.shadow_params["weight"], weight)


@pytest.mark.parametrize("shadow_kind", ["module", "param_dict"])
def test_ema_saves_a_loaded_shadow_before_the_first_update(
    shadow_kind: Literal["module", "param_dict"],
) -> None:
    config = EMA.Config(shadow_kind=shadow_kind)
    source, resumed, resumed_again = config.make(), config.make(), config.make()
    model = nn.BatchNorm1d(2)
    model.weight.data = torch.randn(2)
    source(model)
    resumed.load_state_dict(source.state_dict())
    resumed_again.load_state_dict(resumed.state_dict())
    torch.testing.assert_close(
        resumed_again.state_dict(),
        source.state_dict(),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize("shadow_kind", ["module", "param_dict"])
def test_ema_load_without_a_shadow_drops_the_one_loaded_before(
    shadow_kind: Literal["module", "param_dict"],
    initialized: bool,
) -> None:
    config = EMA.Config(shadow_kind=shadow_kind)
    source, ema = config.make(), config.make()
    source(nn.Linear(2, 3))
    ema.load_state_dict(source.state_dict())
    if initialized:
        ema.initialize(nn.Linear(2, 3))
    ema.load_state_dict({"global_step": 4})
    assert ema.state_dict() == {"global_step": 4, "local_step": 0}

    model = nn.Linear(2, 3)
    weight = model.weight.detach().clone()
    with ema.apply_to(model):
        assert torch.equal(model.weight, weight)
    ema(model)
    with ema.apply_to(model):
        torch.testing.assert_close(model.weight, weight)


@pytest.mark.parametrize("shadow_kind", ["module", "param_dict"])
def test_ema_load_without_a_shadow_releases_the_tensors_held(
    shadow_kind: Literal["module", "param_dict"],
) -> None:
    ema = EMA.Config(shadow_kind=shadow_kind).make()
    ema(nn.BatchNorm1d(2))
    held = _held_tensors(ema)
    assert held
    ema.load_state_dict({"global_step": 4})
    assert [tensor for tensor in held if tensor() is not None] == []


def _held_tensors(ema: EMA) -> list[weakref.ref[Tensor]]:
    """Refer weakly to every tensor in a field of ``ema``."""
    held: list[weakref.ref[Tensor]] = []
    for value in cast(Mapping[str, object], vars(ema)).values():
        if isinstance(value, nn.Module):
            held.extend(map(weakref.ref, value.state_dict(keep_vars=True).values()))
        elif isinstance(value, dict):
            entries = cast(Mapping[str, object], value).values()
            held.extend(weakref.ref(v) for v in entries if isinstance(v, Tensor))
    return held


def test_ema_recovers_from_a_loaded_shadow_that_does_not_fit() -> None:
    model = nn.Linear(2, 3)
    source, misfit, restored = (EMA.Config().make() for _ in range(3))
    source(model)
    misfit(nn.Linear(4, 5))
    restored.load_state_dict(misfit.state_dict())
    with pytest.raises(RuntimeError, match="size mismatch"):
        restored.initialize(model)
    restored.load_state_dict(source.state_dict())
    with torch.no_grad():
        model.weight.zero_()
    restored.initialize(model)
    torch.testing.assert_close(restored.state_dict(), source.state_dict())


def test_ema_loaded_shadow_follows_the_live_models_device() -> None:
    source = EMA.Config(shadow_kind="param_dict").make()
    source.initialize(nn.BatchNorm1d(2))
    restored = EMA.Config(shadow_kind="param_dict").make()
    restored.load_state_dict(source.state_dict())
    restored.initialize(nn.BatchNorm1d(2, device="meta"))
    state = restored.state_dict()
    assert "shadow_params" in state
    assert "shadow_buffers" in state
    assert state["shadow_params"].keys() == {"weight", "bias"}
    assert "running_mean" in state["shadow_buffers"]
    for shadows in (state["shadow_params"], state["shadow_buffers"]):
        assert all(value.is_meta for value in shadows.values())


def test_ema_names_a_restored_parameter_the_live_model_lacks() -> None:
    source = EMA.Config(shadow_kind="param_dict").make()
    source.initialize(nn.Linear(2, 3))
    restored = EMA.Config(shadow_kind="param_dict").make()
    restored.load_state_dict(source.state_dict())
    with (
        pytest.raises(RuntimeError, match="'bias' is absent"),
        restored.apply_to(nn.Linear(2, 3, bias=False)),
    ):
        pytest.fail("Entered with half a shadow.")


def test_ema_keeps_a_restored_buffer_the_live_model_lacks() -> None:
    source_model = nn.BatchNorm1d(2)
    source_model.get_buffer("running_mean").fill_(6.0)
    source = EMA.Config(shadow_kind="param_dict").make()
    source.initialize(source_model)
    restored = EMA.Config(shadow_kind="param_dict").make()
    restored.load_state_dict(source.state_dict())
    restored(nn.BatchNorm1d(2, track_running_stats=False))
    state = restored.state_dict()
    assert "shadow_buffers" in state
    assert torch.equal(state["shadow_buffers"]["running_mean"], torch.full((2,), 6.0))


def test_ema_param_dict_without_track_buffers_checkpoints_none() -> None:
    config = EMA.Config(shadow_kind="param_dict")
    config.track_buffers = False
    ema = config.make()
    ema(nn.BatchNorm1d(2))
    state = ema.state_dict()
    assert "shadow_buffers" in state
    assert state["shadow_buffers"] == {}


@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize(
    ("saved", "configured"),
    [("module", "param_dict"), ("param_dict", "module")],
)
def test_ema_refuses_a_checkpoint_of_the_other_shadow_kind(
    saved: Literal["module", "param_dict"],
    configured: Literal["module", "param_dict"],
    initialized: bool,
) -> None:
    """Adopting neither shadow would silently average from the live weights."""
    source = EMA.Config(shadow_kind=saved).make()
    source(nn.Linear(2, 3))
    restored = EMA.Config(shadow_kind=configured).make()
    if initialized:
        restored.initialize(nn.Linear(2, 3))

    with pytest.raises(ValueError, match=f"shadow_kind='{saved}'"):
        restored.load_state_dict(source.state_dict())
    assert restored.global_step == 0


@pytest.mark.parametrize("decay", [-0.1, 1.5, math.nan, math.inf, -math.inf])
def test_ema_rejects_out_of_range_decay(decay: float) -> None:
    """#343: decay must lie in [0, 1]; an out-of-range lerp coefficient is a bug."""
    with pytest.raises(ValueError, match="decay"):
        EMA.Config(decay=decay).make()


@pytest.mark.parametrize("update_every", [0, -1])
def test_ema_rejects_nonpositive_update_every(update_every: int) -> None:
    """#343: update_every<=0 would divide by zero in the modulo; reject at init."""
    with pytest.raises(ValueError, match="update_every"):
        EMA.Config(update_every=update_every).make()


def test_ema_rejects_negative_update_after_step() -> None:
    """#343: update_after_step is a warmup length and must be non-negative."""
    with pytest.raises(ValueError, match="update_after_step"):
        EMA.Config(update_after_step=-1).make()


def _nonfinite_decay(decay: float, step: int) -> float:
    del decay, step
    return math.nan


def test_ema_rejects_nonfinite_effective_decay() -> None:
    config = EMA.Config()
    config.decay_schedule = _nonfinite_decay
    with pytest.raises(ValueError, match="decay_schedule"):
        config.make().effective_decay(0)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
