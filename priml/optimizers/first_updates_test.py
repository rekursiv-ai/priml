"""Tests that a run which is not learning stops in its first updates."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import logging
import re

from configgle import PartialConfig
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed._composable.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

import pytest
import torch

from priml.model.lora import LoraLinear
from priml.optimizers.composite import CompositeOptimizer
from priml.optimizers.first_updates import FirstUpdates, _hash, _sample
from priml.optimizers.parameter_filter import matching
from priml.testing.fixtures import single_rank_group


if TYPE_CHECKING:
    from pathlib import Path

    from torch.optim import Optimizer


def _optimizer(model: nn.Module, *, lr: float, updates: int = 3) -> Optimizer:
    config = FirstUpdates.Config()
    config.optimizer = PartialConfig(torch.optim.AdamW, lr=lr)
    config.updates = updates
    return config.make()(model)


def _update(model: nn.Module, optimizer: Optimizer) -> None:
    cast("torch.Tensor", model(torch.ones(2, 3))).square().sum().backward()
    optimizer.step()
    optimizer.zero_grad()


def test_a_run_that_learns_is_reported_once_and_left_alone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = nn.Linear(3, 4)
    optimizer = _optimizer(model, lr=1e-2, updates=2)
    with caplog.at_level(logging.INFO):
        for _ in range(4):
            _update(model, optimizer)
    (record,) = caplog.records
    assert re.fullmatch(
        r"First 2 updates: rates \[0\.01, 0\.01\], 2 parameters moved by \S+ of their "
        r"size, largest gradient \d\.\de[+-]\d\d\.",
        record.message,
    )
    # Nothing watches any more, so a rate may later reach zero.
    optimizer.param_groups[0]["lr"] = 0.0
    _update(model, optimizer)


def test_the_report_sizes_the_updates_against_the_parameters(
    caplog: pytest.LogCaptureFixture,
) -> None:
    weight = nn.Parameter(torch.full((4,), 2.0))
    optimizer = torch.optim.SGD([weight], lr=0.5)
    FirstUpdates(nn.ParameterList([weight]), optimizer, updates=1)
    weight.grad = torch.ones(4)
    with caplog.at_level(logging.INFO):
        optimizer.step()
    assert "moved by 2.5e-01 of their size" in caplog.text


def test_other_hooks_still_run_when_the_watch_ends() -> None:
    model = nn.Linear(3, 4)
    optimizer = _optimizer(model, lr=1e-2, updates=1)
    calls: list[int] = []

    def other(*args: object) -> None:
        calls.append(len(args))

    optimizer.register_step_post_hook(other)
    for _ in range(2):
        _update(model, optimizer)
    assert len(calls) == 2


def test_a_zero_rate_stops_the_run() -> None:
    model = nn.Linear(3, 4)
    optimizer = _optimizer(model, lr=0.0)
    _update(model, optimizer)
    _update(model, optimizer)
    with pytest.raises(
        RuntimeError,
        match=r"after 3 updates at rates \[0\.0, 0\.0, 0\.0\]: 2 .* did not move, e\.g\. w",
    ):
        _update(model, optimizer)


def test_every_kind_of_fault_is_named() -> None:
    model = nn.Linear(3, 4)
    model.register_parameter("unused", nn.Parameter(torch.ones(2)))
    optimizer = _optimizer(model, lr=0.0, updates=1)
    with pytest.raises(
        RuntimeError,
        match=r"did not move, e\.g\. weight; 1 parameter\(s\) got no gradient, e\.g\. unus",
    ):
        _update(model, optimizer)


def test_a_resumed_run_is_not_judged_by_its_first_updates() -> None:
    model = nn.Linear(3, 4)
    optimizer = _optimizer(model, lr=1e-2)
    _update(model, optimizer)
    # Resumed at the end of its schedule, where nothing moves any more.
    resumed = _optimizer(model, lr=0.0)
    resumed.load_state_dict(optimizer.state_dict())
    resumed.param_groups[0]["lr"] = 0.0
    for _ in range(4):
        _update(model, resumed)


@pytest.mark.parametrize(
    "gradient",
    [[1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0]],
)
def test_a_parameter_whose_elements_move_alike_has_moved(gradient: list[float]) -> None:
    weight = nn.Parameter(torch.ones(len(gradient)))
    optimizer = torch.optim.SGD([weight], lr=0.5)
    FirstUpdates(nn.ParameterList([weight]), optimizer, updates=1)
    weight.grad = torch.tensor(gradient)
    optimizer.step()
    assert torch.equal(weight, 1 - 0.5 * weight.grad)


@pytest.mark.parametrize("moved", [[1], [1, 2], [1, 3, 4_998, 4_999]])
def test_a_step_by_few_elements_of_many_is_seen(moved: list[int]) -> None:
    weight = nn.Parameter(torch.zeros(5_000))
    optimizer = torch.optim.SGD([weight], lr=0.5)
    FirstUpdates(nn.ParameterList([weight]), optimizer, updates=1)
    weight.grad = torch.zeros(5_000)
    weight.grad[moved] = 1.0
    optimizer.step()
    assert torch.count_nonzero(weight) == len(moved)


@pytest.mark.parametrize(
    ("dtype", "bits"),
    [
        (torch.float16, torch.int16),
        (torch.bfloat16, torch.int16),
        (torch.float32, torch.int32),
        (torch.float64, torch.int64),
    ],
)
@pytest.mark.parametrize("change", [[0, 0, 1], [1, 1, 0], [1, -2, 1]])
def test_a_change_of_bits_in_a_strided_frozen_weight_stops_the_run(
    dtype: torch.dtype,
    bits: torch.dtype,
    change: list[int],
) -> None:
    weight = nn.Parameter(torch.ones(2))
    frozen = nn.Parameter(torch.ones(2, 3_000, dtype=dtype).mT, requires_grad=False)
    optimizer = torch.optim.SGD([weight], lr=0.5)
    FirstUpdates(nn.ParameterList([weight, frozen]), optimizer, updates=1)
    weight.grad = torch.ones(2)
    frozen.detach().view(bits)[:3, 1] += torch.tensor(change, dtype=bits)
    with pytest.raises(RuntimeError, match=r"1 .* moved though frozen, e\.g\. 1"):
        optimizer.step()


def test_the_hash_sums_the_published_splitmix64_sequence() -> None:
    # The first five outputs for seed 1234567, https://rosettacode.org/wiki/
    # Pseudo-random_numbers/Splitmix64, whose first state is one increment on.
    outputs = (
        6_457_827_717_110_365_317,
        3_203_168_211_198_807_973,
        9_817_491_932_198_370_423,
        4_593_380_528_125_082_431,
        16_408_922_859_458_223_821,
    )
    seeds = torch.full((5,), 1_234_567 - 0x61C8864680B583EB)
    assert int(_hash(seeds)) % 2**64 == sum(outputs) % 2**64


def test_the_hash_reads_every_element_once_across_its_pieces() -> None:
    count = (1 << 20) + 2
    alike = torch.arange(count) * 0x61C8864680B583EB
    assert int(_hash(alike)) == 0
    once = int(_hash(torch.tensor([1])))
    assert (int(_hash(alike + 1)) - count * once) % 2**64 == 0


def test_a_sample_is_at_most_1024_evenly_spaced_float32_values_on_the_host() -> None:
    few = torch.arange(5.0, dtype=torch.bfloat16)
    assert _sample(few).tolist() == [0, 1, 2, 3, 4]
    many = torch.arange(2_049.0, dtype=torch.float16)
    sample = _sample(many)
    assert sample.dtype == torch.float32
    assert torch.equal(sample, many[::3].float())
    with FakeTensorMode():
        assert _sample(torch.empty(5, device="cuda")).device.type == "cpu"


def test_a_step_in_an_earlier_hashed_piece_alone_is_seen() -> None:
    weight = nn.Parameter(torch.zeros((1 << 20) + 2, dtype=torch.float16))
    optimizer = torch.optim.SGD([weight], lr=1.0)
    FirstUpdates(nn.ParameterList([weight]), optimizer, updates=1)
    weight.grad = torch.zeros_like(weight)
    weight.grad[1] = -1.0
    optimizer.step()
    assert weight.nonzero().tolist() == [[1]]


def test_a_value_that_moves_a_whole_hashed_piece_along_is_seen() -> None:
    weight = nn.Parameter(torch.zeros((1 << 20) + 2, dtype=torch.float16))
    weight.data[1] = 1.0
    optimizer = torch.optim.SGD([weight], lr=1.0)
    FirstUpdates(nn.ParameterList([weight]), optimizer, updates=1)
    weight.grad = torch.zeros_like(weight)
    weight.grad[1], weight.grad[-1] = 1.0, -1.0
    optimizer.step()
    assert weight.nonzero().tolist() == [[(1 << 20) + 1]]


def test_a_swap_of_two_values_is_seen() -> None:
    weight = nn.Parameter(torch.arange(5_000.0))
    optimizer = torch.optim.SGD([weight], lr=1.0)
    FirstUpdates(nn.ParameterList([weight]), optimizer, updates=1)
    weight.grad = torch.zeros(5_000)
    weight.grad[1], weight.grad[2] = -1.0, 1.0
    optimizer.step()
    assert weight[:4].tolist() == [0.0, 2.0, 1.0, 3.0]


def test_a_frozen_nan_has_not_moved() -> None:
    weight = nn.Parameter(torch.ones(3))
    mask = nn.Parameter(torch.full((2,), float("nan")), requires_grad=False)
    optimizer = torch.optim.SGD([weight], lr=0.5)
    FirstUpdates(nn.ParameterList([weight, mask]), optimizer, updates=1)
    weight.grad = torch.ones(3)
    optimizer.step()
    assert mask.isnan().all()


def test_a_cast_that_loses_nothing_moves_no_frozen_parameter() -> None:
    weight = nn.Parameter(torch.ones(3))
    frozen = nn.Parameter(torch.randn(7, dtype=torch.float16), requires_grad=False)
    model = nn.ParameterList([weight, frozen])
    optimizer = torch.optim.SGD([weight], lr=0.5)
    FirstUpdates(model, optimizer, updates=1)
    model.to(torch.float32)
    weight.grad = torch.ones(3)
    optimizer.step()
    assert frozen.dtype == torch.float32


def test_a_cast_that_loses_nothing_is_not_learning() -> None:
    weight = nn.Parameter(torch.randn(7, dtype=torch.float16))
    model = nn.ParameterList([weight])
    optimizer = torch.optim.SGD([weight], lr=0.0)
    FirstUpdates(model, optimizer, updates=1)
    model.to(torch.float32)
    weight.grad = torch.ones(7)
    with pytest.raises(RuntimeError, match=r"1 parameter\(s\) did not move"):
        optimizer.step()


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_a_complex_parameter_is_refused_when_the_optimizer_is_built(
    dtype: torch.dtype,
) -> None:
    model = nn.ParameterList([nn.Parameter(torch.ones(2, dtype=dtype))])
    with pytest.raises(NotImplementedError):
        _optimizer(model, lr=1e-2)


def test_a_schedule_may_start_at_zero() -> None:
    model = nn.Linear(3, 4)
    optimizer = _optimizer(model, lr=0.0)
    for lr in (0.0, 1e-3, 1e-2):
        optimizer.param_groups[0]["lr"] = lr
        _update(model, optimizer)


def test_a_step_the_precision_rounds_away_stops_the_run() -> None:
    model = nn.Linear(3, 4, bias=False, dtype=torch.bfloat16)
    nn.init.ones_(model.weight)
    optimizer = _optimizer(model, lr=1e-6, updates=1)
    model(torch.ones(2, 3, dtype=torch.bfloat16)).sum().backward()
    with pytest.raises(RuntimeError, match=r"1 parameter\(s\) did not move"):
        optimizer.step()


@pytest.mark.parametrize(
    ("scale", "fault"),
    [(0.0, "no gradient"), (float("nan"), "finite")],
)
def test_a_dead_or_broken_gradient_stops_the_run(scale: float, fault: str) -> None:
    model = nn.Linear(3, 4)
    optimizer = _optimizer(model, lr=1e-2, updates=2)
    for index in range(2):
        # A NaN in the first update must survive a healthy second one.
        loss = model(torch.ones(2, 3)).sum() * (
            scale if index == 0 or not scale else 1.0
        )
        optimizer.zero_grad()
        loss.backward()
        if index == 0:
            optimizer.step()
    with pytest.raises(RuntimeError, match=fault):
        optimizer.step()


def test_a_parameter_the_loss_never_reads_stops_the_run() -> None:
    model = nn.Linear(3, 4)
    optimizer = _optimizer(model, lr=1e-2, updates=1)
    nn.functional.linear(torch.ones(2, 3), model.weight).sum().backward()
    with pytest.raises(RuntimeError, match=r"1 .* got no gradient, e\.g\. bias"):
        optimizer.step()


def _adapted() -> tuple[LoraLinear, Optimizer]:
    model = LoraLinear.Config(3, 4, rank=2).make()
    config = FirstUpdates.Config()
    composite = config.optimizer = CompositeOptimizer.Config()
    composite.optimizers = [PartialConfig(torch.optim.AdamW, lr=1e-2)]
    composite.select = [matching("lora_")]
    composite.require_total = False
    config.updates = 2
    return model, config.make()(model)


def test_adapters_may_wait_one_update_for_each_other() -> None:
    model, optimizer = _adapted()
    for _ in range(2):
        _update(model, optimizer)


def test_a_frozen_weight_that_moves_stops_the_run() -> None:
    model, optimizer = _adapted()
    _update(model, optimizer)
    with torch.no_grad():
        model.weight[1, 2] += 1
    with pytest.raises(RuntimeError, match=r"1 .* moved though frozen, e\.g\. weight"):
        _update(model, optimizer)


def test_a_frozen_weight_may_move_to_another_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compared: list[tuple[str, str]] = []

    def equal(a: torch.Tensor, b: torch.Tensor) -> bool:
        compared.append((a.device.type, b.device.type))
        return True

    # Tensors without values may claim a GPU where there is none.
    with FakeTensorMode():
        model = nn.Linear(3, 4, device="cuda")
        optimizer = torch.optim.SGD(model.parameters())
        watch = FirstUpdates(model, optimizer, updates=1)
        # A fake one cannot be moved in its place, so others stand for the moved.
        watch.parameters = dict(nn.Linear(3, 4).named_parameters())
        monkeypatch.setattr(torch, "equal", equal)
        assert watch._faults(set()) == {}
    assert compared == [("cpu", "cpu")] * 2


def test_a_sharded_model_is_watched_through_its_own_shards(tmp_path: Path) -> None:
    model = nn.Linear(3, 4)
    # A rank may hold none of a small parameter.
    model.register_parameter("spare", nn.Parameter(torch.zeros(0, 2)))
    with single_rank_group(tmp_path):
        fully_shard(model, mesh=init_device_mesh("cpu", (1,)))
        assert isinstance(model.weight, DTensor)
        optimizer = _optimizer(model, lr=1e-2, updates=1)
        _update(model, optimizer)
        optimizer = _optimizer(model, lr=0.0, updates=1)
        with pytest.raises(RuntimeError, match=r"2 parameter\(s\) did not move"):
            _update(model, optimizer)


def test_a_verdict_needs_an_update() -> None:
    with pytest.raises(ValueError, match="updates must be positive; got 0"):
        FirstUpdates.Config(updates=0).make()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
