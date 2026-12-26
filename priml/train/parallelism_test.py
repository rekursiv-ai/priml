"""Tests for parallelism strategies."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast, override

import contextlib
import functools
import importlib
import math

from torch import Tensor, nn
from torch.distributed._composable.fsdp import MixedPrecisionPolicy
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.debug import CommDebugMode
from torch.testing._internal.distributed.fake_pg import FakeStore

import pytest
import torch
import torch.distributed as dist

from priml.cost import Cost, Placement, cost
from priml.model.attention.gated_delta_net import GatedDeltaNet
from priml.model.linear import Linear
from priml.model.lora import LoraLinear
from priml.model.norm import CenteredRMSNorm
from priml.optimizers.parameter_filter import complement, matching, trainable, with_ndim
from priml.testing.fixtures import single_rank_group
from priml.train import parallelism
from priml.train.parallelism import (
    DataParallel,
    FullySharded,
    HybridSharded,
    ManualDataParallel,
    NoParallel,
    RecursiveSharded,
    SumGradients,
    _create_mp_policy,
    _mesh_device,
    _module_mp_policy,
    _shard,
    load_full_state,
    materialize_meta,
    omit_from_state,
    share_state,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from configgle import Makeable
    from torch.distributed.device_mesh import DeviceMesh

    from priml.train.custom_types import ParallelStrategyProtocol


class _FakeMesh:
    """The mesh surface a strategy reads while choosing its device and plan.

    A real ``DeviceMesh`` needs an initialized process group, which the
    placement decisions under test all precede.
    """

    device_type = "cpu"
    mesh_dim_names: tuple[str, ...] = ("dp", "tp")
    shape = (1, 1)

    def __getitem__(self, key: object) -> _FakeMesh:
        del key
        return self

    def get_group(self, name: str) -> None:
        """Return the process group for ``name``; there is none here."""
        del name

    def size(self) -> int:
        """Ranks along this dimension."""
        return 1


class _FakeReplicate:
    """Composable ``replicate`` without a process group; records each use."""

    def __init__(self) -> None:
        self.calls: list[tuple[nn.Module, dict[str, object]]] = []
        self.initialized: list[nn.Module] = []

    def __call__(self, module: nn.Module, **kwargs: object) -> nn.Module:
        self.calls.append((module, kwargs))
        return module

    def state(self, module: nn.Module) -> SimpleNamespace:
        """Return the module's state; its ``lazy_init`` records the module."""
        return SimpleNamespace(
            lazy_init=functools.partial(self.initialized.append, module),
        )


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 10)

    def reset_parameters(self) -> None:
        # Owns re-initializing the child it constructed (recursive ownership).
        self.linear.reset_parameters()

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x)


class _TwoLinear(nn.Module):
    """Two stacked linears with recursive-ownership reset (no bare nn.Sequential)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 8)
        self.fc2 = nn.Linear(8, 8)

    def reset_parameters(self) -> None:
        self.fc1.reset_parameters()
        self.fc2.reset_parameters()

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.fc1(x))


def _record_broadcast(
    tensor: Tensor,
    *,
    src: int,
    group: object,
    values: list[Tensor],
) -> None:
    del src, group
    values.append(tensor)


def _record_sum(
    tensor: Tensor,
    *,
    op: dist.ReduceOp,
    group: object,
    calls: list[tuple[Tensor, dist.ReduceOp, object]],
) -> None:
    calls.append((tensor, op, group))
    tensor.add_(2)


def _record_sum_with_remote_presence(
    tensor: Tensor,
    *,
    op: dist.ReduceOp,
    group: object,
    calls: list[Tensor],
    remote_presence: list[int],
    remote_gradients: list[Tensor],
) -> None:
    """Simulate one peer's presence mask and gradients for a collective."""
    del op, group
    calls.append(tensor)
    if tensor.dtype is torch.int32:
        tensor.add_(torch.tensor(remote_presence, dtype=torch.int32))
    else:
        tensor.add_(remote_gradients.pop(0))


def _return_group(name: str, *, group: object) -> object:
    del name
    return group


def _local_rank(group: object, rank: int) -> int:
    del group
    return rank


def test_no_parallel_places_on_device():
    model = SimpleModel()
    config = NoParallel.Config(device="cpu")
    strategy = config.make()
    result = strategy(model)
    assert next(result.parameters()).device.type == "cpu"


def test_no_parallel_exposes_device():
    """T-046: every strategy must expose ``.device`` (used by Learnable)."""
    strategy = NoParallel.Config(device="cpu").make()
    assert strategy.device == torch.device("cpu")


def test_no_parallel_forwards_the_configured_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[torch.device | str | None] = []

    def resolve(device: torch.device | str | None) -> torch.device:
        requested.append(device)
        return torch.device("cpu")

    monkeypatch.setattr(parallelism, "get_device", resolve)
    strategy = NoParallel.Config(device="meta").make()

    assert requested == ["meta"]
    assert strategy.device == torch.device("cpu")


def test_data_parallel_forwards_configuration_and_returns_placed_model(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mesh = _FakeMesh()
    group = object()
    groups: list[str] = []

    def get_group(name: str) -> object:
        groups.append(name)
        return group

    monkeypatch.setattr(parallelism, "global_device_mesh", lambda: mesh)
    monkeypatch.setattr(mesh, "get_group", get_group)
    replicate = _FakeReplicate()
    monkeypatch.setattr(parallelism, "replicate", replicate)
    model = SimpleModel()
    strategy = DataParallel.Config(
        mesh_dim="tp",
        bucket_cap_mb=7,
        find_unused_parameters=True,
        gradient_as_bucket_view=True,
    ).make()

    with caplog.at_level("INFO"):
        result = strategy(model)

    assert groups == ["tp"]
    assert strategy.device == torch.device("cpu")
    assert strategy.bucket_cap_mb == 7
    assert strategy.find_unused_parameters is True
    assert strategy.gradient_as_bucket_view is True
    assert replicate.calls == [
        (
            model,
            {
                "process_group": group,
                "bucket_cap_mb": 7,
                "find_unused_parameters": True,
                "gradient_as_bucket_view": True,
            },
        ),
    ]
    assert replicate.initialized == [model]
    assert result is model
    assert caplog.records[-1].message == (
        "Applied DataParallel: mesh_dim=tp, bucket_cap_mb=7, "
        "gradient_as_bucket_view=True"
    )


def test_manual_data_parallel_broadcasts_parameters_and_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Place and broadcast initial state without installing DDP hooks."""
    values: list[Tensor] = []
    mesh = _FakeMesh()
    process_group = object()
    monkeypatch.setattr(parallelism, "global_device_mesh", lambda: mesh)
    monkeypatch.setattr(
        mesh,
        "get_group",
        functools.partial(_return_group, group=process_group),
    )
    monkeypatch.setattr(dist, "get_global_rank", _local_rank)
    monkeypatch.setattr(
        dist,
        "broadcast",
        functools.partial(_record_broadcast, values=values),
    )
    model = SimpleModel()
    model.register_buffer("tracked", torch.ones(1))

    placed = ManualDataParallel.Config().make()(model)

    assert placed is model
    assert len(values) == len(tuple(model.parameters())) + len(tuple(model.buffers()))


def test_manual_data_parallel_receives_the_selected_subgroup_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Receive parameters and buffers from subgroup rank zero's global rank."""
    mesh = _FakeMesh()
    process_group = object()
    groups = {"tp": process_group}
    ranks = {process_group: {0: 4, 1: 7}}

    def get_group(name: str) -> object:
        return groups[name]

    def global_rank(group: object, rank: int) -> int:
        return ranks[group][rank]

    monkeypatch.setattr(parallelism, "global_device_mesh", lambda: mesh)
    monkeypatch.setattr(mesh, "get_group", get_group)
    monkeypatch.setattr(dist, "get_global_rank", global_rank)
    model = nn.Linear(2, 3)
    model.register_buffer("tracked", torch.zeros(4))
    state = [*model.parameters(), *model.buffers()]
    remote_state = [
        torch.full_like(tensor, index) for index, tensor in enumerate(state, 2)
    ]
    calls: list[tuple[Tensor, int, object]] = []
    monkeypatch.setattr(
        dist,
        "broadcast",
        functools.partial(
            _receive_broadcast,
            calls=calls,
            remote_state=list(remote_state),
        ),
    )
    config = ManualDataParallel.Config()
    config.mesh_dim = "tp"

    assert config.make()(model) is model

    assert len(calls) == len(state)
    for (actual, source_rank, group), tensor, expected in zip(
        calls,
        state,
        remote_state,
        strict=True,
    ):
        assert actual is tensor
        assert source_rank == 4
        assert group is process_group
        assert torch.equal(tensor, expected)


def _receive_broadcast(
    tensor: Tensor,
    *,
    src: int,
    group: object,
    calls: list[tuple[Tensor, int, object]],
    remote_state: list[Tensor],
) -> None:
    calls.append((tensor, src, group))
    tensor.copy_(remote_state.pop(0))


def test_manual_data_parallel_materializes_on_the_mesh_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Materialize CPU replica weights despite an ambient meta default device."""
    mesh = _FakeMesh()
    process_group = object()
    values: list[Tensor] = []
    monkeypatch.setattr(parallelism, "global_device_mesh", lambda: mesh)
    monkeypatch.setattr(
        mesh,
        "get_group",
        functools.partial(_return_group, group=process_group),
    )
    monkeypatch.setattr(dist, "get_global_rank", _local_rank)
    monkeypatch.setattr(
        dist,
        "broadcast",
        functools.partial(_record_broadcast, values=values),
    )
    with torch.device("meta"):
        model = nn.Linear(2, 3)
        placed = ManualDataParallel.Config().make()(model)

    assert placed is model
    for parameter in model.parameters():
        assert parameter.device == torch.device("cpu")
        assert torch.isfinite(parameter).all()
    assert len(values) == 2


def test_sum_gradients_reduces_one_parameter_on_its_device_and_subgroup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reduce a single CPU weight using the requested mesh dimension."""
    mesh = _FakeMesh()
    process_group = object()
    groups = {"tp": process_group}

    def get_group(name: str) -> object:
        return groups[name]

    monkeypatch.setattr(parallelism, "global_device_mesh", lambda: mesh)
    monkeypatch.setattr(mesh, "get_group", get_group)
    calls: list[tuple[Tensor, dist.ReduceOp, object]] = []
    monkeypatch.setattr(dist, "all_reduce", functools.partial(_record_sum, calls=calls))
    model = nn.Linear(2, 3, bias=False)
    model.weight.grad = torch.ones_like(model.weight)
    config = SumGradients.Config()
    config.mesh_dim = "tp"

    with torch.device("meta"):
        config.make()(model)

    assert len(calls) == 2
    assert calls[0][0].device == model.weight.device
    assert calls[0][0].dtype == torch.int32
    assert calls[1][0] is model.weight.grad
    assert all(op is dist.ReduceOp.SUM for _, op, _ in calls)
    assert all(group is process_group for _, _, group in calls)
    assert torch.equal(model.weight.grad, torch.full_like(model.weight, 3))


def test_sum_gradients_continues_after_a_globally_absent_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reduce later gradients while leaving globally absent state unset."""
    mesh = _FakeMesh()
    process_group = object()
    monkeypatch.setattr(parallelism, "global_device_mesh", lambda: mesh)
    monkeypatch.setattr(
        mesh,
        "get_group",
        functools.partial(_return_group, group=process_group),
    )
    model = nn.Linear(2, 3)
    assert model.bias is not None
    model.bias.grad = torch.full_like(model.bias, 3)
    calls: list[Tensor] = []
    remote_gradients = [torch.full_like(model.bias, 5)]
    monkeypatch.setattr(
        dist,
        "all_reduce",
        functools.partial(
            _record_sum_with_remote_presence,
            calls=calls,
            remote_presence=[0, 1],
            remote_gradients=remote_gradients,
        ),
    )

    SumGradients.Config().make()(model)

    assert len(calls) == 2
    assert calls[0].tolist() == [0, 2]
    assert calls[1] is model.bias.grad
    assert model.weight.grad is None
    assert torch.equal(model.bias.grad, torch.full_like(model.bias, 8))
    assert remote_gradients == []


def test_sum_gradients_reduces_registered_parameters_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sum each present gradient in model registration order."""
    mesh = _FakeMesh()
    process_group = object()
    monkeypatch.setattr(parallelism, "global_device_mesh", lambda: mesh)
    monkeypatch.setattr(
        mesh,
        "get_group",
        functools.partial(_return_group, group=process_group),
    )
    monkeypatch.setattr(mesh, "size", lambda: 2)
    calls: list[tuple[Tensor, dist.ReduceOp, object]] = []
    monkeypatch.setattr(dist, "all_reduce", functools.partial(_record_sum, calls=calls))
    model = _TwoLinear()
    gradients: list[Tensor] = []
    for index, parameter in enumerate(model.parameters(), start=1):
        parameter.grad = torch.full_like(parameter, float(index))
        gradients.append(parameter.grad)

    SumGradients.Config().make()(model)

    assert calls[0][0].dtype is torch.int32
    assert [call[0] for call in calls[1:]] == gradients
    assert all(call[1] is dist.ReduceOp.SUM for call in calls)
    assert all(call[2] is process_group for call in calls)
    assert [gradient.flatten()[0].item() for gradient in gradients] == [3, 4, 5, 6]


def test_sum_gradients_keeps_the_single_process_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local source replica needs no mesh or collective."""
    monkeypatch.setattr(parallelism, "global_device_mesh", lambda: None)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    model = _TwoLinear()
    parameters = tuple(model.parameters())
    for index, parameter in enumerate(parameters, start=1):
        parameter.grad = torch.full_like(parameter, float(index))

    SumGradients.Config().make()(model)

    values: list[float] = []
    for parameter in parameters:
        gradient = parameter.grad
        assert gradient is not None
        values.append(gradient.flatten()[0].item())
    assert values == [1, 2, 3, 4]


def test_sum_gradients_requires_a_mesh_under_distributed_execution(
    tmp_path: Path,
) -> None:
    with (
        single_rank_group(tmp_path),
        pytest.raises(RuntimeError, match="device mesh") as caught,
    ):
        SumGradients.Config().make()
    assert str(caught.value) == (
        "SumGradients requires a device mesh when distributed mode is initialized."
    )


def test_sum_gradients_reduces_different_local_gradient_masks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep collective order when replicas use different parameter subsets."""
    mesh = _FakeMesh()
    process_group = object()
    monkeypatch.setattr(parallelism, "global_device_mesh", lambda: mesh)
    monkeypatch.setattr(
        mesh,
        "get_group",
        functools.partial(_return_group, group=process_group),
    )
    model = _TwoLinear()
    parameters = tuple(model.parameters())
    parameters[0].grad = torch.ones_like(parameters[0])
    parameters[2].grad = torch.full_like(parameters[2], 3.0)
    calls: list[Tensor] = []
    remote_gradients = [
        torch.zeros_like(parameters[0]),
        torch.full_like(parameters[1], 10.0),
        torch.full_like(parameters[2], 20.0),
    ]
    monkeypatch.setattr(
        dist,
        "all_reduce",
        functools.partial(
            _record_sum_with_remote_presence,
            calls=calls,
            remote_presence=[0, 1, 1, 0],
            remote_gradients=remote_gradients,
        ),
    )

    SumGradients.Config().make()(model)

    assert calls[0].tolist() == [1, 1, 2, 0]
    assert len(calls) == 4
    reduced: list[float] = []
    for parameter in parameters[:3]:
        gradient = parameter.grad
        assert gradient is not None
        reduced.append(gradient.flatten()[0].item())
    assert reduced == [1, 10, 23]
    assert parameters[3].grad is None


class _BufferOnly(nn.Module):
    """Module with only a floating-point buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("stat", torch.zeros(4))

    def reset_parameters(self) -> None:
        stat = self._buffers["stat"]
        assert isinstance(stat, Tensor)
        stat.fill_(1.0)


@pytest.mark.parametrize("sharded", [False, True])
def test_whole_tensors_load_into_local_and_sharded_models(
    tmp_path: Path,
    *,
    sharded: bool,
) -> None:
    state = _TwoLinear().state_dict()
    model = _TwoLinear()
    with single_rank_group(tmp_path):
        if sharded:
            _shard(
                model,
                mesh=init_device_mesh("cpu", (1,)),
                mp_policy=None,
                reshard_after_forward=True,
            )
        load_full_state(model, dict(state))
        for name, value in model.state_dict().items():
            assert isinstance(value, DTensor) is sharded
            whole = value.full_tensor() if isinstance(value, DTensor) else value
            assert torch.equal(whole, state[name])
        partial = dict(list(state.items())[1:])
        with pytest.raises(RuntimeError, match=r"Missing key.*fc1\.weight"):
            load_full_state(model, partial)
        with pytest.raises(RuntimeError, match=r"Unexpected key.*fc3"):
            load_full_state(model, {**state, "fc3": torch.zeros(2)})
        # What may be absent keeps its value; nothing else may be.
        kept = model.fc1.weight.detach().clone()
        partial = {name: value + 1 for name, value in partial.items()}
        load_full_state(model, dict(partial), absent=with_ndim(matching("fc1"), 2))
        assert torch.equal(model.fc1.weight, kept)
        for name, value in partial.items():
            loaded = model.state_dict()[name]
            whole = loaded.full_tensor() if isinstance(loaded, DTensor) else loaded
            assert torch.equal(whole, value)
        del partial["fc2.bias"]
        with pytest.raises(RuntimeError, match=r"Missing key\(s\): \['fc2\.bias'\]"):
            load_full_state(model, partial, absent=matching("fc1.weight"))


class _Adapted(nn.Module):
    """A projection and a norm with a running statistic, with or without adapters."""

    def __init__(self, *, rank: int) -> None:
        super().__init__()
        self.proj = (
            LoraLinear.Config(3, 4, rank=rank) if rank else Linear.Config(3, 4)
        ).make()
        self.norm = nn.BatchNorm1d(4)

    def reset_parameters(self) -> None:
        raise AssertionError("A shared tensor would be drawn again.")

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.norm(self.proj(x))


def _borrower(source: nn.Module, *, rank: int = 2) -> _Adapted:
    with torch.device("meta"):
        model = _Adapted(rank=rank)
    share_state(model, source=source, own=matching("lora_"))
    return model


def test_a_borrower_holds_the_sources_own_tensors_and_draws_the_rest() -> None:
    source = _Adapted(rank=0)
    before = {name: value.clone() for name, value in source.state_dict().items()}
    models = [_borrower(source), _borrower(source)]
    for model in models:
        held = dict([*model.named_parameters(), *model.named_buffers()])
        for name, value in (*source.named_parameters(), *source.named_buffers()):
            assert held.pop(name) is value
        assert set(held) == {"proj.adapters.0.lora_A", "proj.adapters.0.lora_B"}
        assert held["proj.adapters.0.lora_A"].isfinite().all()
        assert not held["proj.adapters.0.lora_B"].any()
    assert not torch.equal(
        models[0].get_parameter("proj.adapters.0.lora_A"),
        models[1].get_parameter("proj.adapters.0.lora_A"),
    )
    for name, value in source.state_dict().items():
        assert torch.equal(value, before[name])
    # A source's own adapters are not the borrower's.
    again = _borrower(models[0])
    assert again.proj.weight is source.proj.weight
    factor = "proj.adapters.0.lora_A"
    assert again.get_parameter(factor) is not models[0].get_parameter(factor)


def test_a_borrower_shares_tensors_its_source_holds_under_two_names() -> None:
    source = _Tied()
    with torch.device("meta"):
        model = _Tied()
    share_state(model, source=source, own=matching("lora_"))
    assert model.second is model.first
    assert model.first.weight is source.first.weight
    assert model.first.running_mean is source.first.running_mean


class _Tied(nn.Module):
    """One norm, with parameters and buffers, under two names."""

    def __init__(self) -> None:
        super().__init__()
        self.first = nn.BatchNorm1d(3)
        self.second = self.first


def test_a_borrower_draws_what_a_filter_picks_by_the_parameter_itself() -> None:
    source = nn.Sequential(nn.Linear(3, 4, bias=False), nn.LayerNorm(4))
    with torch.device("meta"):
        model = nn.Sequential(nn.Linear(3, 4, bias=False), nn.LayerNorm(4))
    share_state(model, source=source, own=with_ndim(matching("weight"), 2))
    drawn, shared = model.get_parameter("0.weight"), model.get_parameter("1.weight")
    assert drawn is not source.get_parameter("0.weight")
    assert drawn.isfinite().all()
    assert shared is source.get_parameter("1.weight")


def test_a_borrower_must_match_its_source() -> None:
    source = _Adapted(rank=0)
    source.extra = nn.Linear(2, 3)
    with pytest.raises(ValueError, match=r"lacks .*extra\.bias.*extra\.weight"):
        _borrower(source)
    source = _Adapted(rank=0)
    del source.norm
    with pytest.raises(ValueError, match=r"source has no norm\.weight"):
        _borrower(source)
    source = _Adapted(rank=0).to(torch.bfloat16)
    with pytest.raises(ValueError, match=r"proj\.weight: .*float32.*bfloat16"):
        _borrower(source)


def test_a_module_cannot_draw_beside_a_borrowed_tensor() -> None:
    with torch.device("meta"):
        model = nn.Linear(3, 4)
    source = nn.Linear(3, 4, bias=False)
    with pytest.raises(ValueError, match="Linear holds shared tensors beside its own"):
        share_state(model, source=source, own=matching("bias"))


def test_omitted_parameters_neither_leave_nor_enter_through_a_state_dict() -> None:
    source = _Adapted(rank=0)
    source.requires_grad_(False)
    first, second = _borrower(source), _borrower(source)
    for model in (first, second):
        omit_from_state(model, complement(trainable))
    state = first.state_dict()
    assert {name for name in state if not name.startswith("norm.")} == {
        "proj.adapters.0.lora_A",
        "proj.adapters.0.lora_B",
    }
    # A buffer is state wherever it is held; only parameters are omitted.
    assert set(state) & {"norm.weight", "norm.running_mean"} == {"norm.running_mean"}
    before = source.proj.weight.clone()
    second.load_state_dict(state)
    assert torch.equal(
        second.get_parameter("proj.adapters.0.lora_A"),
        first.get_parameter("proj.adapters.0.lora_A"),
    )
    with pytest.raises(RuntimeError, match=r"Unexpected key.*proj\.weight"):
        second.load_state_dict({**state, "proj.weight": before + 1})
    assert torch.equal(source.proj.weight, before)
    del state["proj.adapters.0.lora_A"]
    with pytest.raises(RuntimeError, match=r"Missing key.*lora_A"):
        second.load_state_dict(state)


def test_parameters_are_omitted_from_a_state_dict_by_name() -> None:
    model = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 4))
    omit_from_state(model, matching("0."))
    assert set(model.state_dict()) == {"1.weight", "1.bias"}


def test_no_parallel_materializes_meta_buffer_only_model() -> None:
    """NoParallel materializes meta buffers even when no parameters exist."""
    with torch.device("meta"):
        model = _BufferOnly()
    model_stat: object = model._buffers["stat"]
    assert isinstance(model_stat, Tensor)
    assert model_stat.is_meta

    result = NoParallel.Config(device="cpu").make()(model)

    result_stat: object = result._buffers["stat"]
    assert isinstance(result_stat, Tensor)
    assert not result_stat.is_meta
    assert result_stat.device.type == "cpu"
    torch.testing.assert_close(result_stat, torch.ones(4))


def test_no_parallel_materializes_meta_model():
    """D-002: a meta-initialized model must be materialized to real tensors."""
    with torch.device("meta"):
        model = SimpleModel()
    assert next(model.parameters()).is_meta

    strategy = NoParallel.Config(device="cpu").make()
    result = strategy(model)

    param = next(result.parameters())
    assert not param.is_meta, "meta params were never materialized"
    assert param.device.type == "cpu"
    # reset_parameters must have run post-materialization: to_empty leaves
    # uninitialized memory which can contain NaN/inf; a proper reset yields
    # finite values.
    assert torch.isfinite(param).all(), "materialized params not re-initialized"


def test_data_parallel_requires_distributed():
    config = DataParallel.Config()
    with pytest.raises(RuntimeError) as exc_info:
        config.make()
    assert str(exc_info.value) == (
        "DataParallel requires distributed mode. Initialize with MultiProcess runtime."
    )


def test_manual_data_parallel_requires_distributed() -> None:
    config = ManualDataParallel.Config()
    with pytest.raises(RuntimeError) as exc_info:
        config.make()
    assert str(exc_info.value) == (
        "ManualDataParallel requires distributed mode. "
        "Initialize with MultiProcess runtime."
    )


def test_fully_sharded_requires_distributed():
    config = FullySharded.Config()
    with pytest.raises(RuntimeError) as exc_info:
        config.make()
    assert str(exc_info.value) == (
        "FullySharded requires distributed mode. Initialize with MultiProcess runtime."
    )


def test_hybrid_sharded_requires_distributed():
    config = HybridSharded.Config()
    with pytest.raises(RuntimeError) as exc_info:
        config.make()
    assert str(exc_info.value) == (
        "HybridSharded requires distributed mode. Initialize with MultiProcess runtime."
    )


def test_recursive_sharded_requires_distributed():
    config = RecursiveSharded.Config()
    with pytest.raises(RuntimeError) as exc_info:
        config.make()
    assert str(exc_info.value) == (
        "RecursiveSharded requires distributed mode. "
        "Initialize with MultiProcess runtime."
    )


class _DpOnlyMesh(_FakeMesh):
    mesh_dim_names = ("dp",)


@pytest.mark.parametrize(
    "build",
    [
        lambda: DataParallel.Config(mesh_dim="tp"),
        lambda: FullySharded.Config(mesh_dim="tp"),
        lambda: RecursiveSharded.Config(mesh_dim="tp", module_types=(nn.Linear,)),
    ],
    ids=["data_parallel", "fully_sharded", "recursive_sharded"],
)
def test_strategies_reject_a_mesh_dim_the_mesh_lacks(
    monkeypatch: pytest.MonkeyPatch,
    build: Callable[[], Makeable[ParallelStrategyProtocol]],
) -> None:
    monkeypatch.setattr(parallelism, "global_device_mesh", _DpOnlyMesh)
    with pytest.raises(ValueError, match=r"'tp' not in \('dp',\)"):
        build().make()


def test_hybrid_sharded_names_every_missing_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(parallelism, "global_device_mesh", _DpOnlyMesh)
    with pytest.raises(ValueError, match=r"\['replica', 'tp'\] not in \('dp',\)"):
        HybridSharded.Config(replicate_dim="replica", shard_dim="tp").make()


def test_recursive_sharded_refuses_a_plan_that_matches_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def ignore(
        module: nn.Module,
        mesh: DeviceMesh,
        mp_policy: MixedPrecisionPolicy | None,
        reshard_after_forward: bool,
    ) -> None:
        del module, mesh, mp_policy, reshard_after_forward

    monkeypatch.setattr(parallelism, "global_device_mesh", _FakeMesh)
    monkeypatch.setattr(parallelism, "_shard", ignore)
    strategy = RecursiveSharded.Config(module_types=(nn.Conv2d,)).make()
    with pytest.raises(ValueError, match="found 0 modules matching"):
        strategy(SimpleModel())


def test_mesh_device_pins_the_current_cuda_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rank reduces on its own GPU; a shared index would pile onto one."""

    class _CudaMesh(_FakeMesh):
        device_type = "cuda"

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert _mesh_device(cast("DeviceMesh", _CudaMesh())) == torch.device("cuda", 3)
    assert _mesh_device(cast("DeviceMesh", _FakeMesh())) == torch.device("cpu")


def test_mixed_precision_policy_is_built_only_when_a_dtype_is_set() -> None:
    assert _create_mp_policy(None, None, None) is None
    for dtypes in (
        (torch.bfloat16, None, None),
        (None, torch.float16, None),
        (None, None, torch.float32),
    ):
        assert _create_mp_policy(*dtypes) is not None

    policy = _create_mp_policy(torch.bfloat16, None, torch.float32)
    assert policy is not None
    assert policy.param_dtype == torch.bfloat16
    assert policy.reduce_dtype is None
    assert policy.output_dtype == torch.float32


def test_shard_passes_a_policy_only_when_one_resolves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def record(module: nn.Module, **kwargs: object) -> None:
        calls.append({"module": module, **kwargs})

    monkeypatch.setattr(parallelism, "fully_shard", record)
    mesh = cast("DeviceMesh", _FakeMesh())
    base = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    linear = nn.Linear(2, 2)
    norm = nn.BatchNorm1d(2)

    _shard(linear, mesh=mesh, mp_policy=None, reshard_after_forward=True)
    _shard(linear, mesh=mesh, mp_policy=base, reshard_after_forward=False)
    _shard(norm, mesh=mesh, mp_policy=base, reshard_after_forward=True)

    assert calls[0] == {"module": linear, "mesh": mesh, "reshard_after_forward": True}
    assert calls[1] == {
        "module": linear,
        "mesh": mesh,
        "mp_policy": base,
        "reshard_after_forward": False,
    }
    bn_policy = calls[2]["mp_policy"]
    assert isinstance(bn_policy, MixedPrecisionPolicy)
    assert bn_policy.param_dtype == torch.float32


def test_materialize_barriers_when_a_group_is_initialized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ranks re-init in lockstep so no rank reads a peer's shard early."""
    barriers: list[int] = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)

    def gather(errors: list[str | None], error: str | None) -> None:
        errors[0] = error
        barriers.append(1)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with torch.device("meta"):
        model = SimpleModel()

    materialize_meta(model, torch.device("cpu"))

    assert barriers == [1]
    assert torch.isfinite(next(model.parameters())).all()


def test_materialize_meta_is_a_noop_on_an_allocated_model() -> None:
    model = SimpleModel()
    before = next(model.parameters()).detach().clone()
    materialize_meta(model, torch.device("cpu"))
    assert torch.equal(next(model.parameters()), before)


def test_recursive_sharded_requires_module_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty ``module_types`` is refused when the strategy is built.

    Asserting the config's default instead proves only that the field starts
    empty -- the guard could be deleted and that assertion would still pass.
    The guard runs in ``__init__``, ahead of every collective, so a stand-in
    mesh is all it takes to reach.
    """
    monkeypatch.setattr(parallelism, "global_device_mesh", _FakeMesh)
    with pytest.raises(ValueError, match="requires module_types") as exc_info:
        RecursiveSharded.Config().make()
    assert str(exc_info.value) == (
        "RecursiveSharded requires module_types to be specified. "
        "Provide tuple of module classes to shard (e.g., (TransformerBlock,))."
    )


def test_recursive_sharded_shards_the_root_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root that is itself a matched type is sharded once, not twice.

    ``model.modules()`` yields the root, so a root matching ``module_types``
    is sharded by the loop and then again by the explicit root shard below
    it. Composable FSDP rejects the second application, and the failure needs
    a model shaped like the plan to appear at all.
    """
    monkeypatch.setattr(parallelism, "global_device_mesh", _FakeMesh)
    sharded: list[nn.Module] = []

    def record(
        module: nn.Module,
        mesh: DeviceMesh,
        mp_policy: MixedPrecisionPolicy | None,
        reshard_after_forward: bool,
    ) -> None:
        del mesh, mp_policy, reshard_after_forward
        sharded.append(module)

    monkeypatch.setattr(parallelism, "_shard", record)
    strategy = RecursiveSharded.Config(module_types=(SimpleModel,)).make()

    strategy(SimpleModel())

    assert len(sharded) == len(set(map(id, sharded))), "a module was sharded twice"


def test_recursive_sharding_passes_child_and_root_plans(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mesh = _FakeMesh()
    monkeypatch.setattr(parallelism, "global_device_mesh", lambda: mesh)
    calls: list[tuple[nn.Module, dict[str, object]]] = []

    def record_shard(module: nn.Module, **kwargs: object) -> None:
        calls.append((module, kwargs))

    placed: list[tuple[nn.Module, torch.device]] = []

    def record_place(model: nn.Module, device: torch.device) -> nn.Module:
        placed.append((model, device))
        return model

    monkeypatch.setattr(parallelism, "_shard", record_shard)
    monkeypatch.setattr(parallelism, "place", record_place)

    class NestedLinear(nn.Linear):
        def __init__(self) -> None:
            super().__init__(2, 3)
            self.child = nn.Linear(3, 4)
            self.second_child = nn.Linear(4, 5)
            self.unmatched = nn.ReLU()

    model = NestedLinear()
    strategy = RecursiveSharded.Config(
        module_types=(nn.Linear,),
        reshard_after_forward=True,
        mp_param_dtype=torch.bfloat16,
        mp_reduce_dtype=torch.float16,
        mp_output_dtype=torch.float64,
    ).make()

    with caplog.at_level("INFO"):
        assert strategy(model) is model

    assert placed == [(model, torch.device("cpu"))]
    assert [module for module, _kwargs in calls] == [
        model.second_child,
        model.child,
        model,
    ]
    assert [kwargs for _module, kwargs in calls[:2]] == [
        {"mesh": mesh, "mp_policy": strategy.mp_policy, "reshard_after_forward": True},
        {"mesh": mesh, "mp_policy": strategy.mp_policy, "reshard_after_forward": True},
    ]
    assert calls[2] == (
        model,
        {"mesh": mesh, "mp_policy": strategy.mp_policy, "reshard_after_forward": False},
    )
    assert strategy.mp_policy is not None
    assert strategy.mp_policy.param_dtype == torch.bfloat16
    assert strategy.mp_policy.reduce_dtype == torch.float16
    assert strategy.mp_policy.output_dtype == torch.float64
    assert caplog.records[-1].message == (
        "Applied RecursiveSharded: sharded 3 modules matching ['Linear'], mesh_dim=dp"
    )


def test_sharded_strategies_shard_before_placement(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mesh = _FakeMesh()
    monkeypatch.setattr(parallelism, "global_device_mesh", lambda: mesh)
    events: list[str] = []
    shard_calls: list[tuple[nn.Module, dict[str, object]]] = []

    def record_shard(module: nn.Module, **kwargs: object) -> None:
        events.append("shard")
        shard_calls.append((module, kwargs))

    def record_place(model: nn.Module, device: torch.device) -> nn.Module:
        events.append("place")
        assert device == torch.device("cpu")
        return model

    monkeypatch.setattr(parallelism, "_shard", record_shard)
    monkeypatch.setattr(parallelism, "place", record_place)
    fully_model = SimpleModel()
    hybrid_model = SimpleModel()
    fully = FullySharded.Config(
        reshard_after_forward=False,
        mp_param_dtype=torch.bfloat16,
        mp_reduce_dtype=torch.float16,
        mp_output_dtype=torch.float64,
    ).make()
    hybrid = HybridSharded.Config(
        replicate_dim="dp",
        shard_dim="tp",
        reshard_after_forward=False,
        mp_param_dtype=torch.bfloat16,
        mp_reduce_dtype=torch.float16,
        mp_output_dtype=torch.float64,
    ).make()

    with caplog.at_level("INFO"):
        assert fully(fully_model) is fully_model
        assert hybrid(hybrid_model) is hybrid_model

    assert events == ["shard", "place", "shard", "place"]
    assert shard_calls[0] == (
        fully_model,
        {"mesh": mesh, "mp_policy": fully.mp_policy, "reshard_after_forward": False},
    )
    assert isinstance(fully.mp_policy, MixedPrecisionPolicy)
    assert fully.mp_policy.param_dtype == torch.bfloat16
    assert fully.mp_policy.reduce_dtype == torch.float16
    assert fully.mp_policy.output_dtype == torch.float64
    assert shard_calls[1] == (
        hybrid_model,
        {"mesh": mesh, "mp_policy": hybrid.mp_policy, "reshard_after_forward": False},
    )
    assert isinstance(hybrid.mp_policy, MixedPrecisionPolicy)
    assert hybrid.mp_policy.param_dtype == torch.bfloat16
    assert hybrid.mp_policy.reduce_dtype == torch.float16
    assert hybrid.mp_policy.output_dtype == torch.float64
    assert [record.message for record in caplog.records] == [
        "Applied FullySharded: mesh_dim=dp, reshard_after_forward=False",
        "Applied HybridSharded: replicate_dim=dp, shard_dim=tp, mesh_shape=(1, 1)",
    ]


def test_distributed_strategies_place_an_eager_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every strategy moves an already-built model to its device.

    The module's own contract makes device assignment step one, and a model
    built eagerly is already on the host: a strategy that only materializes
    meta state leaves it there, and the first forward meets parameters on one
    device and a batch on another.
    """

    def ignore(
        module: nn.Module,
        mesh: DeviceMesh,
        mp_policy: MixedPrecisionPolicy | None,
        reshard_after_forward: bool,
    ) -> None:
        """Stand in for ``_shard``; placement is what this test measures."""
        del module, mesh, mp_policy, reshard_after_forward

    monkeypatch.setattr(parallelism, "global_device_mesh", _FakeMesh)
    monkeypatch.setattr(parallelism, "replicate", _FakeReplicate())
    monkeypatch.setattr(parallelism, "_shard", ignore)
    configs = (
        DataParallel.Config(),
        FullySharded.Config(),
        HybridSharded.Config(replicate_dim="dp", shard_dim="tp"),
        RecursiveSharded.Config(module_types=(nn.Linear,)),
    )
    for config in configs:
        strategy = config.make()
        strategy.device = torch.device("meta")  # A device the model is NOT on.
        placed = strategy(SimpleModel())
        assert next(placed.parameters()).is_meta, type(config).__qualname__


@contextlib.contextmanager
def _one_rank_mesh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mesh_dims: dict[str, int],
) -> Generator[DeviceMesh]:
    """Install a world-1 gloo group and its mesh as the global device mesh."""
    dist.init_process_group(
        backend="gloo",
        init_method=(tmp_path / "gloo-rendezvous").resolve().as_uri(),
        rank=0,
        world_size=1,
    )
    try:
        mesh = init_device_mesh(
            "cpu",
            tuple(mesh_dims.values()),
            mesh_dim_names=tuple(mesh_dims),
        )
        monkeypatch.setattr(parallelism, "global_device_mesh", lambda: mesh)
        yield mesh
    finally:
        dist.destroy_process_group()


@pytest.mark.filterwarnings("ignore:DTensor random operators:UserWarning")
def test_fully_sharded_materializes_a_meta_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FSDP shards a meta model; its local shard must materialize finite."""
    with _one_rank_mesh(tmp_path, monkeypatch, {"dp": 1}):
        torch.manual_seed(0)
        with torch.device("meta"):
            model = _TwoLinear()
        out = FullySharded.Config(mesh_dim="dp").make()(model)
        param = next(out.parameters())
        local = param.to_local() if isinstance(param, DTensor) else param
        assert isinstance(param, DTensor)
        assert not param.is_meta
        assert torch.isfinite(local).all()


@pytest.mark.filterwarnings("ignore:DTensor random operators:UserWarning")
def test_the_initialization_check_reads_each_ranks_own_shard() -> None:
    """Checking two ranks' shards for NaN adds no collective to sharing the errors.

    Torch's fake group runs both ranks' collectives as no-ops in this process, so
    the check runs where a mutation run attributes it to this test; a spawned rank
    would run it unseen.
    """
    dist.init_process_group(backend="fake", store=FakeStore(), rank=0, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",))
        with torch.device("meta"):
            model = nn.Linear(3, 4)
        _shard(model, mesh=mesh, mp_policy=None, reshard_after_forward=True)
        with CommDebugMode() as comm:
            materialize_meta(model, torch.device("cpu"))
    finally:
        dist.destroy_process_group()
    # ``all_gather_object`` gathers each rank's error: its size, then itself. A
    # check of the whole DTensor would gather every shard besides.
    assert comm.get_comm_counts() == {torch.ops.c10d._allgather_base_: 2}


class _BNBlock(nn.Module):
    """A shardable block containing a BatchNorm whose stats must stay fp32."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 8)
        self.bn = nn.BatchNorm1d(8)

    def reset_parameters(self) -> None:
        self.fc.reset_parameters()
        self.bn.reset_parameters()

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.bn(self.fc(x))


class _BNModel(nn.Module):
    """Root model wrapping a BN block (root distinct from the sharded block)."""

    def __init__(self) -> None:
        super().__init__()
        self.block = _BNBlock()
        self.head = nn.Linear(8, 8)

    def reset_parameters(self) -> None:
        self.block.reset_parameters()
        self.head.reset_parameters()

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.block(x))


def test_module_mp_policy_forces_batchnorm_fp32() -> None:
    """#324: a bf16 base policy is overridden to float32 for BatchNorm modules.

    BatchNorm accumulates running statistics by reduction; doing that in bf16
    drifts the stats. ``_module_mp_policy`` must return an all-float32 policy
    for BatchNorm while leaving the base policy untouched for other modules.
    """
    base = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    bn_policy = _module_mp_policy(nn.BatchNorm1d(8), base)
    assert bn_policy is not None
    assert bn_policy.param_dtype == torch.float32
    assert bn_policy.reduce_dtype == torch.float32
    assert bn_policy.output_dtype == torch.float32
    # Non-BatchNorm keeps the base policy unchanged.
    assert _module_mp_policy(nn.Linear(8, 8), base) is base
    # No base policy -> no override (full precision everywhere already).
    assert _module_mp_policy(nn.BatchNorm1d(8), None) is None


def test_recursive_sharded_shards_batchnorm_under_bf16(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#324: a BN-bearing model shards under bf16 FSDP; BN stays fp32 and finite."""
    with _one_rank_mesh(tmp_path, monkeypatch, {"dp": 1}):
        torch.manual_seed(0)
        out = RecursiveSharded.Config(
            mesh_dim="dp",
            module_types=(_BNBlock,),
            mp_param_dtype=torch.bfloat16,
            mp_reduce_dtype=torch.bfloat16,
        ).make()(_BNModel())
        bn = next(m for m in out.modules() if isinstance(m, nn.BatchNorm1d))
        weight = bn.weight
        assert isinstance(weight, DTensor)
        assert weight.dtype == torch.float32
        assert torch.isfinite(weight.to_local()).all()


def _whole_grad(param: Tensor) -> Tensor | None:
    """Return ``param``'s gradient, gathering every rank's shard of a DTensor."""
    grad = param.grad
    return grad.full_tensor() if isinstance(grad, DTensor) else grad


@pytest.mark.parametrize(
    ("mesh_dims", "build"),
    [
        ({"dp": 1}, DataParallel.Config),
        ({"dp": 1}, lambda: DataParallel.Config(gradient_as_bucket_view=True)),
        ({"dp": 1}, FullySharded.Config),
        ({"dp": 1}, lambda: RecursiveSharded.Config(module_types=(nn.Linear,))),
        ({"dp": 1, "tp": 1}, HybridSharded.Config),
    ],
    ids=[
        "data_parallel",
        "data_parallel_bucket_view",
        "fully_sharded",
        "recursive_sharded",
        "hybrid_sharded",
    ],
)
def test_strategies_train_after_an_inference_forward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mesh_dims: dict[str, int],
    build: Callable[[], Makeable[ParallelStrategyProtocol]],
) -> None:
    """The loop's warm eval is the first forward, under inference mode.

    DDP allocates its gradient buckets on the first forward, and FSDP the
    buffers it gathers parameters into. Allocated under inference mode, they
    are inference tensors, and training fails writing into them.
    """
    with _one_rank_mesh(tmp_path, monkeypatch, mesh_dims):
        torch.manual_seed(0)
        model = build().make()(_TwoLinear())
        x = torch.ones(2, 8)
        with torch.inference_mode():
            model(x)
        cast("Tensor", model(x)).sum().backward()
        grads = [_whole_grad(p) for p in model.parameters()]
    assert all(grad is not None for grad in grads), "A parameter got no gradient."


def test_tensor_parallel_lives_in_lib() -> None:
    """#298 reverses the staging: mesh-native TP is part of lib's surface."""
    train_pkg = importlib.import_module("priml.train")
    assert hasattr(train_pkg, "TensorParallel")
    assert hasattr(train_pkg, "apply_tensor_parallel")


def test_materialize_meta_initializes_centered_rmsnorm() -> None:
    """CenteredRMSNorm.weight (custom param, no torch reset) must init.

    Stay as ``to_empty`` garbage, after meta materialization.
    """
    with torch.device("meta"):
        norm = CenteredRMSNorm(CenteredRMSNorm.Config(channels_in=8))
    materialize_meta(norm, torch.device("cpu"))
    assert torch.isfinite(norm.weight).all()
    # Weight is used as ``1.0 + weight``; its init is zeros.
    # torch.equal not assert_close: to_empty garbage can be near-zero.
    assert torch.equal(norm.weight, torch.zeros(8))


def test_materialize_meta_initializes_gated_delta_net_raw_params() -> None:
    """GatedDeltaNet.dt_bias / A_log.

    Raw nn.Parameters, no reset) must hold their intended init after meta
    materialization, not garbage.
    """
    with torch.device("meta"):
        gdn = GatedDeltaNet(
            GatedDeltaNet.Config(
                channels_in=32,
                num_heads_k=2,
                num_heads_v=4,
                channels_k_head=8,
                channels_v_head=8,
            ).finalize(),
        )
    materialize_meta(gdn, torch.device("cpu"))
    assert torch.isfinite(gdn.dt_bias).all()
    assert torch.isfinite(gdn.A_log).all()
    torch.testing.assert_close(gdn.dt_bias, torch.ones_like(gdn.dt_bias))
    # A_log = log(uniform(0, 16)); finite and <= log(16).
    assert (gdn.A_log <= math.log(16.0) + 1e-4).all()


def test_a_model_may_be_placed_where_it_has_no_values() -> None:
    with torch.device("meta"):
        model = SimpleModel()
    placed = NoParallel.Config(device="meta").make()(model)
    assert all(parameter.is_meta for parameter in placed.parameters())


def test_materialize_meta_raises_on_uninitialized_param() -> None:
    """A param-bearing module whose params are never reset must fail loudly.

    Silently keep ``to_empty`` garbage.
    """

    class _Uninit(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4))  # No reset_parameters.

    with torch.device("meta"):
        mod = _Uninit()
    with pytest.raises(
        RuntimeError,
        match="not initialized after materialize",
    ) as exc_info:
        materialize_meta(mod, torch.device("cpu"))
    assert str(exc_info.value) == (
        "State not initialized after materialize (a module did not reset a "
        "parameter or buffer it constructed): ['weight']"
    )


def test_materialize_meta_raises_on_uninitialized_buffer() -> None:
    """A registered buffer left unwritten by reset_parameters must fail loudly.

    Ship ``to_empty`` garbage. The audit covers buffers, not just params.
    """

    class _UninitBuf(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4))
            self.register_buffer("stat", torch.zeros(4))

        def reset_parameters(self) -> None:
            nn.init.ones_(self.weight)  # Writes the param, forgets the buffer.

    with torch.device("meta"):
        mod = _UninitBuf()
    with pytest.raises(RuntimeError, match="not initialized after materialize"):
        materialize_meta(mod, torch.device("cpu"))


def test_materialize_meta_raises_on_partial_param_init() -> None:
    """A reset that writes only a slice leaves the rest as poison NaN.

    The ``.any()`` audit must catch the partial write, not pass it as initialized.
    """

    class _Partial(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4))

        def reset_parameters(self) -> None:
            with torch.no_grad():
                self.weight[:2] = 1.0  # Only half written.

    with torch.device("meta"):
        mod = _Partial()
    with pytest.raises(RuntimeError, match="not initialized after materialize"):
        materialize_meta(mod, torch.device("cpu"))


def test_materialize_meta_allows_integer_buffer() -> None:
    """Materialize an integer buffer whose owner resets its allocated storage."""

    class _IntBuf(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4))
            self.register_buffer("count", torch.zeros(1, dtype=torch.long))

        def reset_parameters(self) -> None:
            nn.init.ones_(self.weight)
            self.get_buffer("count").zero_()

    with torch.device("meta"):
        mod = _IntBuf()
    materialize_meta(mod, torch.device("cpu"))
    assert torch.isfinite(mod.weight).all()
    assert torch.equal(mod.get_buffer("count"), torch.zeros(1, dtype=torch.long))


def test_materialization_rejects_mixed_storage_before_discarding_weights() -> None:
    model = _TwoLinear()
    before = model.fc1.weight.detach().clone()
    model.fc2 = nn.Linear(8, 8, device="meta")
    with pytest.raises(ValueError, match="mixed") as caught:
        NoParallel.Config(device="cpu").make()(model)
    assert str(caught.value) == (
        "Cannot materialize a module with mixed meta and eager state."
    )
    assert torch.equal(model.fc1.weight, before)
    assert model.fc2.weight.is_meta


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.complex64])
def test_materialization_audits_every_nan_capable_dtype(dtype: torch.dtype) -> None:
    class ForgottenBuffer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("forgotten", torch.zeros(2, dtype=dtype))

    with torch.device("meta"):
        model = ForgottenBuffer()
    with pytest.raises(RuntimeError, match="forgotten"):
        materialize_meta(model, torch.device("cpu"))


@pytest.mark.parametrize(
    ("dtype", "extreme"),
    [(torch.uint8, 255), (torch.int8, -128), (torch.int64, -(2**63))],
)
def test_materialization_accepts_integer_extremes(
    dtype: torch.dtype,
    extreme: int,
) -> None:
    """Every integer value is a legal initial state; none can mark "unwritten"."""

    class ExtremeBuffer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("table", torch.empty(3, dtype=dtype))

        def reset_parameters(self) -> None:
            self.get_buffer("table").fill_(extreme)

    with torch.device("meta"):
        model = ExtremeBuffer()
    materialize_meta(model, torch.device("cpu"))
    assert torch.equal(
        model.get_buffer("table"),
        torch.full((3,), extreme, dtype=dtype),
    )


@pytest.mark.parametrize(
    "strategy_type",
    [FullySharded, HybridSharded, RecursiveSharded],
)
@pytest.mark.parametrize("dtype", [None, torch.bfloat16])
def test_batchnorm_is_separate_only_with_mixed_precision(
    monkeypatch: pytest.MonkeyPatch,
    strategy_type: type[FullySharded | HybridSharded | RecursiveSharded],
    dtype: torch.dtype | None,
) -> None:
    monkeypatch.setattr(parallelism, "global_device_mesh", _FakeMesh)
    sharded: list[nn.Module] = []

    def shard(module: nn.Module, **kwargs: object) -> None:
        del kwargs
        sharded.append(module)
        monkeypatch.setattr(module, "_get_fsdp_state", lambda: None, raising=False)

    monkeypatch.setattr(parallelism, "fully_shard", shard)
    config = strategy_type.Config()
    config.mp_param_dtype = dtype
    if isinstance(config, RecursiveSharded.Config):
        config.module_types = (_BNBlock,)
    model = _BNModel()
    config.make()(model)
    assert (model.block.bn in sharded) is (dtype is not None)
    assert sharded[-1] is model
    if dtype is not None:
        assert sharded.count(model.block.bn) == 1


def test_zero_match_plan_does_not_mutate_batchnorm_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(parallelism, "global_device_mesh", _FakeMesh)
    sharded: list[nn.Module] = []

    def shard(module: nn.Module, **kwargs: object) -> None:
        del kwargs
        sharded.append(module)

    monkeypatch.setattr(parallelism, "fully_shard", shard)
    config = RecursiveSharded.Config()
    config.module_types = (nn.Conv2d,)
    config.mp_param_dtype = torch.bfloat16
    with pytest.raises(ValueError, match="found 0"):
        config.make()(_BNModel())
    assert sharded == []


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8])
def test_materialization_accepts_initialized_discrete_buffers(
    dtype: torch.dtype,
) -> None:
    class InitializedBuffer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("state", torch.empty(2, dtype=dtype))

        def reset_parameters(self) -> None:
            self.get_buffer("state").fill_(True if dtype == torch.bool else 0)

    with torch.device("meta"):
        model = InitializedBuffer()
    materialize_meta(model, torch.device("cpu"))
    assert torch.equal(
        model.get_buffer("state"),
        torch.full((2,), True if dtype == torch.bool else 0, dtype=dtype),
    )


@pytest.mark.parametrize("rank", [0, 1])
def test_materialization_failure_reaches_every_rank(
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
) -> None:
    class FailingReset(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty(2, 3))

        def reset_parameters(self) -> None:
            if rank == 0:
                raise RuntimeError("injected reset failure")
            nn.init.ones_(self.weight)

    observed: list[str | None] = []

    def gather(errors: list[str | None], error: str | None) -> None:
        observed.append(error)
        errors[:] = ["injected reset failure", None]

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with torch.device("meta"):
        model = FailingReset()
    with pytest.raises(RuntimeError, match="injected reset failure"):
        materialize_meta(model, torch.device("cpu"))
    assert observed == (["injected reset failure"] if rank == 0 else [None])


# -- placement costing -----------------------------------------------------------

RANKS: Final = 4
F32: Final = torch.float32
BF: Final = torch.bfloat16


def _linear() -> nn.Module:
    """Make a 3-to-4 linear with bias: 16 float32 parameters, 64 bytes."""
    return nn.Linear(3, 4)


def test_the_costed_strategies_are_placements_and_the_rest_are_not() -> None:
    strategies: list[object] = [
        NoParallel,
        DataParallel,
        FullySharded,
        HybridSharded,
        RecursiveSharded,
        ManualDataParallel,
    ]
    assert [isinstance(strategy, Placement) for strategy in strategies] == [
        True,
        True,
        True,
        True,
        True,
        False,
    ]


def test_sharded_strategies_split_each_parameter_over_their_shard_dimension() -> None:
    mesh = {"dp": 2, "tp": RANKS}
    assert NoParallel.shards(NoParallel.Config(), {}) == 1
    assert DataParallel.shards(DataParallel.Config(), mesh) == 1
    assert FullySharded.shards(FullySharded.Config(), mesh) == 2
    assert HybridSharded.shards(HybridSharded.Config(), mesh) == RANKS
    assert RecursiveSharded.shards(RecursiveSharded.Config(), mesh) == 2
    with pytest.raises(ValueError, match="no dimension 'dp'"):
        DataParallel.shards(DataParallel.Config(), {"tp": RANKS})


def test_no_parallel_sends_nothing_and_keeps_the_memory() -> None:
    held = {"parameter": 64, "activation": 10}
    assert NoParallel.collectives(NoParallel.Config(), _linear(), {}) == Cost()
    assert NoParallel.rank_memory(NoParallel.Config(), _linear(), {}, held) == held


def test_data_parallel_all_reduces_every_gradient_after_the_backward() -> None:
    sent = DataParallel.collectives(DataParallel.Config(), _linear(), {"dp": RANKS})
    assert sent == Cost(
        cells={("bytes", "adjoint", "all_reduce", F32): 2 * 3 * 64 // RANKS},
    )
    # Each gradient travels at its own parameter's dtype.
    halved = DataParallel.collectives(
        DataParallel.Config(),
        _linear().to(BF),
        {"dp": RANKS},
    )
    assert halved == Cost(
        cells={("bytes", "adjoint", "all_reduce", BF): 2 * 3 * 32 // RANKS},
    )


def test_data_parallel_holds_a_bucket_copy_of_the_gradients_unless_viewed() -> None:
    held = {"parameter": 64, "gradient": 64}
    config = DataParallel.Config()
    assert DataParallel.rank_memory(config, _linear(), {"dp": RANKS}, held) == {
        "parameter": 64,
        "gradient": 2 * 64,
    }
    # The buckets exist whether or not the peak held any gradient.
    assert DataParallel.rank_memory(
        config,
        _linear(),
        {"dp": RANKS},
        {"parameter": 64},
    ) == {"parameter": 64, "gradient": 64}
    config.gradient_as_bucket_view = True
    assert DataParallel.rank_memory(config, _linear(), {"dp": RANKS}, held) == held


def test_a_strategy_names_the_mesh_dimension_it_lacks() -> None:
    with pytest.raises(ValueError, match="no dimension") as caught:
        DataParallel.collectives(DataParallel.Config(), _linear(), {"tp": RANKS})
    assert str(caught.value) == "mesh {'tp': 4} has no dimension 'dp'."


def test_fully_sharded_gathers_before_each_pass_and_reduce_scatters_after() -> None:
    sent = FullySharded.collectives(FullySharded.Config(), _linear(), {"dp": RANKS})
    share = 3 * 64 // RANKS
    assert sent == Cost(
        cells={
            ("bytes", "primal", "all_gather", F32): share,
            ("bytes", "adjoint", "all_gather", F32): share,
            ("bytes", "adjoint", "reduce_scatter", F32): share,
        },
    )


def test_fully_sharded_kept_after_the_forward_gathers_once() -> None:
    config = FullySharded.Config()
    config.reshard_after_forward = False
    sent = FullySharded.collectives(config, _linear(), {"dp": RANKS})
    assert sent["bytes", "adjoint", "all_gather", F32] == 0
    assert sent["bytes", "primal", "all_gather", F32] == 3 * 64 // RANKS


def test_fully_sharded_moves_parameters_at_the_mixed_precision_dtype() -> None:
    config = FullySharded.Config()
    config.mp_param_dtype = BF
    sent = FullySharded.collectives(config, _linear(), {"dp": RANKS})
    assert sent["bytes", "primal", "all_gather", BF] == 3 * 32 // RANKS
    # The reduction defaults to the parameter dtype, as FSDP2's does.
    assert sent["bytes", "adjoint", "reduce_scatter", BF] == 3 * 32 // RANKS
    assert sent[F32].sum() == 0


def test_mixed_precision_keeps_batch_norm_in_float32() -> None:
    config = FullySharded.Config()
    config.mp_param_dtype = BF
    model = nn.Sequential(nn.Linear(3, 4, bias=False), nn.BatchNorm1d(4))
    sent = FullySharded.collectives(config, model, {"dp": RANKS})
    # The linear's 12 weights gather in bfloat16; the norm's 8 in float32.
    assert sent["bytes", "primal", "all_gather", BF] == 3 * 24 // RANKS
    assert sent["bytes", "primal", "all_gather", F32] == 3 * 32 // RANKS


def test_fully_sharded_divides_owned_memory_and_holds_one_whole_unit() -> None:
    held = {"parameter": 64, "gradient": 64, "optimizer": 130, "activation": 10}
    per_rank = FullySharded.rank_memory(
        FullySharded.Config(),
        _linear(),
        {"dp": RANKS},
        held,
    )
    # The one unit is the whole model, gathered to compute and to reduce; a
    # shard that does not divide evenly rounds up to whole bytes.
    assert per_rank == {
        "parameter": 64 // RANKS + 64,
        "gradient": 64 // RANKS + 64,
        "optimizer": 33,
        "activation": 10,
    }


def test_recursive_sharding_keeps_the_root_gathered_through_the_backward() -> None:
    config = RecursiveSharded.Config()
    config.module_types = (nn.Linear,)
    model = nn.Sequential(nn.Linear(3, 4, bias=False), nn.LayerNorm(4))
    sent = RecursiveSharded.collectives(config, model, {"dp": RANKS})
    linear, norm = 48, 32
    assert sent["bytes", "primal", "all_gather", F32] == 3 * (linear + norm) // RANKS
    assert sent["bytes", "adjoint", "all_gather", F32] == 3 * linear // RANKS
    held = RecursiveSharded.rank_memory(
        config,
        model,
        {"dp": RANKS},
        {"parameter": linear + norm},
    )
    # Each rank holds a quarter, plus the largest unit whole while it computes.
    assert held == {"parameter": (linear + norm) // RANKS + linear, "gradient": linear}


def test_hybrid_sharding_all_reduces_each_shard_across_replicas() -> None:
    mesh = {"dp": 2, "tp": RANKS}
    sent = HybridSharded.collectives(HybridSharded.Config(), _linear(), mesh)
    assert sent["bytes", "adjoint", "reduce_scatter", F32] == 3 * 64 // RANKS
    # Each replica holds a quarter of the gradients and halves the all-reduce.
    assert sent["bytes", "adjoint", "all_reduce", F32] == 2 * (64 // RANKS) // 2
    # Each unit reduces at its own dtype; units sharing one add up.
    config = HybridSharded.Config()
    config.mp_param_dtype = BF
    two = nn.Sequential(nn.Linear(3, 4, bias=False), nn.BatchNorm1d(4))
    sent = HybridSharded.collectives(config, two, mesh)
    assert sent["bytes", "adjoint", "all_reduce", F32] == 2 * (32 // RANKS) // 2
    assert sent["bytes", "adjoint", "all_reduce", BF] == 2 * (24 // RANKS) // 2
    stacked = nn.Sequential(nn.BatchNorm1d(4), nn.BatchNorm1d(4))
    sent = HybridSharded.collectives(config, stacked, mesh)
    assert sent["bytes", "adjoint", "all_reduce", F32] == 2 * (64 // RANKS) // 2
    held = HybridSharded.rank_memory(
        HybridSharded.Config(),
        _linear(),
        mesh,
        {"optimizer": 128},
    )
    assert held == {"optimizer": 128 // RANKS, "parameter": 64, "gradient": 64}


def test_cost_adds_a_strategys_collectives_to_the_trace() -> None:
    table = cost(
        Linear.Config(3, 4),
        torch.randn(2, 3),
        parallelism=FullySharded.Config(),
        mesh={"dp": RANKS},
    )
    assert table["bytes", "adjoint", "reduce_scatter", F32] == 3 * 48 // RANKS


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
