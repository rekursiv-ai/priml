from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock, call

import hashlib
import os
import random
import secrets

from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh

import numpy as np
import pytest
import torch

from priml.math import seed
from priml.math.seed import (
    RngState,
    dataloader_worker_init_fn,
    enable_determinism,
    get_rng_state,
    make_seed,
    numpy_rng,
    salt,
    set_rng_state,
    set_seed_distributed,
    set_seed_local,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


def test_make_seed_returns_nonzero():
    seed = make_seed()
    assert seed > 0
    assert seed < 2**63  # PyTorch / numpy accept 64-bit seeds.


def test_make_seed_replaces_zero_entropy_with_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    randbits = MagicMock(return_value=0)
    monkeypatch.setattr(secrets, "randbits", randbits)
    assert make_seed() == 1
    randbits.assert_called_once_with(63)


def test_make_seed_distinct_consecutive_calls():
    """Successive calls must differ.

    OS entropy makes this overwhelmingly likely; the failure probability is ~2^-63.
    """
    seeds = {make_seed() for _ in range(100)}
    assert len(seeds) == 100


def test_set_seed_with_explicit_value():
    seed = set_seed_local(seed=42)
    assert seed == 42
    assert torch.initial_seed() == salt("torch", 42)


def test_set_seed_local_produces_exact_component_draws() -> None:
    seed_value = 42
    local_seed = set_seed_local(seed_value)

    expected_torch = torch.Generator().manual_seed(salt("torch", local_seed))
    expected_numpy = np.random.Generator(np.random.PCG64(salt("numpy", local_seed)))
    expected_python = random.Random(salt("python", local_seed))  # noqa: S311 -- Deterministic reference stream for the seed contract.
    expected_legacy = np.random.RandomState(salt("numpy_legacy", local_seed))

    torch.testing.assert_close(
        torch.rand(4),
        torch.rand(4, generator=expected_torch),
        rtol=0,
        atol=0,
    )
    np.testing.assert_array_equal(numpy_rng.random(4), expected_numpy.random(4))
    assert random.random() == expected_python.random()  # noqa: S311 -- Compare deterministic reference stream.
    np.testing.assert_array_equal(
        np.random.random(4),  # noqa: NPY002 -- Check exact legacy-global RNG output.
        expected_legacy.random_sample(4),
    )


def test_set_seed_local_logs_exact_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    info = MagicMock()
    monkeypatch.setattr(seed.logger, "info", info)
    set_seed_local(42)
    info.assert_called_once_with("Using seed: %d", 42)


def test_set_seed_generates_when_none():
    seed = set_seed_local(seed=None)
    assert seed > 0
    assert torch.initial_seed() == salt("torch", seed)


def test_set_seed_reproducibility():
    set_seed_local(seed=123)
    rand1 = torch.rand(5)
    np_rand1 = numpy_rng.random(5)
    py_rand1 = random.random()  # noqa: S311 -- The test samples the standard generator to compare deterministic seeding.

    set_seed_local(seed=123)
    rand2 = torch.rand(5)
    np_rand2 = numpy_rng.random(5)
    py_rand2 = random.random()  # noqa: S311 -- The test samples the standard generator to compare deterministic seeding.

    torch.testing.assert_close(rand1, rand2)
    assert np.array_equal(np_rand1, np_rand2)
    assert py_rand1 == py_rand2


@pytest.mark.gpu_torch_cuda
def test_set_seed_reproducibility_on_cuda() -> None:
    """The CPU reproducibility check above misses the case readers actually rely on.

    -- CUDA RNG reproducibility. Cover at least the single-device path so a regression
    in the per-device seeding loop fires here, not only in the ``device_count() >= 2``
    test that skips on most CI.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    # Force initialization so set_seed_local runs the per-device loop.
    torch.zeros(1, device="cuda")

    set_seed_local(seed=123)
    a = torch.rand(5, device="cuda")
    set_seed_local(seed=123)
    b = torch.rand(5, device="cuda")
    torch.testing.assert_close(a, b)


def _mock_broadcast_fill(tensor: Tensor, **_kwargs: object) -> None:
    tensor.fill_(100)


def _capture_broadcast(sink: list[Tensor]) -> Callable[..., None]:
    def capture(tensor: Tensor, *_args: object, **_kwargs: object) -> None:
        sink.append(tensor.detach().clone())

    return capture


def _patch_dist(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rank: int,
    initialized: bool = True,
    backend: str = "gloo",
    broadcast: Callable[..., None] | None = None,
) -> list[Tensor]:
    """Patch ``torch.distributed`` symbols and return the broadcast sink."""
    sink: list[Tensor] = []

    def _is_initialized() -> bool:
        return initialized

    def _get_rank(*_a: object, **_k: object) -> int:
        return rank

    def _get_backend(*_a: object, **_k: object) -> str:
        return backend

    monkeypatch.setattr(torch.distributed, "is_initialized", _is_initialized)
    monkeypatch.setattr(torch.distributed, "get_rank", _get_rank)
    monkeypatch.setattr(torch.distributed, "get_backend", _get_backend)
    monkeypatch.setattr(
        torch.distributed,
        "broadcast",
        broadcast if broadcast is not None else _capture_broadcast(sink),
    )
    return sink


@pytest.mark.parametrize(
    ("rank", "broadcast", "mesh", "salt_by_rank", "expected_local_salt"),
    [
        pytest.param(0, None, None, False, None, id="rank0_no_salt"),
        pytest.param(
            0,
            None,
            MagicMock(get_local_rank=MagicMock(return_value=2)),
            True,
            ("rank", 2, 100),
            id="rank0_mesh_salt",
        ),
        pytest.param(
            1,
            _mock_broadcast_fill,
            None,
            True,
            ("rank", 1, 100),
            id="rank1_global_salt",
        ),
        pytest.param(1, _mock_broadcast_fill, None, False, None, id="rank1_no_salt"),
    ],
)
def test_set_seed_distributed_salting_combinations(
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
    broadcast: Callable[..., None] | None,
    mesh: MagicMock | None,
    salt_by_rank: bool,
    *,
    expected_local_salt: tuple[str, int, int] | None,
) -> None:
    """Salting matrix: rank × broadcast-fill × mesh × salt_by_rank.

    Asserts that every backend (torch CPU, Python random, numpy_rng)
    receives a per-component-salted seed derived from the broadcast
    base. The previous five tests pinned ``torch.initial_seed`` only;
    a regression that dropped Python or NumPy seeding would have stayed
    green. Compare exact expected states so the test is independent of
    whatever seed a previous test left behind.
    """
    _patch_dist(monkeypatch, rank=rank, broadcast=broadcast)
    base_seed, local_seed = set_seed_distributed(
        seed=100,
        mesh=cast(DeviceMesh | None, mesh),
        salt_by_rank=salt_by_rank,
    )
    assert base_seed == 100

    if expected_local_salt is not None:
        expected_local_seed = salt(*expected_local_salt)
    else:
        # salt_by_rank=False means the local seed equals the base.
        expected_local_seed = 100
    assert local_seed == expected_local_seed
    assert torch.initial_seed() == salt("torch", expected_local_seed)
    assert (
        random.getstate()
        == random.Random(  # noqa: S311 -- The test constructs an isolated generator as the deterministic reference.
            salt("python", expected_local_seed),
        ).getstate()
    )
    assert (
        numpy_rng.bit_generator.state
        == np.random.PCG64(salt("numpy", expected_local_seed)).state
    )


def test_local_salt_emits_exact_log_messages(caplog: pytest.LogCaptureFixture) -> None:
    mesh = MagicMock(get_local_rank=MagicMock(return_value=3))
    with caplog.at_level("INFO", logger="priml.math.seed"):
        mesh_seed = seed._local_salt(
            base_seed=100,
            salt_by_rank=True,
            mesh=cast(DeviceMesh, mesh),
            global_rank=9,
        )
        global_seed = seed._local_salt(
            base_seed=100,
            salt_by_rank=True,
            mesh=None,
            global_rank=9,
        )
        base_seed = seed._local_salt(
            base_seed=100,
            salt_by_rank=False,
            mesh=None,
            global_rank=9,
        )

    assert [(record.msg, record.args) for record in caplog.records] == [
        ("seed=%d salted by (mesh) local_rank=%d; this_seed=%d.", (100, 3, mesh_seed)),
        ("seed=%d salted by global_rank=%d; this_seed=%d.", (100, 9, global_seed)),
        ("seed=%d not salted.", (100,)),
    ]
    assert mesh_seed == salt("rank", 3, 100)
    assert global_seed == salt("rank", 9, 100)
    assert base_seed == 100


def test_set_seed_distributed_returns_base_then_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return order: ``(base_seed, local_seed)``.

    The base seed (what came off the wire) is the primary value
    callers store; the locally-salted seed is derived metadata.
    Earlier convention had the opposite order; flipped because every
    call site discarded the salted value first.
    """
    _patch_dist(monkeypatch, rank=0)
    base, local = set_seed_distributed(seed=100, mesh=None, salt_by_rank=False)
    assert base == 100
    assert local == 100  # salt_by_rank=False means equal here.


def test_set_seed_distributed_rank0_generates_when_seed_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When ``seed=None``, rank 0 draws from OS entropy and broadcasts."""
    sink = _patch_dist(monkeypatch, rank=0)
    base_seed, local_seed = set_seed_distributed(
        seed=None,
        mesh=None,
        salt_by_rank=True,
    )
    assert base_seed > 0
    assert local_seed > 0
    assert len(sink) == 1


def test_set_seed_distributed_broadcast_carries_user_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The broadcast tensor must actually contain the seed rank 0 chose."""
    sink = _patch_dist(monkeypatch, rank=0)
    base_seed, _local_seed = set_seed_distributed(
        seed=999,
        mesh=None,
        salt_by_rank=True,
    )
    assert base_seed == 999
    assert int(sink[0].item()) == 999


def test_set_seed_distributed_broadcasts_exact_tensor_from_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broadcast = MagicMock(side_effect=_mock_broadcast_fill)
    _patch_dist(monkeypatch, rank=1, broadcast=broadcast)

    base_seed, local_seed = set_seed_distributed(seed=999, salt_by_rank=False)

    tensor = cast(Tensor, broadcast.call_args.args[0])
    assert tensor.shape == torch.Size([])
    assert tensor.dtype is torch.long
    assert tensor.device == torch.device("cpu")
    assert tensor.item() == 100
    assert broadcast.call_args.kwargs == {"src": 0}
    assert (base_seed, local_seed) == (100, 100)


def test_set_seed_distributed_constructs_exact_cpu_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tensor_factory = MagicMock(wraps=torch.tensor)
    zeros_factory = MagicMock(wraps=torch.zeros)
    monkeypatch.setattr(torch, "tensor", tensor_factory)
    monkeypatch.setattr(torch, "zeros", zeros_factory)
    broadcast = MagicMock(side_effect=_mock_broadcast_fill)
    _patch_dist(monkeypatch, rank=0, broadcast=broadcast)

    assert set_seed_distributed(seed=999, salt_by_rank=False) == (100, 100)

    tensor_factory.assert_called_once_with(
        999,
        dtype=torch.long,
        device=torch.device("cpu"),
    )
    zeros_factory.assert_not_called()
    assert broadcast.call_args.kwargs == {"src": 0}


def test_set_seed_distributed_constructs_exact_nonroot_cpu_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tensor_factory = MagicMock(wraps=torch.tensor)
    zeros_factory = MagicMock(wraps=torch.zeros)
    monkeypatch.setattr(torch, "tensor", tensor_factory)
    monkeypatch.setattr(torch, "zeros", zeros_factory)
    broadcast = MagicMock(side_effect=_mock_broadcast_fill)
    _patch_dist(monkeypatch, rank=1, broadcast=broadcast)

    assert set_seed_distributed(seed=999, salt_by_rank=False) == (100, 100)

    tensor_factory.assert_not_called()
    zeros_factory.assert_called_once_with(
        (),
        dtype=torch.long,
        device=torch.device("cpu"),
    )
    assert broadcast.call_args.kwargs == {"src": 0}


def test_set_seed_distributed_broadcast_tensor_shape_matches_across_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 0 and rank>0 must produce a broadcast tensor of identical shape, dtype.

    And device. NCCL rejects shape/device mismatch; this is the bug pattern reviewers
    caught -- mocks accepted any tensor, so a 0-d vs 1-d mismatch shipped.
    """
    sink0 = _patch_dist(monkeypatch, rank=0)
    set_seed_distributed(seed=42, mesh=None, salt_by_rank=False)
    rank0_tensor = sink0[0]
    sink1 = _patch_dist(monkeypatch, rank=1)
    set_seed_distributed(seed=42, mesh=None, salt_by_rank=False)
    rank1_tensor = sink1[0]
    assert rank0_tensor.shape == rank1_tensor.shape, (
        f"rank 0 shape {rank0_tensor.shape} != rank 1 shape {rank1_tensor.shape}",
    )
    assert rank0_tensor.dtype == rank1_tensor.dtype
    assert rank0_tensor.device == rank1_tensor.device


def test_set_seed_distributed_raises_on_nccl_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NCCL backend requires CUDA.

    If a caller declares ``backend=nccl`` on a host with no CUDA devices, fail
    explicitly instead of letting ``torch.cuda.current_device()`` raise the opaque "No
    CUDA GPUs are available" error.
    """
    _patch_dist(monkeypatch, rank=0, backend="nccl")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(
        ValueError,
        match=r"\ANCCL backend declared but no CUDA devices are available; "
        r"use gloo for CPU-only distributed training\.\Z",
    ) as exc_info:
        set_seed_distributed(seed=42, mesh=None, salt_by_rank=False)
    assert str(exc_info.value) == (
        "NCCL backend declared but no CUDA devices are available; "
        "use gloo for CPU-only distributed training."
    )


@pytest.mark.gpu_torch_cuda
def test_set_seed_distributed_uses_cuda_tensor_on_nccl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NCCL requires CUDA tensors.

    ``dist.broadcast(<cpu>)`` on a NCCL process group raises 'Tensors must be CUDA and
    dense'. The construction must consult ``dist.get_backend()`` and place the tensor on
    the current CUDA device when backend is nccl.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    sink = _patch_dist(monkeypatch, rank=0, backend="nccl")
    set_seed_distributed(seed=42, mesh=None, salt_by_rank=False)
    assert sink[0].device.type == "cuda"


def test_set_seed_distributed_uses_cpu_tensor_on_gloo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gloo is happy with CPU tensors and avoids a CUDA context."""
    sink = _patch_dist(monkeypatch, rank=0, backend="gloo")
    set_seed_distributed(seed=42, mesh=None, salt_by_rank=False)
    assert sink[0].device.type == "cpu"


def test_set_seed_distributed_asserts_initialized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling without an initialized process group is a programmer error.

    ``dist.get_rank()`` would raise an opaque RuntimeError mid- function; surface the
    precondition at the boundary instead.
    """
    _patch_dist(monkeypatch, rank=0, initialized=False)
    with pytest.raises(
        ValueError,
        match=r"\Aset_seed_distributed requires an initialized default process group; "
        r"call dist\.init_process_group\(\.\.\.\) first or use set_seed_local\.\Z",
    ) as exc_info:
        set_seed_distributed(seed=42, mesh=None, salt_by_rank=False)
    assert str(exc_info.value) == (
        "set_seed_distributed requires an initialized default process group; "
        "call dist.init_process_group(...) first or use set_seed_local."
    )


def test_set_seed_distributed_default_salts_by_global_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dist(monkeypatch, rank=2, broadcast=_mock_broadcast_fill)

    base_seed, local_seed = set_seed_distributed(seed=999)

    assert base_seed == 100
    assert local_seed == salt("rank", 2, 100)


def test_set_seed_distributed_rank_n_does_not_use_user_seed_arg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On rank>0 the broadcast result wins; the user-supplied seed argument is.

    Informational only. Pin that contract so the renamed ``base_seed`` (vs the original
    shadowed ``seed``) stays correct.
    """
    _patch_dist(monkeypatch, rank=1, broadcast=_mock_broadcast_fill)
    base_seed, local_seed = set_seed_distributed(
        seed=999,
        mesh=None,
        salt_by_rank=False,
    )
    # _mock_broadcast_fill writes 100, not 999.
    assert base_seed == 100
    assert local_seed == 100


@pytest.mark.gpu_torch_cuda
def test_set_seed_local_seeds_each_visible_cuda_device() -> None:
    """``set_seed_local`` must seed device i with ``salt("cuda", i, seed)``.

    ``torch.cuda.manual_seed`` seeds the *current* device, not the device
    whose index is passed; a naive ``for i in range(device_count)`` loop
    overwrites the active device's seed once per iteration and leaves the
    other devices unseeded by us. The contract is per-device unique
    streams, so check each device's ``initial_seed`` reflects its own
    salted seed.
    """
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires >= 2 visible CUDA devices")

    # ``set_seed_local`` skips the per-device seeding loop when CUDA is
    # not yet initialized (deferred to lazy init). Force initialization
    # so this test exercises the explicit path.
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.zeros(1, device="cuda")

    set_seed_local(seed=42)
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            assert torch.cuda.initial_seed() == salt("cuda", i, 42), (
                f"device {i}: expected salt('cuda', {i}, 42), "
                f"got {torch.cuda.initial_seed()}"
            )


def _baseline_state_without_cuda() -> RngState:
    return {
        "python": random.getstate(),
        "numpy": numpy_rng.bit_generator.state,
        "torch": torch.get_rng_state(),
    }


def _record_set_rng_state_all(
    sink: list[list[Tensor]],
) -> Callable[[Iterable[Tensor]], None]:
    def capture(states: Iterable[Tensor]) -> None:
        sink.append(list(states))

    return capture


def test_set_seed_local_seeds_each_cuda_device_without_cuda_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manual_seed = MagicMock()
    device = MagicMock(side_effect=nullcontext)
    monkeypatch.setattr(torch, "manual_seed", MagicMock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(torch.cuda, "manual_seed", manual_seed)

    set_seed_local(seed=42)

    device.assert_has_calls([call(0), call(1)])
    assert manual_seed.call_args_list == [
        call(salt("cuda", 0, 42)),
        call(salt("cuda", 1, 42)),
    ]


@pytest.mark.parametrize("rank", [0, 1])
def test_set_seed_distributed_constructs_nccl_tensor_on_current_device(
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
) -> None:
    tensor_factory = MagicMock(return_value=torch.tensor(999))
    zeros_factory = MagicMock(return_value=torch.tensor(0))
    monkeypatch.setattr(torch, "tensor", tensor_factory)
    monkeypatch.setattr(torch, "zeros", zeros_factory)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    sink = _patch_dist(
        monkeypatch,
        rank=rank,
        backend="nccl",
        broadcast=_mock_broadcast_fill if rank else None,
    )

    expected_seed = 999 if rank == 0 else 100
    assert set_seed_distributed(seed=999, salt_by_rank=False) == (
        expected_seed,
        expected_seed,
    )
    assert torch.device("cuda:1") == torch.device("cuda", 1)

    if rank == 0:
        tensor_factory.assert_called_once_with(
            999,
            dtype=torch.long,
            device=torch.device("cuda", 1),
        )
        zeros_factory.assert_not_called()
    else:
        tensor_factory.assert_not_called()
        zeros_factory.assert_called_once_with(
            (),
            dtype=torch.long,
            device=torch.device("cuda", 1),
        )
    if rank == 0:
        assert len(sink) == 1
        assert sink[0].shape == torch.Size([])
        assert sink[0].dtype is torch.long


def test_set_rng_state_raises_when_cuda_states_exceed_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict policy: ``len(cuda_states) != n_devices`` is an error.

    Multi-GPU checkpoints restored on fewer GPUs is the common silent-
    truncation footgun. The caller must explicitly slice the state list
    if they want to opt out; we will not paper over the mismatch.
    """
    set_all_calls: list[list[Tensor]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        _record_set_rng_state_all(set_all_calls),
    )
    state = _baseline_state_without_cuda()
    state["cuda"] = [
        torch.zeros(16, dtype=torch.uint8),
        torch.ones(16, dtype=torch.uint8),
    ]

    with pytest.raises(ValueError, match="CUDA RNG state mismatch"):
        set_rng_state(state)
    assert set_all_calls == []


def test_set_rng_state_raises_when_cuda_states_below_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Symmetric to the over-count case: silent partial restore is the deeper bug.

    Not just truncation. A short list leaves the tail devices on whatever startup state
    they had, which is the same kind of silent footgun.
    """
    set_all_calls: list[list[Tensor]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        _record_set_rng_state_all(set_all_calls),
    )
    state = _baseline_state_without_cuda()
    state["cuda"] = [torch.zeros(16, dtype=torch.uint8)]

    with pytest.raises(ValueError, match="CUDA RNG state mismatch"):
        set_rng_state(state)
    assert set_all_calls == []


def test_set_rng_state_raises_when_cuda_states_present_but_no_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CUDA checkpoint restored on a CPU-only host is also a mismatch.

    Silent drop hides env mis-config (container missing the GPU). Force
    the caller to acknowledge the topology change.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    state = _baseline_state_without_cuda()
    state["cuda"] = [torch.zeros(16, dtype=torch.uint8)]

    with pytest.raises(ValueError, match="CUDA RNG state mismatch"):
        set_rng_state(state)


def test_set_rng_state_restores_when_count_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Happy path: equal-count restore calls ``set_rng_state_all`` once."""
    set_all_calls: list[list[Tensor]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        _record_set_rng_state_all(set_all_calls),
    )
    state = _baseline_state_without_cuda()
    state["cuda"] = [
        torch.zeros(16, dtype=torch.uint8),
        torch.ones(16, dtype=torch.uint8),
    ]

    set_rng_state(state)

    assert len(set_all_calls) == 1
    assert len(set_all_calls[0]) == 2


def _fake_device_identity(index: int) -> str:
    """Stand in for the CUDA device probe on a host without CUDA initialized."""
    return f"cuda:{index}"


def test_cuda_device_identity_uses_uuid_then_fallback_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    properties = _DeviceProperties(uuid=None, pci_bus_id="0000:03:00.0")
    get_properties = MagicMock(return_value=properties)
    monkeypatch.setattr(torch.cuda, "get_device_properties", get_properties)

    assert seed._cuda_device_identity(2) == "0000:03:00.0"
    get_properties.assert_called_once_with(2)
    assert properties.uuid is None
    assert properties.pci_bus_id == "0000:03:00.0"


def test_cuda_device_identity_falls_back_to_name_when_attributes_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    properties = SimpleNamespace(name="cpu-test-gpu")
    get_properties = MagicMock(return_value=properties)
    monkeypatch.setattr(torch.cuda, "get_device_properties", get_properties)

    assert seed._cuda_device_identity(1) == "cpu-test-gpu"
    get_properties.assert_called_once_with(1)


def test_cuda_device_identity_falls_back_to_the_index_when_unnamed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        MagicMock(return_value=SimpleNamespace(name="")),
    )
    assert seed._cuda_device_identity(3) == "cuda:3"


def test_enable_determinism_turns_off_the_nondeterministic_sdpa_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash, efficient = MagicMock(), MagicMock()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cuda, "enable_flash_sdp", flash)
    monkeypatch.setattr(torch.backends.cuda, "enable_mem_efficient_sdp", efficient)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    algorithms_enabled = torch.are_deterministic_algorithms_enabled()
    warn_only_enabled = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        enable_determinism(cudnn=False, sdpa=False)
        flash.assert_not_called()
        efficient.assert_not_called()
        enable_determinism(cudnn=False, sdpa=True)
    finally:
        torch.use_deterministic_algorithms(
            algorithms_enabled,
            warn_only=warn_only_enabled,
        )
    flash.assert_called_once_with(False)
    efficient.assert_called_once_with(False)


def test_enable_determinism_turns_every_nondeterministic_path_off_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash = MagicMock()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cuda, "enable_flash_sdp", flash)
    monkeypatch.setattr(torch.backends.cuda, "enable_mem_efficient_sdp", MagicMock())
    monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    algorithms_enabled = torch.are_deterministic_algorithms_enabled()
    warn_only_enabled = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        enable_determinism()
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(
            algorithms_enabled,
            warn_only=warn_only_enabled,
        )
    assert torch.backends.cudnn.deterministic
    flash.assert_called_once_with(False)


@pytest.mark.parametrize(
    ("cudnn_available", "expected_benchmark", "expected_deterministic"),
    [(True, False, True), (False, True, False)],
)
def test_enable_determinism_configures_cudnn_only_when_available(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cudnn_available: bool,
    expected_benchmark: bool,
    expected_deterministic: bool,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: cudnn_available)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    algorithms_enabled = torch.are_deterministic_algorithms_enabled()
    warn_only_enabled = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        enable_determinism(cudnn=True, sdpa=False)
    finally:
        torch.use_deterministic_algorithms(
            algorithms_enabled,
            warn_only=warn_only_enabled,
        )
    assert torch.backends.cudnn.benchmark is expected_benchmark
    assert torch.backends.cudnn.deterministic is expected_deterministic


def test_cuda_entries_are_droppable_by_the_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CPU run on a GPU host narrows the capture itself, without an API knob.

    Keeping CUDA state a CPU run never advances makes resume equality
    host-dependent, so the caller pops it; ``set_rng_state`` then takes the
    no-CUDA path.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_rng_state_all",
        lambda: [torch.zeros(8, dtype=torch.uint8)],
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(seed, "_cuda_device_identity", _fake_device_identity)

    state = get_rng_state()
    assert "cuda" in state
    assert [device.shape for device in state["cuda"]] == [(8,)]
    assert state.get("cuda_uuids") == ["cuda:0"]

    state.pop("cuda", None)
    state.pop("cuda_uuids", None)

    assert {"python", "numpy", "torch"} <= set(state)
    set_rng_state(state)


def test_set_rng_state_without_numpy_key_restores_the_rest() -> None:
    """Checkpoints predating numpy tracking must still resume, not KeyError."""
    legacy: RngState = {"python": random.getstate(), "torch": torch.get_rng_state()}
    pre_numpy = numpy_rng.bit_generator.state

    set_rng_state(legacy)

    # ``numpy`` is untouched rather than restored: the state simply is not there.
    assert numpy_rng.bit_generator.state == pre_numpy


def test_set_rng_state_no_cuda_key_does_not_touch_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A state without a ``cuda`` key must not call into ``torch.cuda``.

    This is the legitimate "saved on CPU, restored anywhere" case.
    """
    set_all_calls: list[list[Tensor]] = []
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        _record_set_rng_state_all(set_all_calls),
    )

    set_rng_state(_baseline_state_without_cuda())

    assert set_all_calls == []


def test_enable_determinism_warns_on_cublas_env_overwrite(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """If the caller already set ``CUBLAS_WORKSPACE_CONFIG`` to a different value.

    ``enable_determinism`` must not silently clobber it. Log a warning so the divergence
    is visible.
    """
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    algorithms_enabled = torch.are_deterministic_algorithms_enabled()
    warn_only_enabled = torch.is_deterministic_algorithms_warn_only_enabled()

    try:
        with caplog.at_level("WARNING", logger="priml.math.seed"):
            enable_determinism(cudnn=False, sdpa=False)
    finally:
        torch.use_deterministic_algorithms(
            algorithms_enabled,
            warn_only=warn_only_enabled,
        )

    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    assert any("CUBLAS_WORKSPACE_CONFIG" in r.message for r in caplog.records), (
        f"expected CUBLAS env warning; got: {[r.message for r in caplog.records]}"
    )


def test_enable_determinism_warns_when_called_after_cuda_init(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``CUBLAS_WORKSPACE_CONFIG`` must be set before CUDA context creation or it.

    Has no effect. Surface the precondition violation as a warning so the operator sees
    that determinism may not have taken effect.
    """
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    algorithms_enabled = torch.are_deterministic_algorithms_enabled()
    warn_only_enabled = torch.is_deterministic_algorithms_warn_only_enabled()

    try:
        with caplog.at_level("WARNING", logger="priml.math.seed"):
            enable_determinism(cudnn=False, sdpa=False)
    finally:
        torch.use_deterministic_algorithms(
            algorithms_enabled,
            warn_only=warn_only_enabled,
        )
    assert any("after CUDA initialization" in r.message for r in caplog.records), (
        f"expected post-init warning; got: {[r.message for r in caplog.records]}"
    )


def test_enable_determinism_sets_cublas_env_when_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the env var is unset, ``enable_determinism`` sets it to the.

    Deterministic value. No warning needed.
    """
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    algorithms_enabled = torch.are_deterministic_algorithms_enabled()
    warn_only_enabled = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        enable_determinism(cudnn=False, sdpa=False)
    finally:
        torch.use_deterministic_algorithms(
            algorithms_enabled,
            warn_only=warn_only_enabled,
        )
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_dataloader_worker_init_fn_sets_exact_component_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_id, torch_seed = 4, 0x1_0000_0041
    monkeypatch.setattr(torch, "initial_seed", lambda: torch_seed)
    worker_seed = torch_seed % 2**32

    dataloader_worker_init_fn(worker_id)

    expected_python = random.Random(  # noqa: S311 -- Deterministic reference state for the worker-seed contract.
        salt("python_worker", worker_id, worker_seed),
    )
    expected_numpy = np.random.Generator(
        np.random.PCG64(salt("numpy_worker", worker_id, worker_seed)),
    )
    legacy_seed = salt("numpy_legacy_worker", worker_id, worker_seed)
    expected_legacy = np.random.RandomState(legacy_seed).random_sample(5)
    assert random.getstate() == expected_python.getstate()
    assert numpy_rng.bit_generator.state == expected_numpy.bit_generator.state
    np.testing.assert_array_equal(np.random.random(5), expected_legacy)  # noqa: NPY002 -- Verify the legacy global RNG stream.


def test_dataloader_worker_init_fn_decorrelates_numpy_streams() -> None:
    """Module-level ``numpy_rng`` (and ``random`` / legacy ``np.random``) inherits.

    Identical state across forked DataLoader workers. Provide a
    ``dataloader_worker_init_fn`` helper that reseeds per worker.
    """
    set_seed_local(seed=100)
    pristine_numpy = numpy_rng.bit_generator.state

    dataloader_worker_init_fn(0)
    state_worker0 = numpy_rng.bit_generator.state

    # Reset and run a different worker id.
    numpy_rng.bit_generator.state = pristine_numpy
    dataloader_worker_init_fn(1)
    state_worker1 = numpy_rng.bit_generator.state

    assert state_worker0 != state_worker1, (
        "dataloader_worker_init_fn(0) and (1) produced identical numpy "
        "state -- workers will draw correlated random sequences"
    )


def test_dataloader_worker_init_fn_reseeds_legacy_numpy_global() -> None:
    """Same fork hazard applies to ``np.random``."""
    set_seed_local(seed=100)
    dataloader_worker_init_fn(0)
    a = np.random.rand(3)  # noqa: NPY002 -- The regression test exercises the legacy reseed contract.
    dataloader_worker_init_fn(0)
    b = np.random.rand(3)  # noqa: NPY002 -- The regression test exercises the legacy reseed contract.
    assert np.array_equal(a, b), "worker init must be deterministic per worker_id"
    dataloader_worker_init_fn(1)
    c = np.random.rand(3)  # noqa: NPY002 -- The regression test exercises the legacy reseed contract.
    assert not np.array_equal(a, c), "worker 0 and worker 1 must differ"


def test_unsupported_backend_warning_has_exact_template_and_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warning = MagicMock()
    monkeypatch.setattr(seed.logger, "warning", warning)

    seed._warn_unsupported_backend("MPS")

    warning.assert_called_once_with(
        "%s backend is active but %s RNG state is not captured by "
        "get_rng_state; checkpoint will not round-trip %s reproducibility.",
        "MPS",
        "MPS",
        "MPS",
    )


def test_get_rng_state_warns_when_mps_backend_active(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When MPS (Apple Silicon) is the active backend, MPS RNG state is NOT captured.

    By ``get_rng_state``. Surface that as a warning so the operator can't silently rely
    on a checkpoint that doesn't actually round-trip MPS reproducibility.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    with caplog.at_level("WARNING", logger="priml.math.seed"):
        get_rng_state()
    assert any("mps" in r.message.lower() for r in caplog.records), (
        f"expected MPS warning; got: {[r.message for r in caplog.records]}"
    )


def test_get_rng_state_warns_when_xpu_backend_active(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Same shape for XPU (Intel GPU)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    if not hasattr(torch, "xpu"):
        pytest.skip("xpu module not available in this torch build")
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)

    with caplog.at_level("WARNING", logger="priml.math.seed"):
        get_rng_state()
    assert any("xpu" in r.message.lower() for r in caplog.records), (
        f"expected XPU warning; got: {[r.message for r in caplog.records]}"
    )


def test_get_rng_state_no_warning_when_only_cpu(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """CPU-only host: no accelerator warning."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    if hasattr(torch, "xpu"):
        monkeypatch.setattr(torch.xpu, "is_available", lambda: False)

    with caplog.at_level("WARNING", logger="priml.math.seed"):
        get_rng_state()
    assert not any(
        ("mps" in r.message.lower() or "xpu" in r.message.lower())
        for r in caplog.records
    )


def test_set_rng_state_raises_on_missing_required_key() -> None:
    """``RngState`` declares python/numpy/torch as required.

    A malformed state missing one of those keys must fail loudly, not silently skip
    restoration. KeyError is the correct failure shape -- the contract is "all keys must
    be present"; we previously guarded each one with ``if "x" in state:`` which weakened
    the TypedDict contract.
    """
    # Deliberately malformed: missing the required "torch" key. Cast
    # to bypass the TypedDict check; the runtime must catch what the
    # type system declares as required.
    malformed = cast(
        RngState,
        {"python": random.getstate(), "numpy": numpy_rng.bit_generator.state},
    )
    with pytest.raises(KeyError, match="torch"):
        set_rng_state(malformed)


def test_set_rng_state_warns_on_cuda_device_identity_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Count-match alone doesn't detect a CUDA_VISIBLE_DEVICES remap.

    When the checkpoint carries device UUIDs and they don't match the current devices,
    log a warning so the operator can confirm intent. Backward-compatible: checkpoints
    without ``cuda_uuids`` are accepted silently.
    """
    sink: list[list[Tensor]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        _record_set_rng_state_all(sink),
    )

    class FakeProps:
        uuid = "GPU-CURRENT"

    def _fake_props(i: int) -> FakeProps:
        del i
        return FakeProps()

    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_props)

    state: RngState = {
        "python": random.getstate(),
        "numpy": numpy_rng.bit_generator.state,
        "torch": torch.get_rng_state(),
        "cuda": [torch.zeros(16, dtype=torch.uint8)],
        "cuda_uuids": ["GPU-DIFFERENT"],
    }
    with caplog.at_level("WARNING", logger="priml.math.seed"):
        set_rng_state(state)

    assert any("device identit" in r.message.lower() for r in caplog.records), (
        f"expected identity-mismatch warning; "
        f"got: {[r.message for r in caplog.records]}"
    )
    assert len(sink) == 1


@pytest.mark.parametrize(
    ("saved", "warnings"),
    [(["GPU-0", "GPU-1"], 0), (["GPU-1", "GPU-0"], 1)],
    ids=["same", "swapped"],
)
def test_set_rng_state_warns_only_when_the_devices_moved(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    saved: list[str],
    warnings: int,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", _record_set_rng_state_all([]))
    monkeypatch.setattr(torch.cuda, "get_device_properties", _distinct_gpu)
    state = _baseline_state_without_cuda()
    state["cuda"] = [torch.zeros(16, dtype=torch.uint8) for _ in range(2)]
    state["cuda_uuids"] = saved
    set_rng_state(state)
    assert len(caplog.records) == warnings


def test_rng_state_round_trips_python_numpy_rng_and_torch() -> None:
    set_seed_local(7)
    state = get_rng_state()
    set_seed_local(8)
    assert random.getstate() != state["python"]
    set_rng_state(state)
    assert random.getstate() == state["python"]
    assert numpy_rng.bit_generator.state == state.get("numpy")
    assert torch.equal(torch.get_rng_state(), state["torch"])


def test_set_rng_state_no_warning_when_cuda_uuids_absent(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Legacy checkpoints have no ``cuda_uuids`` key.

    Accept them silently; the warning only fires when we have something to compare.
    """
    sink: list[list[Tensor]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        _record_set_rng_state_all(sink),
    )

    state: RngState = {
        "python": random.getstate(),
        "numpy": numpy_rng.bit_generator.state,
        "torch": torch.get_rng_state(),
        "cuda": [torch.zeros(16, dtype=torch.uint8)],
    }
    with caplog.at_level("WARNING", logger="priml.math.seed"):
        set_rng_state(state)
    assert not any("identit" in r.message.lower() for r in caplog.records)


def test_make_seed_uses_os_entropy() -> None:
    """``make_seed`` should draw from OS entropy (``secrets.randbits``), not a.

    Timestamp/PID hash with hand-rolled "mixing." The folklore docstring is gone; the
    implementation now uses a 63-bit value the way torch and numpy both accept.
    """
    import inspect  # noqa: PLC0415 -- Test-only introspection dependency, kept off the production import path.

    src = inspect.getsource(make_seed)
    assert "secrets" in src, "make_seed must draw from OS entropy"
    assert "time" not in src, "make_seed must not depend on wall-clock"
    assert "pid" not in src.lower(), "make_seed must not depend on PID"


def test_make_seed_64_bit_range() -> None:
    """The 32-bit narrowing was unmotivated; torch/numpy accept 64-bit seeds.

    Verify the output fits the wider range.
    """
    seeds = {make_seed() for _ in range(1_000)}
    assert max(seeds) > 2**32, f"make_seed narrowed to 32-bit: max={max(seeds)}"


def test_set_seed_local_does_not_force_cuda_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``set_seed_local`` should not initialize CUDA as a side effect.

    A CPU-only run that imports any seeding caller should not allocate a CUDA context.
    Seed the per-device RNGs lazily instead -- torch's ``manual_seed`` already supports
    this via ``_lazy_call``.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    init_calls: list[None] = []

    def _track_init() -> None:
        init_calls.append(None)

    monkeypatch.setattr(torch.cuda, "init", _track_init)
    set_seed_local(seed=42)
    assert init_calls == [], (
        "set_seed_local must not call torch.cuda.init when CUDA is not yet initialized"
    )


def test_set_seed_local_seeds_legacy_numpy_global() -> None:
    """Many ML codepaths still call ``np.random.rand`` / ``randn`` etc.

    (the legacy module-level API). ``set_seed_local``'s docstring says it "sets the
    random seed for ... NumPy" -- enforce that this includes the legacy global, not just
    the module-level ``numpy_rng`` Generator.
    """
    import numpy as np  # noqa: PLC0415 -- Test-only numerical dependency, imported only by this test path.

    set_seed_local(seed=7)
    a = np.random.rand(3)  # noqa: NPY002 -- The regression test exercises the legacy reseed contract.
    set_seed_local(seed=7)
    b = np.random.rand(3)  # noqa: NPY002 -- The regression test exercises the legacy reseed contract.
    assert np.array_equal(a, b), f"legacy np.random not reseeded: {a} vs {b}"


def test_salt_rejects_objects_with_default_repr() -> None:
    """``salt(*args)`` uses ``str(args)`` for hashing.

    Objects whose ``__repr__`` includes an address (default object repr) produce non-
    deterministic salts across runs. The function advertises determinism; enforce by
    rejecting anything that isn't a stable primitive.
    """

    class Opaque:
        pass

    with pytest.raises(
        TypeError,
        match=(
            r"\Asalt\(\) requires primitive args with stable repr "
            r"\(str/bytes/int/float/bool/None\); got Opaque\.\Z"
        ),
    ):
        salt(Opaque(), 42)


def test_salt_accepts_stable_primitives() -> None:
    """``str``, ``int``, ``bytes``, ``bool``, ``None``, and ``float`` have stable.

    Reprs across processes. They must remain accepted.
    """
    # No exception means the contract is preserved.
    salt("torch", 42)
    salt(b"bytes", 0)
    salt(True, None)
    salt(3.14, 0)


def test_salt_returns_exact_31_bit_md5_value() -> None:
    args = ("torch", 42)
    expected = int(hashlib.md5(str(args).encode()).hexdigest(), 16) & 0x7FFFFFFF  # noqa: S324 -- Match the deterministic salt contract.
    assert salt(*args) == expected


@dataclass(frozen=True, slots=True, kw_only=True)
class _DeviceProperties:
    uuid: str | None
    pci_bus_id: str


def _distinct_gpu(index: int) -> _DeviceProperties:
    return _DeviceProperties(uuid=f"GPU-{index}", pci_bus_id="0000:03:00.0")


def _seeded() -> None:
    set_seed_local(7)


def _captured() -> None:
    get_rng_state()


@pytest.mark.parametrize("touch", [_seeded, _captured], ids=["seed", "capture"])
def test_an_uninitialized_cuda_is_never_probed_for_its_devices(
    monkeypatch: pytest.MonkeyPatch,
    touch: Callable[[], None],
) -> None:
    """A CPU run skips CUDA's RNG; asking the driver first cost 0.1 s a process."""
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        MagicMock(side_effect=AssertionError("asked the driver")),
    )

    touch()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
