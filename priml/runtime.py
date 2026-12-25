"""Process-global training runtime (device mesh, seeding, distributed init)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Protocol, override

import math
import os
import sys

from configgle import Fig, Makes

from priml.custom_types import Float32MatmulPrecision


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

    import torch

    from priml.math.seed import enable_determinism
else:
    from wrapt import lazy_import

    # Torch costs seconds to import; deferring it keeps this module importable
    # by consumers that only touch its non-torch surface.
    torch = lazy_import("torch")
    init_device_mesh = lazy_import("torch.distributed.device_mesh", "init_device_mesh")
    enable_determinism = lazy_import("priml.math.seed", "enable_determinism")


__all__ = [
    "CudnnSingleProcess",
    "MultiProcess",
    "RuntimeProtocol",
    "SingleProcess",
    "best_device",
    "destroy_global_device_mesh",
    "error_propagating",
    "get_device",
    "global_device_mesh",
    "initialize_global_device_mesh",
    "is_rank_zero",
    "mesh_rank_and_size",
    "runtime_initialized",
]


class RuntimeProtocol(Protocol):
    """Protocol for runtime strategies (process-global initialization).

    Handles process-global setup: distributed backend init, device mesh creation.
    For model-specific parallelism, use ParallelStrategyProtocol.
    """

    device: torch.device

    def initialize(self) -> None:
        """Acquire distributed backend and hardware resources."""
        ...

    def destroy(self) -> None:
        """Release distributed backend and hardware resources."""
        ...


def get_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve a component's ``device`` to a ``torch.device``.

    ``None`` is the device being built under: ``torch.get_default_device()``,
    which ``TrainLoop`` sets with a ``torch.device`` context around each child.

    Args:
      device: A device, a device string (``"cuda:1"``, ``"mps"``, ``"cpu"``),
        or ``None``.

    Returns:
      device: Resolved ``torch.device``.

    """
    if device is None:
        return torch.get_default_device()
    return torch.device(device)


def best_device() -> torch.device:
    """Return the best available accelerator, else CPU: a runtime's ``None``.

    Returns:
      device: The accelerator this process can use, else ``cpu``.

    """
    # ``check_available``: without it torch names the accelerator the wheel was
    # BUILT for, so a CUDA wheel on a machine with no GPU (a CPU CI runner)
    # answers ``cuda`` and every runtime then fails on its first allocation.
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    return accelerator or torch.device("cpu")


_device_mesh: DeviceMesh | None = None
_runtime_initialized: bool = (
    False  # house-ignore[globals] -- Mutable process-init state flag, not a knob.
)
_single_process_settings: tuple[object, ...] | None = None
# Whether THIS module created the torch.distributed process group, as opposed
# to entering a process where a launcher (torchrun, a job launcher's run body) or an
# earlier lifecycle already initialized one. Experiment loops may
# run many short, failure-isolated initialize/destroy lifecycles per process
# -- multi-phase jobs, seed panels, subprocess evaluation, dense test suites
# -- sometimes as a guest of a pre-existing group. Destroying a group we did
# not create breaks the owner's teardown and every sibling still using it, so
# destroy_global_device_mesh() tears down only what initialization acquired,
# and a failed initialization rolls this flag back with the group it created.
_process_group_owned: bool = (
    False  # house-ignore[globals] -- Process-global resource ownership.
)
# The torch globals as they stood before initialization applied determinism and
# matmul precision. Settings a runtime applies are its to undo: clearing only
# the bookkeeping left a later ``deterministic=False`` runtime silently
# deterministic, since the settings check compares records, not torch.
_torch_globals_before: _TorchGlobals | None = None


class SingleProcess:
    """Single-process runtime strategy (non-distributed).

    Use this for:
    - Single GPU training
    - CPU training

    Launch:
      python train.py  # Single Python process

    Example:
      SingleProcess.Config(device="cuda")  # Uses default GPU
      SingleProcess.Config(device="cuda:0")  # Uses GPU 0
      SingleProcess.Config(device="cpu")  # CPU training

    Note:
      No device mesh is created, so distributed parallel strategies
      (DataParallel, FullySharded, HybridSharded, RecursiveSharded) raise at
      construction -- they require ``MultiProcess``. Use ``NoParallel`` here.

    """

    class Config(Fig["SingleProcess"]):
        device: torch.device | str | None = None
        """Target device; ``None`` is the best available accelerator, else CPU."""

        deterministic: bool = False
        """Enable deterministic CUDA operations."""

        float32_matmul_precision: Float32MatmulPrecision | None = None
        """Float32 matmul precision override; None preserves PyTorch's default."""

    def __init__(self, config: Config):
        self.device = (
            best_device() if config.device is None else torch.device(config.device)
        )
        self.deterministic = config.deterministic
        self.float32_matmul_precision: Float32MatmulPrecision | None = (
            config.float32_matmul_precision
        )

    def initialize(self) -> None:
        """Initialize execution resources (set deterministic mode if configured).

        Idempotent for an equivalent config. A single-process runtime owns no
        process group or device mesh, so re-initializing is a no-op -- and one
        process legitimately builds several runtimes (an eval sweep constructs
        a fresh trainer per round). Raising there would kill every construction
        after the first. A *different* config still raises: settings apply
        process-globally, so the second one would silently not take effect.

        Raises:
          RuntimeError: A multi-process runtime is already initialized, or a
            single-process runtime was initialized with different settings.

        """
        global _runtime_initialized, _single_process_settings  # noqa: PLW0603 -- Runtime init state is process-global by nature; torch's process group is a singleton too.
        global _torch_globals_before  # noqa: PLW0603 -- Runtime init state is process-global by nature; torch's process group is a singleton too.
        settings = self._settings()
        if _runtime_initialized:
            if _single_process_settings is None:
                raise RuntimeError(
                    "Runtime already initialized by a multi-process strategy.",
                )
            if _single_process_settings != settings:
                raise RuntimeError(
                    "Runtime already initialized with different settings "
                    f"{_single_process_settings}; cannot re-initialize as "
                    f"{settings}. These apply process-globally.",
                )
            return
        _torch_globals_before = self._apply_settings()
        _single_process_settings = settings
        _runtime_initialized = True

    def destroy(self) -> None:
        """Release runtime resources and restore the torch globals it applied.

        Raises:
          RuntimeError: A device mesh is live, so a multi-process runtime owns
            the process.

        """
        global _runtime_initialized, _single_process_settings  # noqa: PLW0603 -- Runtime init state is process-global by nature; torch's process group is a singleton too.
        if global_device_mesh() is not None:
            raise RuntimeError("Device mesh initialized but single process.")
        _restore_torch_globals()
        _single_process_settings = None
        _runtime_initialized = False

    def _settings(self) -> tuple[object, ...]:
        """Return the process-global settings this runtime applies."""
        return (self.deterministic, self.float32_matmul_precision)

    def _apply_settings(self) -> _TorchGlobals:
        """Apply :meth:`_settings`; return the torch globals they replaced."""
        return _apply_torch_globals(
            deterministic=self.deterministic,
            float32_matmul_precision=self.float32_matmul_precision,
        )


class CudnnSingleProcess(SingleProcess):
    """Single-process runtime that also sets cuDNN's process-global flags."""

    class Config(Makes["CudnnSingleProcess"], SingleProcess.Config):
        cudnn_benchmark: bool | None = None
        """cuDNN algorithm benchmarking; None preserves PyTorch's default."""

        cudnn_deterministic: bool | None = None
        """Deterministic cuDNN algorithms alone; None preserves PyTorch's default."""

        cudnn_allow_tf32: bool | None = None
        """TF32 cuDNN convolution; None preserves PyTorch's default."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.cudnn_benchmark = config.cudnn_benchmark
        self.cudnn_deterministic = config.cudnn_deterministic
        self.cudnn_allow_tf32 = config.cudnn_allow_tf32

    @override
    def _settings(self) -> tuple[object, ...]:
        return (
            *super()._settings(),
            self.cudnn_benchmark,
            self.cudnn_deterministic,
            self.cudnn_allow_tf32,
        )

    @override
    def _apply_settings(self) -> _TorchGlobals:
        return _apply_torch_globals(
            deterministic=self.deterministic,
            float32_matmul_precision=self.float32_matmul_precision,
            cudnn_benchmark=self.cudnn_benchmark,
            cudnn_deterministic=self.cudnn_deterministic,
            cudnn_allow_tf32=self.cudnn_allow_tf32,
        )


class MultiProcess:
    """Multi-process distributed training with device mesh.

    Use this for:
    - Multi-GPU on one host (DDP, TP, PP, or combinations)
    - Multi-host training (distributed across machines)
    - Any combination of Data/Tensor/Pipeline parallelism

    Launch:
      # Single host with 4 GPUs
      torchrun --nproc_per_node=4 train.py

      # Multi-host (2 nodes, 8 GPUs each)
      torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d train.py

    Parallelism strategies:
    - TP (Tensor Parallel): Split model width-wise
    - PP (Pipeline Parallel): Split model depth-wise (not yet implemented)
    - DP (Data Parallel): Minibatch comprised of microbatches (on each replica)

    Mesh ordering (assumes consecutive ranks have fastest interconnect):
    - TP (frequent communication) → fastest interconnect
    - PP (moderate communication) → medium interconnect
    - DP (minimal communication) → slowest interconnect

    Examples:
      # Pure DDP (8 GPUs, all data parallel)
      MultiProcess.Config(mesh_topology={"dp": 8, "pp": 1, "tp": 1})

      # Pure TP (4 GPUs on one host, one data replica)
      MultiProcess.Config(mesh_topology={"dp": 1, "pp": 1, "tp": 4})

      # DP + TP (8 GPUs = 2 DP replicas x 4 TP per replica)
      MultiProcess.Config(mesh_topology={"dp": 2, "pp": 1, "tp": 4})

      # DP + PP + TP (16 GPUs = 2 DP replicas x 2 PP stages x 4 TP per stage)
      MultiProcess.Config(mesh_topology={"dp": 2, "pp": 2, "tp": 4})

      # Auto-infer DP size
      MultiProcess.Config(mesh_topology={"dp": -1, "pp": 1, "tp": 4})

    Note:
      All three dimensions (dp, pp, tp) are mandatory. Use 1 for unused dimensions.

    """

    class Config(Fig["MultiProcess"]):
        device: torch.device | str | None = None
        """Target device; ``None`` is the best available accelerator, else CPU."""

        deterministic: bool = False
        """Enable deterministic CUDA operations."""

        float32_matmul_precision: Float32MatmulPrecision | None = None
        """Float32 matmul precision override; None preserves PyTorch's default."""

        backend: str | None = None
        """Distributed backend (None = auto: nccl for CUDA, gloo for CPU)."""

        process_group_timeout_sec: float | None = None
        """Process-group timeout in seconds (None = PyTorch default)."""

        mesh_topology: dict[str, int] = field(
            default_factory=lambda: {"dp": -1, "pp": 1, "tp": 1},
        )
        """Device mesh dimensions (-1 = auto-infer from world size)."""

    def __init__(self, config: Config):
        self.device = (
            best_device() if config.device is None else torch.device(config.device)
        )
        if config.backend is None:
            self.backend = "nccl" if self.device.type.startswith("cuda") else "gloo"
        else:
            self.backend = config.backend
        self.deterministic = config.deterministic
        self.float32_matmul_precision: Float32MatmulPrecision | None = (
            config.float32_matmul_precision
        )
        _validate_process_group_timeout(config.process_group_timeout_sec)
        self.process_group_timeout_sec = config.process_group_timeout_sec
        _validate_mesh_topology(config.mesh_topology)
        self.mesh_topology = dict(config.mesh_topology)

    def initialize(self) -> None:
        """Initialize distributed backend and device mesh, binding this rank's device."""
        _ = initialize_global_device_mesh(
            backend=self.backend,
            device=self.device,
            mesh_topology=self.mesh_topology,
            deterministic=self.deterministic,
            float32_matmul_precision=self.float32_matmul_precision,
            process_group_timeout_sec=self.process_group_timeout_sec,
        )
        self.device = _bind_local_cuda_device(self.device)

    def destroy(self) -> None:
        """Cleanup distributed backend."""
        destroy_global_device_mesh()


def global_device_mesh() -> DeviceMesh | None:
    """Get device mesh set by TrainLoop or manual setup.

    Returns None if not set (single process mode).

    Returns:
      _device_mesh: The DeviceMesh | None.

    """
    return _device_mesh


def runtime_initialized() -> bool:
    """Return whether a process-global runtime is initialized.

    Returns:
      initialized: True if distributed runtime resources are currently
        initialized.

    """
    return _runtime_initialized


def is_rank_zero() -> bool:
    """Return whether this process is the global rank-0 (or non-distributed).

    The single predicate behind rank-0-only side effects: high-frequency
    narrative logging, retention purges, and similar work that must run once
    per job rather than once per rank. Non-distributed processes are rank 0 by
    definition, so the helper is safe to call before any process group exists.

    Returns:
      rank_zero: True when distributed is uninitialized or the global rank is 0.

    """
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0


def error_propagating() -> bool:
    """Return whether the caller runs because of an error, in its cleanup or handler.

    The other ranks know nothing of it, and may never reach a collective this rank would
    now enter: it must wait for none. An interrupt is asked of every rank, but finds each
    at its own point of an update, so one may stand in a collective that another never
    enters. An exit alone is each rank's own doing, in step with the others.

    Returns:
      failing: Whether an exception but ``SystemExit`` is being handled.

    """
    error = sys.exception()
    # Not ``isinstance(error, Exception)``: torch's ``CheckpointException`` is none.
    return error is not None and not isinstance(error, SystemExit)


def mesh_rank_and_size(name: str) -> tuple[int, int]:
    """Return this process's place along one dimension of the global mesh.

    Along ``"dp"`` it says which share of the data is this rank's to read.

    Args:
      name: Mesh dimension.

    Returns:
      rank: Index along the dimension; 0 without a mesh, or without the dimension.
      size: Ranks along it; 1 likewise.

    """
    mesh = _device_mesh
    if mesh is None or name not in (mesh.mesh_dim_names or ()):
        return 0, 1
    dimension = mesh[name]
    return dimension.get_local_rank(), dimension.size()


def initialize_global_device_mesh(
    *,
    device: torch.device | str | None = None,
    backend: str | None = None,
    mesh_topology: dict[str, int],
    deterministic: bool = False,
    float32_matmul_precision: Float32MatmulPrecision | None = None,
    process_group_timeout_sec: float | None = None,
) -> DeviceMesh:
    """Initialize global device mesh and distributed runtime (process group + device mesh).

    Args:
        device: Device type for mesh ('cuda', 'cpu')
        backend: Distributed backend ('nccl', 'gloo')
        mesh_topology: Mesh dimensions e.g. {"dp": 2, "tp": 4}.
        deterministic: Enable deterministic CUDA ops.
        float32_matmul_precision: Float32 matmul precision override.
        process_group_timeout_sec: Process-group timeout in seconds.

    Returns:
        mesh: The initialized DeviceMesh.

    """
    global _runtime_initialized, _device_mesh, _single_process_settings  # noqa: PLW0603 -- Runtime init state is process-global by nature; torch's process group is a singleton too.
    global _process_group_owned, _torch_globals_before  # noqa: PLW0603 -- Runtime init state is process-global by nature; torch's process group is a singleton too.

    if _runtime_initialized:
        raise RuntimeError("Runtime already initialized.")
    _process_group_owned = False

    # Validate before creating a process group that would need cleanup.
    _validate_process_group_timeout(process_group_timeout_sec)
    if not mesh_topology:
        raise ValueError(
            "mesh_topology cannot be empty. "
            "Specify dimensions, e.g., {'dp': -1, 'pp': 1, 'tp': 1}",
        )
    _validate_mesh_topology(mesh_topology)
    process_group_preexisting = torch.distributed.is_initialized()
    if process_group_preexisting and process_group_timeout_sec is not None:
        raise RuntimeError(
            "process_group_timeout_sec only applies when creating the process "
            "group; a process group is already initialized.",
        )

    device = get_device(device)
    if backend is None:
        backend = "nccl" if device.type.startswith("cuda") else "gloo"

    # Every process-global change below happens inside the ``try``, so a failed
    # initialization hands the process back as it found it -- torch settings
    # and the bound CUDA device included, not only the process group.
    cuda_device_before = (
        torch.cuda.current_device() if torch.cuda.is_initialized() else None
    )
    torch_globals = _snapshot_torch_globals()
    try:
        _apply_torch_globals(
            deterministic=deterministic,
            float32_matmul_precision=float32_matmul_precision,
        )
        device = _bind_local_cuda_device(device)
        if not process_group_preexisting:
            torch.distributed.init_process_group(
                backend=backend,
                timeout=(
                    torch.distributed.default_pg_timeout
                    if process_group_timeout_sec is None
                    else timedelta(seconds=process_group_timeout_sec)
                ),
                device_id=device if device.type == "cuda" else None,
            )

        world_size_actual = torch.distributed.get_world_size()
        mesh_topology = _resolve_mesh_topology(mesh_topology, world_size_actual)

        device_mesh = init_device_mesh(
            device.type,
            tuple(mesh_topology.values()),
            mesh_dim_names=tuple(mesh_topology.keys()),
        )
    except BaseException as primary:
        _device_mesh = None
        _single_process_settings = None
        _runtime_initialized = False
        _process_group_owned = False
        _torch_globals_before = None
        torch_globals.restore()
        if cuda_device_before is not None:
            torch.cuda.set_device(cuda_device_before)
        if not process_group_preexisting and torch.distributed.is_initialized():
            try:
                _release_process_group()
            except BaseException as cleanup:  # noqa: BLE001 -- retain both.
                raise BaseExceptionGroup(
                    "Distributed runtime initialization and rollback failed",
                    [primary, cleanup],
                ) from None
        raise

    _device_mesh = device_mesh
    _process_group_owned = not process_group_preexisting
    _torch_globals_before = torch_globals
    _runtime_initialized = True
    return device_mesh


def destroy_global_device_mesh() -> None:
    """Cleanup global device mesh and distributed runtime (destroy process group).

    WARNING: Must be called manually before process exit in distributed training.
    Do NOT rely on garbage collection to call this.

    The process group is destroyed only when this module created it; a group
    initialized by a launcher or an earlier same-process lifecycle survives so
    its true owner can tear it down (see ``_process_group_owned``).

    Called as an error propagates, it does not wait for the other ranks.
    """
    global _runtime_initialized, _device_mesh, _single_process_settings  # noqa: PLW0603 -- Runtime init state is process-global by nature; torch's process group is a singleton too.
    global _process_group_owned  # noqa: PLW0603 -- Runtime init state is process-global by nature; torch's process group is a singleton too.
    if not _runtime_initialized:
        _process_group_owned = False
        return
    if _process_group_owned and torch.distributed.is_initialized():
        _release_process_group()
    _restore_torch_globals()
    _device_mesh = None
    _single_process_settings = None
    _process_group_owned = False
    _runtime_initialized = False


# Destroying a group waits for its collectives in flight. After an error the other ranks
# never finish theirs, so on NCCL the rank that raised sat here until the group's timeout,
# its error unseen.
def _release_process_group() -> None:
    """End the process group: at once as an error propagates, else in step."""
    if error_propagating():
        torch.distributed.distributed_c10d._abort_process_group()  # noqa: SLF001 -- Torch has no public way to drop a group that its peers have left.
    else:
        torch.distributed.destroy_process_group()


def _resolve_mesh_topology(
    mesh_topology: dict[str, int],
    world_size_actual: int,
) -> dict[str, int]:
    """Resolve an automatic dimension and validate the distributed world size."""
    automatic_key = next(
        (key for key, size in mesh_topology.items() if size == -1),
        None,
    )
    if automatic_key is not None:
        world_size_fixed = math.prod(
            size for key, size in mesh_topology.items() if key != automatic_key
        )
        automatic_size = world_size_actual // world_size_fixed
        mesh_topology = {
            key: automatic_size if key == automatic_key else size
            for key, size in mesh_topology.items()
        }
    world_size_expected = math.prod(mesh_topology.values())
    if world_size_actual != world_size_expected:
        raise RuntimeError(
            f"World size {world_size_actual} does not match mesh topology "
            f"{mesh_topology} (expected {world_size_expected})",
        )
    return mesh_topology


def _validate_mesh_topology(mesh_topology: dict[str, int]) -> None:
    """Reject a dimension that is zero, below -1, or a second -1."""
    sizes = mesh_topology.values()
    if (
        any(size == 0 or size < -1 for size in sizes)
        or sum(size == -1 for size in sizes) > 1
    ):
        raise ValueError(
            "Mesh topology dimensions must be positive except for at most "
            f"one -1 (auto); got {mesh_topology}.",
        )


def _validate_process_group_timeout(timeout_sec: float | None) -> None:
    """Reject a timeout that is NaN, non-positive, or infinite."""
    if timeout_sec is not None and (
        math.isnan(timeout_sec) or timeout_sec <= 0 or timeout_sec == math.inf
    ):
        raise ValueError("process_group_timeout_sec must be finite and greater than 0.")


@dataclass(frozen=True, kw_only=True, slots=True)
class _TorchGlobals:
    """The process-global torch settings a runtime may change, as captured."""

    deterministic: bool
    deterministic_warn_only: bool
    float32_matmul_precision: str
    cudnn_benchmark: bool
    cudnn_deterministic: bool
    cudnn_allow_tf32: bool
    flash_sdp: bool
    mem_efficient_sdp: bool
    cublas_workspace_config: str | None

    def restore(self) -> None:
        """Put every captured setting back."""
        torch.use_deterministic_algorithms(
            self.deterministic,
            warn_only=self.deterministic_warn_only,
        )
        torch.set_float32_matmul_precision(self.float32_matmul_precision)
        torch.backends.cudnn.benchmark = self.cudnn_benchmark
        torch.backends.cudnn.deterministic = self.cudnn_deterministic
        torch.backends.cudnn.allow_tf32 = self.cudnn_allow_tf32
        torch.backends.cuda.enable_flash_sdp(self.flash_sdp)
        torch.backends.cuda.enable_mem_efficient_sdp(self.mem_efficient_sdp)
        if self.cublas_workspace_config is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = self.cublas_workspace_config


def _snapshot_torch_globals() -> _TorchGlobals:
    """Capture the torch settings ``_apply_torch_globals`` may change."""
    return _TorchGlobals(
        deterministic=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
        mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )


def _apply_torch_globals(
    *,
    deterministic: bool,
    float32_matmul_precision: Float32MatmulPrecision | None,
    cudnn_benchmark: bool | None = None,
    cudnn_deterministic: bool | None = None,
    cudnn_allow_tf32: bool | None = None,
) -> _TorchGlobals:
    """Apply the runtime's torch settings; return what they replaced."""
    before = _snapshot_torch_globals()
    try:
        if float32_matmul_precision is not None:
            torch.set_float32_matmul_precision(float32_matmul_precision)
        if cudnn_benchmark is not None:
            torch.backends.cudnn.benchmark = cudnn_benchmark
        if cudnn_deterministic is not None:
            torch.backends.cudnn.deterministic = cudnn_deterministic
        if cudnn_allow_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = cudnn_allow_tf32
        if deterministic:
            enable_determinism()
    except BaseException:
        before.restore()
        raise
    return before


def _restore_torch_globals() -> None:
    """Undo the torch settings the live runtime applied, if any."""
    global _torch_globals_before  # noqa: PLW0603 -- Runtime init state is process-global by nature; torch's process group is a singleton too.
    if _torch_globals_before is not None:
        _torch_globals_before.restore()
    _torch_globals_before = None


def _bind_local_cuda_device(device: torch.device) -> torch.device:
    """Bind this rank to its node-local GPU; a non-CUDA device passes through."""
    # Bind this rank to its own GPU before initializing NCCL. torchrun launches
    # every rank with the same default device (cuda:0); without an explicit
    # bind, NCCL sees the same device on multiple ranks and raises "Duplicate
    # GPU detected" (Issue#368). ``get_node_local_rank`` reads ``LOCAL_RANK``
    # and falls back to 0 for single-process / non-torchrun launches.
    if device.type != "cuda":
        return device
    local_rank = torch.distributed.get_node_local_rank(fallback_rank=0)
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    return device
