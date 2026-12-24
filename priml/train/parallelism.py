"""Parallelism strategies.

Each strategy applies the placement lifecycle in ``__call__``:

  1. Shard application -- ``fully_shard`` / ``replicate`` / per-block sharding.
  2. Placement -- :func:`place`, which materializes a meta module onto
     ``self.device`` or moves an already-allocated one there.
  3. Communication buffers -- DDP's gradient buckets and FSDP's unshard
     buffers, allocated now rather than on the first forward, which may run
     under inference mode.

Placement follows sharding, so each rank allocates and initializes its own
shard through a DTensor-aware ``reset_parameters``. :func:`place` chooses
materialization for meta modules and preserves existing weights for eager ones.

Tensor parallelism lives beside this module in ``train/tensor_parallel.py``:
its plan is read off the model's own ``shard`` declarations rather than
configured here. Pipeline parallelism has no strategy yet.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import logging

from configgle import Fig, Makes
from torch import Tensor, nn
from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed._composable.replicate import replicate
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    set_model_state_dict,
)
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from torch.nn.modules.batchnorm import _BatchNorm

import torch
import torch.distributed as dist

from priml.cost import Cost, nbytes, ring_bytes
from priml.model.custom_types import HasResetParameters
from priml.runtime import get_device, global_device_mesh


if TYPE_CHECKING:
    from configgle import Makeable
    from torch.distributed import ProcessGroup
    from torch.distributed.device_mesh import DeviceMesh

    from priml.optimizers.parameter_filter import ParameterFilter
    from priml.train.custom_types import ParallelStrategyProtocol


logger = logging.getLogger(__name__)


__all__ = [
    "DataParallel",
    "FullySharded",
    "HybridSharded",
    "ManualDataParallel",
    "NoParallel",
    "RecursiveSharded",
    "SumGradients",
    "load_full_state",
    "materialize_meta",
    "named_meta_state",
    "omit_from_state",
    "place",
    "share_state",
]


class NoParallel:
    """Single-device placement (no sharding or replication).

    Compatible with torch.compile.
    """

    class Config(Fig["NoParallel"]):
        device: torch.device | str | None = None
        """Target device; ``None`` takes torch's default device.

        Left unset, the loop sets ``runtime.device`` when it is constructed,
        before it makes its children, so ONE field names the device a
        single-process run uses. Set it to override that for this model alone
        (a CPU reference beside a GPU run)."""

    def __init__(self, config: Config) -> None:
        self.device = get_device(config.device)

    def __call__(self, model: nn.Module) -> nn.Module:
        """Apply to the input."""
        return place(model, self.device)

    @classmethod
    def collectives(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
    ) -> Cost:
        """Send nothing: one device holds the whole step."""
        del config, module, mesh
        return Cost()

    @classmethod
    def rank_memory(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
        memory: Mapping[str, int],
    ) -> dict[str, int]:
        """Keep the memory: the one rank is the one device."""
        del config, module, mesh
        return dict(memory)

    @classmethod
    def shards(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        mesh: Mapping[str, int],
    ) -> int:
        """Split nothing: the one device steps every parameter."""
        del config, mesh
        return 1


class DataParallel:
    """DDP via composable replicate() API.

    Replicates the model across the data-parallel mesh dimension and
    all-reduces gradients. Compatible with torch.compile.
    """

    class Config(Fig["DataParallel"]):
        mesh_dim: str = "dp"
        """Device mesh dimension for data parallelism."""

        bucket_cap_mb: int = 25
        """Gradient all-reduce bucket size in MB."""

        find_unused_parameters: bool = False
        """Reduce grads for params absent from a given backward graph.

        Required for models whose forward uses a data-dependent subset of
        parameters each step (e.g. ACT / recursive reasoning): with the default
        ``False``, DDP assumes every parameter receives a gradient and silently
        skips the all-reduce when one does not, leaving replicas to diverge.
        Carries the usual DDP overhead of an extra graph traversal, so leave it
        off for static models that use all parameters every step."""

        gradient_as_bucket_view: bool = False
        """If True, make gradients views into DDP all-reduce buckets."""

    def __init__(self, config: Config) -> None:
        mesh = _require_mesh("DataParallel")
        _require_mesh_dimension(mesh, config.mesh_dim)
        self.device = _mesh_device(mesh)
        self.process_group = mesh.get_group(config.mesh_dim)
        self.bucket_cap_mb = config.bucket_cap_mb
        self.find_unused_parameters = config.find_unused_parameters
        self.gradient_as_bucket_view = config.gradient_as_bucket_view
        self.mesh_dim = config.mesh_dim

    def __call__(self, model: nn.Module) -> nn.Module:
        """Apply to the input."""
        model = place(model, self.device)
        replicate(
            model,
            process_group=self.process_group,
            bucket_cap_mb=self.bucket_cap_mb,
            find_unused_parameters=self.find_unused_parameters,
            gradient_as_bucket_view=self.gradient_as_bucket_view,
        )
        # Build DDP's gradient buckets now. replicate() defers them to the first
        # forward, and they inherit that forward's autograd mode: when it runs
        # under inference mode (the loop's warm eval), they become inference
        # tensors and the first backward fails writing gradients into them.
        replicate.state(model).lazy_init()
        logger.info(
            "Applied DataParallel: mesh_dim=%s, bucket_cap_mb=%s, gradient_as_bucket_view=%s",
            self.mesh_dim,
            self.bucket_cap_mb,
            self.gradient_as_bucket_view,
        )
        return model

    @classmethod
    def collectives(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
    ) -> Cost:
        """All-reduce every gradient over ``mesh_dim`` after the backward.

        References:
          https://arxiv.org/abs/2006.15704
            Li et al. (2020), PyTorch Distributed: Experiences on Accelerating
            Data Parallel Training.

        Args:
          config: This strategy's config.
          module: The model; only its parameters' sizes and dtypes are read.
          mesh: Ranks along each mesh dimension.

        Returns:
          sent: Bytes each rank sends per step, at collective kernels.

        """
        assert isinstance(config, cls.Config)
        ranks = _mesh_size(mesh, config.mesh_dim)
        return Cost(
            cells={
                ("bytes", "adjoint", "all_reduce", dtype): ring_bytes(
                    "all_reduce",
                    size,
                    ranks=ranks,
                )
                for dtype, size in _gradient_bytes(module).items()
            },
        )

    @classmethod
    def rank_memory(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
        memory: Mapping[str, int],
    ) -> dict[str, int]:
        """Replicate the memory, plus DDP's gradient buckets unless they are views.

        Args:
          config: This strategy's config.
          module: The model; only its parameters' sizes and dtypes are read.
          mesh: Ranks along each mesh dimension.
          memory: One device's peak for the whole model, by category.

        Returns:
          held: One rank's peak, by category.

        """
        assert isinstance(config, cls.Config)
        _mesh_size(mesh, config.mesh_dim)
        held = dict(memory)
        if not config.gradient_as_bucket_view:
            held["gradient"] = held.get("gradient", 0) + sum(
                _gradient_bytes(module).values(),
            )
        return held

    @classmethod
    def shards(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        mesh: Mapping[str, int],
    ) -> int:
        """Split nothing: every replica steps every parameter."""
        assert isinstance(config, cls.Config)
        _mesh_size(mesh, config.mesh_dim)
        return 1


class ManualDataParallel:
    """Place and broadcast replicas without registering DDP gradient hooks."""

    class Config(Makes["ManualDataParallel"], Fig["ManualDataParallel"]):
        """Data-mesh dimension whose replicas share initial model state."""

        mesh_dim: str = "dp"
        """Mesh dimension for replicas."""

    def __init__(self, config: Config) -> None:
        mesh = _require_mesh("ManualDataParallel")
        _require_mesh_dimension(mesh, config.mesh_dim)
        self.device = _mesh_device(mesh)
        self.process_group = mesh.get_group(config.mesh_dim)
        self.source_rank = dist.get_global_rank(self.process_group, 0)

    def __call__(self, model: nn.Module) -> nn.Module:
        """Place the model and broadcast parameters and buffers from rank zero."""
        model = place(model, self.device)
        with torch.no_grad():
            for tensor in [*model.parameters(), *model.buffers()]:
                dist.broadcast(tensor, src=self.source_rank, group=self.process_group)
        return model


class SumGradients:
    """Sum dense replica gradients in parameter registration order."""

    class Config(Makes["SumGradients"], Fig["SumGradients"]):
        """Data-mesh dimension whose local gradients are summed."""

        mesh_dim: str = "dp"
        """Mesh dimension to reduce across."""

    def __init__(self, config: Config) -> None:
        mesh = global_device_mesh()
        if mesh is None:
            if dist.is_initialized():
                raise RuntimeError(
                    "SumGradients requires a device mesh when distributed mode is "
                    "initialized.",
                )
            self.process_group: ProcessGroup | None = None
            return
        _require_mesh_dimension(mesh, config.mesh_dim)
        self.process_group = mesh.get_group(config.mesh_dim)

    def __call__(self, model: nn.Module) -> None:
        """Replace gradients with cross-rank sums, including locally missing ones."""
        parameters = tuple(model.parameters())
        if self.process_group is None or not parameters:
            return
        present = torch.tensor(
            [parameter.grad is not None for parameter in parameters],
            dtype=torch.int32,
            device=parameters[0].device,
        )
        dist.all_reduce(present, op=dist.ReduceOp.SUM, group=self.process_group)
        for index, parameter in enumerate(parameters):
            if present[index].item() == 0:
                continue
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            dist.all_reduce(
                parameter.grad,
                op=dist.ReduceOp.SUM,
                group=self.process_group,
            )


class FullySharded:
    """FSDP via composable fully_shard() API.

    Shards params + grads + optimizer state across the mesh dimension.
    Compatible with torch.compile.
    """

    class Config(Fig["FullySharded"]):
        mesh_dim: str = "dp"
        """Device mesh dimension for sharding."""

        reshard_after_forward: bool = True
        """Re-shard parameters after forward pass to save memory."""

        mp_param_dtype: torch.dtype | None = None
        """Mixed precision dtype for parameters."""

        mp_reduce_dtype: torch.dtype | None = None
        """Mixed precision dtype for gradient reduction."""

        mp_output_dtype: torch.dtype | None = None
        """Mixed precision dtype for output."""

    def __init__(self, config: Config) -> None:
        mesh = _require_mesh("FullySharded")
        _require_mesh_dimension(mesh, config.mesh_dim)

        self.device = _mesh_device(mesh)
        self.mesh = mesh[config.mesh_dim]
        self.reshard_after_forward = config.reshard_after_forward
        self.mp_policy = _create_mp_policy(
            param_dtype=config.mp_param_dtype,
            reduce_dtype=config.mp_reduce_dtype,
            output_dtype=config.mp_output_dtype,
        )
        self.mesh_dim = config.mesh_dim

    def __call__(self, model: nn.Module) -> nn.Module:
        """Apply to the input."""
        _shard(
            model,
            mesh=self.mesh,
            mp_policy=self.mp_policy,
            reshard_after_forward=self.reshard_after_forward,
        )
        # Placed AFTER sharding so each rank initializes only its local shard
        # with the correct (DTensor-aware) parameter init.
        model = place(model, self.device)
        _allocate_unshard_buffers(model)
        logger.info(
            "Applied FullySharded: mesh_dim=%s, reshard_after_forward=%s",
            self.mesh_dim,
            self.reshard_after_forward,
        )
        return model

    @classmethod
    def collectives(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
    ) -> Cost:
        """Gather each unit before the forward (and backward), reduce-scatter after.

        The ZeRO-3 schedule: ``1.5x`` the all-reduce's traffic when resharded
        after the forward, ``1x`` when kept.

        References:
          https://arxiv.org/abs/1910.02054
            Rajbhandari et al. (2020), ZeRO: Memory Optimizations Toward
            Training Trillion Parameter Models, "Communication Analysis".

        Args:
          config: This strategy's config.
          module: The model; only its parameters' sizes and dtypes are read.
          mesh: Ranks along each mesh dimension.

        Returns:
          sent: Bytes each rank sends per step, at collective kernels.

        """
        assert isinstance(config, cls.Config)
        return _sharded_collectives(
            _sharding_units(config, module),
            ranks=_mesh_size(mesh, config.mesh_dim),
        )

    @classmethod
    def rank_memory(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
        memory: Mapping[str, int],
    ) -> dict[str, int]:
        """Shard what each rank owns, and hold the largest unit whole.

        Args:
          config: This strategy's config.
          module: The model; only its parameters' sizes and dtypes are read.
          mesh: Ranks along each mesh dimension.
          memory: One device's peak for the whole model, by category.

        Returns:
          held: One rank's peak, by category.

        """
        assert isinstance(config, cls.Config)
        return _sharded_memory(
            _sharding_units(config, module),
            ranks=_mesh_size(mesh, config.mesh_dim),
            memory=memory,
        )

    @classmethod
    def shards(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        mesh: Mapping[str, int],
    ) -> int:
        """Split each parameter over ``mesh_dim``."""
        assert isinstance(config, cls.Config)
        return _mesh_size(mesh, config.mesh_dim)


class HybridSharded:
    """2D FSDP: shard within replicas, replicate across replicas (HSDP).

    Uses fully_shard() with a 2D mesh (replicate_dim x shard_dim).
    Compatible with torch.compile.
    """

    class Config(Fig["HybridSharded"]):
        replicate_dim: str = "dp"
        """Mesh dimension for replication across replicas."""

        shard_dim: str = "tp"
        """Mesh dimension for sharding within replicas."""

        reshard_after_forward: bool = True
        """Re-shard parameters after forward pass to save memory."""

        mp_param_dtype: torch.dtype | None = None
        """Mixed precision dtype for parameters."""

        mp_reduce_dtype: torch.dtype | None = None
        """Mixed precision dtype for gradient reduction."""

        mp_output_dtype: torch.dtype | None = None
        """Mixed precision dtype for output."""

    def __init__(self, config: Config) -> None:
        mesh = _require_mesh("HybridSharded")

        missing: list[str] = []
        if (
            mesh.mesh_dim_names is None
            or config.replicate_dim not in mesh.mesh_dim_names
        ):
            missing.append(config.replicate_dim)
        if mesh.mesh_dim_names is None or config.shard_dim not in mesh.mesh_dim_names:
            missing.append(config.shard_dim)
        if missing:
            raise ValueError(
                f"Mesh dimensions {missing} not in {mesh.mesh_dim_names}. "
                f"HybridSharded requires 2D mesh. "
                f"Configure runtime with mesh_topology containing both "
                f"'{config.replicate_dim}' and '{config.shard_dim}'.",
            )

        self.device = _mesh_device(mesh)
        self.mesh = mesh[config.replicate_dim, config.shard_dim]
        self.reshard_after_forward = config.reshard_after_forward
        self.mp_policy = _create_mp_policy(
            param_dtype=config.mp_param_dtype,
            reduce_dtype=config.mp_reduce_dtype,
            output_dtype=config.mp_output_dtype,
        )
        self.replicate_dim = config.replicate_dim
        self.shard_dim = config.shard_dim

    def __call__(self, model: nn.Module) -> nn.Module:
        """Apply to the input."""
        _shard(
            model,
            mesh=self.mesh,
            mp_policy=self.mp_policy,
            reshard_after_forward=self.reshard_after_forward,
        )
        model = place(model, self.device)
        _allocate_unshard_buffers(model)
        logger.info(
            "Applied HybridSharded: replicate_dim=%s, shard_dim=%s, mesh_shape=%s",
            self.replicate_dim,
            self.shard_dim,
            self.mesh.shape,
        )
        return model

    @classmethod
    def collectives(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
    ) -> Cost:
        """Shard within a replica as :class:`FullySharded` does; all-reduce across.

        Each rank all-reduces only its shard of the reduced gradients with the
        same shard of every other replica.

        Args:
          config: This strategy's config.
          module: The model; only its parameters' sizes and dtypes are read.
          mesh: Ranks along each mesh dimension.

        Returns:
          sent: Bytes each rank sends per step, at collective kernels.

        """
        assert isinstance(config, cls.Config)
        units = _sharding_units(config, module)
        shards = _mesh_size(mesh, config.shard_dim)
        replicas = _mesh_size(mesh, config.replicate_dim)
        reduced: dict[torch.dtype, int] = {}
        for unit in units:
            for dtype, size in unit.reduced.items():
                reduced[dtype] = reduced.get(dtype, 0) + size
        return _sharded_collectives(units, ranks=shards) + Cost(
            cells={
                ("bytes", "adjoint", "all_reduce", dtype): ring_bytes(
                    "all_reduce",
                    -(-size // shards),
                    ranks=replicas,
                )
                for dtype, size in reduced.items()
            },
        )

    @classmethod
    def rank_memory(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
        memory: Mapping[str, int],
    ) -> dict[str, int]:
        """Shard over ``shard_dim`` as :class:`FullySharded` does; replicas copy.

        Args:
          config: This strategy's config.
          module: The model; only its parameters' sizes and dtypes are read.
          mesh: Ranks along each mesh dimension.
          memory: One device's peak for the whole model, by category.

        Returns:
          held: One rank's peak, by category.

        """
        assert isinstance(config, cls.Config)
        _mesh_size(mesh, config.replicate_dim)
        return _sharded_memory(
            _sharding_units(config, module),
            ranks=_mesh_size(mesh, config.shard_dim),
            memory=memory,
        )

    @classmethod
    def shards(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        mesh: Mapping[str, int],
    ) -> int:
        """Split each parameter over ``shard_dim``; replicas repeat the split."""
        assert isinstance(config, cls.Config)
        return _mesh_size(mesh, config.shard_dim)


class RecursiveSharded:
    """Recursive per-block FSDP sharding.

    Shards modules matching module_types in bottom-up order, then shards root.
    Compatible with torch.compile.
    """

    class Config(Fig["RecursiveSharded"]):
        mesh_dim: str = "dp"
        """Device mesh dimension for sharding."""

        module_types: Sequence[type[nn.Module]] = ()
        """Module classes to shard recursively (e.g., (TransformerBlock,))."""

        reshard_after_forward: bool = True
        """Re-shard parameters after forward pass to save memory."""

        mp_param_dtype: torch.dtype | None = None
        """Mixed precision dtype for parameters."""

        mp_reduce_dtype: torch.dtype | None = None
        """Mixed precision dtype for gradient reduction."""

        mp_output_dtype: torch.dtype | None = None
        """Mixed precision dtype for output."""

    def __init__(self, config: Config) -> None:
        mesh = _require_mesh("RecursiveSharded")
        _require_mesh_dimension(mesh, config.mesh_dim)
        if not config.module_types:
            raise ValueError(
                "RecursiveSharded requires module_types to be specified. "
                "Provide tuple of module classes to shard (e.g., (TransformerBlock,)).",
            )

        self.device = _mesh_device(mesh)
        self.mesh = mesh[config.mesh_dim]
        self.module_types = tuple(config.module_types)
        self.reshard_after_forward = config.reshard_after_forward
        self.mp_policy = _create_mp_policy(
            param_dtype=config.mp_param_dtype,
            reduce_dtype=config.mp_reduce_dtype,
            output_dtype=config.mp_output_dtype,
        )
        self.mesh_dim = config.mesh_dim

    def __call__(self, model: nn.Module) -> nn.Module:
        """Apply to the input."""
        modules = list(model.modules())
        matched_count = sum(isinstance(child, self.module_types) for child in modules)
        if matched_count == 0:
            raise ValueError(
                f"RecursiveSharded found 0 modules matching {self.module_types}. "
                f"Verify module_types contains correct classes.",
            )
        for child in reversed(modules[1:]):
            if not isinstance(child, self.module_types) and not (
                self.mp_policy is not None and isinstance(child, _BatchNorm)
            ):
                continue
            _shard(
                child,
                mesh=self.mesh,
                mp_policy=self.mp_policy,
                reshard_after_forward=self.reshard_after_forward,
            )

        # Shard root module.
        _shard(
            model,
            mesh=self.mesh,
            mp_policy=self.mp_policy,
            reshard_after_forward=False,
        )

        model = place(model, self.device)
        _allocate_unshard_buffers(model)
        logger.info(
            "Applied RecursiveSharded: sharded %s modules matching %s, mesh_dim=%s",
            matched_count,
            [t.__name__ for t in self.module_types],
            self.mesh_dim,
        )
        return model

    @classmethod
    def collectives(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
    ) -> Cost:
        """Gather and reduce per unit as :class:`FullySharded` does.

        The root keeps its own parameters gathered after the forward, so only
        the matched units gather again for the backward.

        Args:
          config: This strategy's config.
          module: The model; only its parameters' sizes and dtypes are read.
          mesh: Ranks along each mesh dimension.

        Returns:
          sent: Bytes each rank sends per step, at collective kernels.

        """
        assert isinstance(config, cls.Config)
        return _sharded_collectives(
            _sharding_units(config, module),
            ranks=_mesh_size(mesh, config.mesh_dim),
        )

    @classmethod
    def rank_memory(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
        memory: Mapping[str, int],
    ) -> dict[str, int]:
        """Shard what each rank owns, and hold the largest unit whole.

        Args:
          config: This strategy's config.
          module: The model; only its parameters' sizes and dtypes are read.
          mesh: Ranks along each mesh dimension.
          memory: One device's peak for the whole model, by category.

        Returns:
          held: One rank's peak, by category.

        """
        assert isinstance(config, cls.Config)
        return _sharded_memory(
            _sharding_units(config, module),
            ranks=_mesh_size(mesh, config.mesh_dim),
            memory=memory,
        )

    @classmethod
    def shards(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        mesh: Mapping[str, int],
    ) -> int:
        """Split each parameter over ``mesh_dim``."""
        assert isinstance(config, cls.Config)
        return _mesh_size(mesh, config.mesh_dim)


def place(model: nn.Module, device: torch.device) -> nn.Module:
    """Put ``model`` on ``device``, by materializing it or by moving it.

    ``Module.to`` preserves eager weights but cannot copy meta storage;
    ``to_empty`` allocates meta weights but would discard eager ones.

    Args:
      model: Module to place, meta-constructed or already allocated.
      device: Target device.

    Returns:
      model: The placed module. Materialization is in-place, so the return is
        the same object there; ``Module.to`` is also in-place for parameters,
        and the return keeps one calling shape for both.

    """
    if any(t.is_meta for _, t in named_meta_state(model)):
        materialize_meta(model, device)
        return model
    return model.to(device)


def named_meta_state(model: nn.Module) -> list[tuple[str, Tensor]]:
    """Return every named parameter and buffer (the full materializable state).

    Both parameters and buffers can live on the meta device after lazy
    construction and both must be materialized and initialized; a forgotten
    buffer is as fatal as a forgotten parameter.

    Args:
      model: Neural network module to inspect.

    Returns:
      state: List of (name, tensor) pairs for all parameters and buffers
        (e.g., [("layer1.weight", Tensor(...)), ...]).

    """
    return [*model.named_parameters(), *model.named_buffers()]


def materialize_meta(model: nn.Module, device: torch.device) -> None:
    """Materialize a meta module onto ``device`` and re-init its parameters.

    No-op when the module has no meta state. Otherwise allocates real
    (uninitialized) storage via ``to_empty`` and then makes a single call to
    ``model.reset_parameters()`` so the freshly allocated memory holds a valid
    init rather than ``to_empty``'s garbage.

    Ownership contract (mirrors how configgle composition constructs the tree):
    a module owns re-initializing whatever it constructs. If ``__init__``
    ``.make()``s or otherwise registers a child, that module's
    ``reset_parameters`` must call the child's ``reset_parameters`` -- the same
    way the destructor side of ``new``/``delete`` is owned by whoever
    allocated. ``model.reset_parameters()`` therefore recurses through the
    ownership tree with no external module walk; each parameter is initialized
    by exactly the module that made it.

    Args:
      model: Module to materialize (possibly on the meta device).
      device: Target device for real storage.

    """
    state = named_meta_state(model)
    if not any(t.is_meta for _, t in state):
        return
    if any(not t.is_meta for _, t in state):
        raise ValueError("Cannot materialize a module with mixed meta and eager state.")
    error: Exception | None = None
    try:
        model.to_empty(device=device)
        # Poison floating state with NaN so a missing or partial reset cannot
        # train on garbage. Integer and bool state has no value that cannot also
        # be a legal initial one, so ``to_empty``'s contents stand for it.
        with torch.no_grad():
            for _, tensor in named_meta_state(model):
                if _nan_capable(tensor):
                    tensor.fill_(torch.nan)
        reset_parameters = getattr(model, "reset_parameters", None)
        if reset_parameters is not None:
            reset_parameters()
    except (RuntimeError, ValueError, TypeError, OSError, LookupError) as exc:
        error = exc
    if error is None:
        uninitialized = [
            name
            for name, tensor in named_meta_state(model)
            if _nan_capable(tensor) and bool(torch.isnan(_local(tensor)).any())
        ]
        if uninitialized:
            error = RuntimeError(
                "State not initialized after materialize (a module did not reset a "
                f"parameter or buffer it constructed): {uninitialized}",
            )
    if torch.distributed.is_initialized():
        errors: list[str | None] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(
            errors,
            None if error is None else str(error),
        )
        if any(message is not None for message in errors):
            raise RuntimeError(
                f"Distributed materialization failed: {errors}",
            ) from error
    elif error is not None:
        raise error


def share_state(model: nn.Module, *, source: nn.Module, own: ParameterFilter) -> None:
    """Make a meta model hold another's tensors, and draw only what is its own.

    Several models can then stand on one copy of a large base, each with a few
    parameters of its own. A shared parameter is the source's object: training or
    freezing it in one model does so in all.

    Args:
      model: Built on the meta device; filled in place, on the source's device.
      source: Holds, under the same names, every parameter ``own`` does not take and
        every buffer.
      own: Takes the parameters the model does not share. The modules that made them
        draw them, so such a module may hold no shared tensor.

    Raises:
      ValueError: The two models' tensors do not match by name, shape and dtype, or a
        module holds shared tensors beside its own.

    """
    theirs = dict(
        [
            *source.named_parameters(remove_duplicate=False),
            *source.named_buffers(remove_duplicate=False),
        ],
    )
    device = next(iter(theirs.values())).device
    used: set[str] = set()
    for prefix, module in list(model.named_modules(remove_duplicate=False)):
        for leaf, tensor in [
            *module.named_parameters(recurse=False),
            *module.named_buffers(recurse=False),
        ]:
            name = f"{prefix}.{leaf}" if prefix else leaf
            used.add(name)
            if isinstance(tensor, nn.Parameter) and own(name, tensor):
                continue
            if name not in theirs:
                raise ValueError(f"The source has no {name} to share.")
            shared = theirs[name]
            if (shared.shape, shared.dtype) != (tensor.shape, tensor.dtype):
                raise ValueError(
                    f"Cannot share {name}: the model's is {tuple(tensor.shape)} "
                    f"{tensor.dtype}, the source's {tuple(shared.shape)} "
                    f"{shared.dtype}.",
                )
            setattr(module, leaf, shared)
    if unused := sorted(theirs.keys() - used):
        raise ValueError(f"The model lacks {unused}, which the source holds.")
    _materialize_own(model, device)
    # Every tensor is in place, but a module may keep tables that follow its device.
    model.to(device)


def omit_from_state(model: nn.Module, select: ParameterFilter) -> None:
    """Leave parameters out of a model's state dict, for a base kept elsewhere.

    Checkpoints then hold what training changes. Loading one keeps the omitted
    parameters as they are, and refuses a state that names them.

    Args:
      model: Placed, since loading keeps the parameters it holds now.
      select: Takes the parameters to omit.

    """
    omitted = {
        name: value
        for name, value in model.state_dict(keep_vars=True).items()
        if isinstance(value, nn.Parameter) and select(name, value)
    }
    model.register_state_dict_post_hook(partial(_drop_omitted, omitted))
    model.register_load_state_dict_pre_hook(partial(_keep_omitted, omitted))


def load_full_state(
    model: nn.Module,
    state: dict[str, Tensor],
    *,
    absent: ParameterFilter | None = None,
) -> None:
    """Load whole tensors into a model whose parameters may be sharded.

    Every rank passes the same state; each keeps only its own shards.

    Args:
      model: Local or FSDP module.
      state: Unsharded tensors, one for every key of the model's state dict.
      absent: Takes parameters ``state`` may lack, which keep their values: a published
        base has no adapters. None lets it lack nothing.

    Raises:
      RuntimeError: ``state`` lacks a key of the model, or has another.

    """
    own = model.state_dict(keep_vars=True)
    missing = sorted(
        name
        for name, value in own.items()
        if name not in state
        and not (
            absent is not None
            and isinstance(value, nn.Parameter)
            and absent(name, value)
        )
    )
    # Torch refuses an unexpected key itself, but its ``strict`` allows no exception for a
    # missing one, and does not cover a sharded model: it fills a key missing from a full
    # state with the model's own value, so its initialization would silently stay.
    if missing:
        raise RuntimeError(f"Missing key(s): {missing}.")
    if any(isinstance(value, DTensor) for value in own.values()):
        set_model_state_dict(
            model,
            state,
            options=StateDictOptions(full_state_dict=True),
        )
        return
    model.load_state_dict({**own, **state})


def _nan_capable(tensor: Tensor) -> bool:
    # On the meta device it holds no value to be NaN or not.
    return not tensor.is_meta and (tensor.is_floating_point() or tensor.is_complex())


def _local(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _require_mesh(strategy: str) -> DeviceMesh:
    mesh = global_device_mesh()
    if mesh is None:
        raise RuntimeError(
            f"{strategy} requires distributed mode. "
            "Initialize with MultiProcess runtime.",
        )
    return mesh


def _require_mesh_dimension(mesh: DeviceMesh, name: str) -> None:
    if mesh.mesh_dim_names is None or name not in mesh.mesh_dim_names:
        raise ValueError(
            f"Mesh dimension '{name}' not in {mesh.mesh_dim_names}. "
            f"Configure runtime with mesh_topology containing '{name}'.",
        )


def _mesh_device(mesh: DeviceMesh) -> torch.device:
    """Resolve the concrete device this rank occupies in ``mesh``."""
    if mesh.device_type == "cuda":
        return torch.device("cuda", index=torch.cuda.current_device())
    return torch.device(mesh.device_type)


def _create_mp_policy(
    param_dtype: torch.dtype | None,
    reduce_dtype: torch.dtype | None,
    output_dtype: torch.dtype | None,
) -> MixedPrecisionPolicy | None:
    """Create MixedPrecisionPolicy if any dtype is specified."""
    if param_dtype is None and reduce_dtype is None and output_dtype is None:
        return None
    return MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
    )


# BatchNorm accumulates running statistics by reduction; doing that reduction in a low-
# precision ``param_dtype`` (e.g. bfloat16) loses precision and can drift the stats.
# When a reduced-precision base policy is active, force BatchNorm to full float32
# (params, reduction, and output) so its statistics stay exact, mirroring standard FSDP
# mixed-precision practice. Non-BatchNorm modules keep the base policy unchanged.
def _module_mp_policy(
    module: nn.Module,
    mp_policy: MixedPrecisionPolicy | None,
) -> MixedPrecisionPolicy | None:
    """Resolve the mixed-precision policy for one module, overriding BatchNorm."""
    if mp_policy is None or not isinstance(module, _BatchNorm):
        return mp_policy
    return MixedPrecisionPolicy(
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
        output_dtype=torch.float32,
    )


def _shard(
    module: nn.Module,
    mesh: DeviceMesh,
    mp_policy: MixedPrecisionPolicy | None,
    reshard_after_forward: bool,
) -> None:
    """Apply fully_shard with optional mixed precision (BatchNorm forced fp32)."""
    if mp_policy is not None:
        for child in reversed(list(module.modules())[1:]):
            if isinstance(child, _BatchNorm) and not hasattr(child, "_get_fsdp_state"):
                _shard(
                    child,
                    mesh=mesh,
                    mp_policy=mp_policy,
                    reshard_after_forward=reshard_after_forward,
                )
    policy = _module_mp_policy(module, mp_policy)
    if policy is not None:
        fully_shard(
            module,
            mesh=mesh,
            mp_policy=policy,
            reshard_after_forward=reshard_after_forward,
        )
    else:
        fully_shard(module, mesh=mesh, reshard_after_forward=reshard_after_forward)


# FSDP allocates the buffers it gathers each module's parameters into on that
# module's first unshard, then reuses them for every later forward. When the first
# unshard is a forward under inference mode (the loop's warm eval), the buffers are
# inference tensors and the first training forward fails writing into them.
# Gathering once here, before any forward, allocates them as ordinary tensors.
def _allocate_unshard_buffers(model: nn.Module) -> None:
    """Unshard and reshard every FSDP module once, one module at a time."""
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.unshard()
            module.reshard()


def _mesh_size(mesh: Mapping[str, int], name: str) -> int:
    """Return the ranks along mesh dimension ``name``."""
    if name not in mesh:
        raise ValueError(f"mesh {dict(mesh)} has no dimension {name!r}.")
    return mesh[name]


def _gradient_bytes(module: nn.Module) -> dict[torch.dtype, int]:
    """Bytes of the gradients ``module``'s trainable parameters get, by dtype."""
    sizes: dict[torch.dtype, int] = {}
    for parameter in module.parameters():
        if parameter.requires_grad:
            sizes[parameter.dtype] = sizes.get(parameter.dtype, 0) + nbytes(
                parameter.numel(),
                parameter.dtype,
            )
    return sizes


@dataclass(frozen=True, slots=True, kw_only=True)
class _Unit:
    """One ``fully_shard`` call's parameters, as its collectives move them."""

    gathered: Mapping[torch.dtype, int]
    """Bytes all-gathered to compute, by the dtype they travel in."""

    reduced: Mapping[torch.dtype, int]
    """Bytes of gradient reduce-scattered after the backward, by dtype."""

    reshard: bool
    """Freed after the forward, so gathered again for the backward."""


# Mirrors ``_shard``: a matched module (or, under a mixed-precision policy, a
# BatchNorm, kept in float32) is its own unit, innermost first, and the root takes
# what no unit claimed. ``RecursiveSharded`` keeps its root gathered after the
# forward whatever ``reshard_after_forward`` says.
def _sharding_units(
    config: FullySharded.Config | HybridSharded.Config | RecursiveSharded.Config,
    model: nn.Module,
) -> list[_Unit]:
    """Split ``model``'s parameters into the units its FSDP strategy makes."""
    policy = _create_mp_policy(
        param_dtype=config.mp_param_dtype,
        reduce_dtype=config.mp_reduce_dtype,
        output_dtype=config.mp_output_dtype,
    )
    recursive = isinstance(config, RecursiveSharded.Config)
    matched = tuple(config.module_types) if recursive else ()
    claimed: set[int] = set()
    units: list[_Unit] = []
    for module in [*reversed(list(model.modules())[1:]), model]:
        root = module is model
        if not (
            root
            or isinstance(module, matched)
            or (policy is not None and isinstance(module, _BatchNorm))
        ):
            continue
        owned = [p for p in module.parameters() if id(p) not in claimed]
        claimed.update(id(p) for p in owned)
        unit_policy = _module_mp_policy(module, policy)
        gathered: dict[torch.dtype, int] = {}
        reduced: dict[torch.dtype, int] = {}
        for parameter in owned:
            gather = parameter.dtype
            reduce = parameter.dtype
            if unit_policy is not None:
                gather = unit_policy.param_dtype or parameter.dtype
                reduce = unit_policy.reduce_dtype or gather
            gathered[gather] = gathered.get(gather, 0) + nbytes(
                parameter.numel(),
                gather,
            )
            if parameter.requires_grad:
                reduced[reduce] = reduced.get(reduce, 0) + nbytes(
                    parameter.numel(),
                    reduce,
                )
        units.append(
            _Unit(
                gathered=gathered,
                reduced=reduced,
                reshard=config.reshard_after_forward and not (root and recursive),
            ),
        )
    return units


def _sharded_collectives(units: Sequence[_Unit], *, ranks: int) -> Cost:
    """All-gather each unit before its passes and reduce-scatter its gradients."""
    cells: dict[tuple[object, ...], int] = {}
    for unit in units:
        for dtype, size in unit.gathered.items():
            sent = ring_bytes("all_gather", size, ranks=ranks)
            for phase in ("primal", "adjoint") if unit.reshard else ("primal",):
                key = ("bytes", phase, "all_gather", dtype)
                cells[key] = cells.get(key, 0) + sent
        for dtype, size in unit.reduced.items():
            key = ("bytes", "adjoint", "reduce_scatter", dtype)
            cells[key] = cells.get(key, 0) + ring_bytes(
                "reduce_scatter",
                size,
                ranks=ranks,
            )
    return Cost(cells=cells)


# ZeRO-3's per-rank memory: parameters, gradients and optimizer state divide by
# the ranks; the largest unit is held whole while it computes and while its
# gradient waits to be reduce-scattered. What the trace saw for activations,
# inputs and temporaries belongs to one rank's batch already.
def _sharded_memory(
    units: Sequence[_Unit],
    *,
    ranks: int,
    memory: Mapping[str, int],
) -> dict[str, int]:
    """Turn one device's whole-model peak into one sharded rank's."""
    held = dict(memory)
    largest = {
        "parameter": max(sum(unit.gathered.values()) for unit in units),
        "gradient": max(sum(unit.reduced.values()) for unit in units),
        "optimizer": 0,
    }
    for category, whole in largest.items():
        held[category] = -(-held.get(category, 0) // ranks) + whole
    return {category: value for category, value in held.items() if value}


def _materialize_own(module: nn.Module, device: torch.device) -> None:
    """Materialize the outermost modules that share nothing, each by its own reset."""
    meta = [tensor.is_meta for _, tensor in named_meta_state(module)]
    if not any(meta):
        return
    if all(meta) and isinstance(module, HasResetParameters):
        materialize_meta(module, device)
        return
    if any(
        tensor.is_meta
        for tensor in (
            *module.parameters(recurse=False),
            *module.buffers(recurse=False),
        )
    ):
        raise ValueError(
            f"{type(module).__name__} holds shared tensors beside its own, or cannot "
            "reset them.",
        )
    for child in module.children():
        _materialize_own(child, device)


def _drop_omitted(
    omitted: Mapping[str, Tensor],
    module: nn.Module,
    state_dict: dict[str, Tensor],
    prefix: str,
    local_metadata: object,
) -> None:
    """Remove the omitted entries of a state dict being saved."""
    del module, local_metadata
    for name in omitted:
        del state_dict[prefix + name]


def _keep_omitted(
    omitted: Mapping[str, Tensor],
    module: nn.Module,
    state_dict: dict[str, Tensor],
    prefix: str,
    *hook_args: object,
) -> None:
    """Load each omitted parameter from itself, which copies nothing."""
    del module, hook_args
    kept = {prefix + name: value for name, value in omitted.items()}
    if unexpected := sorted(kept.keys() & state_dict.keys()):
        raise RuntimeError(f"Unexpected key(s) of omitted parameters: {unexpected}.")
    state_dict.update(kept)
