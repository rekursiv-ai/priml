"""Model hub utilities for loading models with consistent caching.

Provides unified interfaces for loading models from HuggingFace, torch.hub, etc.
with consistent caching behavior across all users.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import json
import logging
import os
import shutil
import tempfile

from torch import Tensor, nn
from treekle import json_loads

import torch

from priml.lib.userdirs import cache_dir


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from huggingface_hub import errors, hf_hub_download, snapshot_download
    from safetensors.torch import load_file, save_file
    from transformers.modeling_utils import PreTrainedModel
    from transformers.models.auto.auto_factory import _BaseAutoModelClass

else:
    from wrapt import lazy_import

    errors = lazy_import("huggingface_hub.errors")
    hf_hub_download = lazy_import("huggingface_hub", "hf_hub_download")
    snapshot_download = lazy_import("huggingface_hub", "snapshot_download")
    load_file = lazy_import("safetensors.torch", "load_file")
    save_file = lazy_import("safetensors.torch", "save_file")


_WEIGHT_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".msgpack", ".h5"},
)
"""Weight-bearing suffixes a tokenizer copy never carries."""

_OWNED_CORE_FILES: Final[frozenset[str]] = frozenset(
    {"config.json", "model.safetensors"},
)
"""Files ``save_hf_checkpoint`` writes itself and never accepts as auxiliary."""


def get_cache_dir() -> Path:
    """Return the cache directory for downloads no library env var governs.

    Loaders whose library reads its own variable -- ``HF_HOME`` for Hugging
    Face -- do NOT come here; they let the library resolve its own path. This
    function serves the loaders with no such variable, and hands them
    ``TORCH_HOME``: these are downloaded model weights, exactly what that
    cache holds, so one variable governs one tree instead of minting a
    parallel root nothing else knows about.

    ``torch.hub`` itself appends ``hub/`` (`torch.hub.get_dir`), so the
    tool subdirectories created here sit beside it, not inside it. With no
    ``TORCH_HOME`` the location is per-user and belongs to ``userdirs``,
    where ``rekursiv-ai`` IS the namespace segment; re-deriving that layout
    here would return ``~/.cache`` on macOS, where callers resolve
    ``~/Library/Caches``.

    Returns:
      models_dir: Path to the model cache directory (created if absent).

    """
    if (torch_home := os.environ.get("TORCH_HOME", "")) != "":
        models_dir = Path(torch_home)
    else:
        models_dir = cache_dir() / "rekursiv-ai" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def load_torch_hub_distributed(
    repository: str,
    model: str,
    *,
    skip_validation: bool = False,
) -> nn.Module:
    """Let rank zero populate the Hub cache before other ranks load a model.

    A rank-zero download failure is broadcast before peers enter ``hub.load``;
    otherwise they could wait indefinitely at their next distributed step.

    Args:
      repository: Torch Hub repository, ``owner/repo[:ref]``.
      model: Entry point name within the repository.
      skip_validation: Skip torch.hub's check that the ref is a branch or tag head;
        a commit pin needs it once its branch moves on.

    Returns:
      module: The loaded model.

    """
    distributed = torch.distributed
    if not distributed.is_available() or not distributed.is_initialized():
        return cast(
            nn.Module,
            torch.hub.load(repository, model, skip_validation=skip_validation),
        )

    loaded: nn.Module | None = None
    error: Exception | None = None
    if distributed.get_rank() == 0:
        try:
            loaded = cast(
                nn.Module,
                torch.hub.load(repository, model, skip_validation=skip_validation),
            )
        except Exception as exc:  # noqa: BLE001 -- Every rank must see any rank-zero failure.
            error = exc
    status = [str(error) if error is not None else None]
    distributed.broadcast_object_list(status, src=0)
    if status[0] is not None:
        if error is not None:
            raise error
        raise RuntimeError(f"rank 0 could not load {repository}/{model}: {status[0]}")
    if loaded is None:
        loaded = cast(
            nn.Module,
            torch.hub.load(repository, model, skip_validation=skip_validation),
        )
    return loaded


def load_transformers_model(
    model_id: str,
    model_class: str,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    revision: str | None = None,
    trust_remote_code: bool = False,
    force_redownload: bool = False,
    **kwargs: object,
) -> PreTrainedModel:
    """Load a model from HuggingFace with consistent caching.

    By default, attempts to load from cache first (offline mode), then falls back
    to downloading if not cached. This avoids network requests when models are
    already cached.

    Args:
      model_id: HuggingFace model identifier (e.g., "facebook/opt-125m")
      model_class: Transformers model class name string (e.g., "AutoModel",
                   "AutoImageProcessor"). Using string form delays transformers
                   import to avoid CUDA initialization before fork.
      device: Device to load model on (e.g., "cuda", "cpu")
      dtype: Data type to load model in (e.g., torch.float16), passed to
             from_pretrained() as ``dtype``.
      revision: Git revision to use (default: None = latest)
      trust_remote_code: Whether to trust remote code (default: False)
      force_redownload: Force download from internet, skip cache (default: False)
      **kwargs: Additional arguments passed to from_pretrained

    Returns:
      model: Loaded model

    Example:
      model = load_transformers_model(
          "facebook/opt-125m",
          "AutoModel",
          device="cuda",
          dtype=torch.float16,
      )

    """
    # Import transformers lazily to avoid CUDA initialization at module import time.
    # AutoImageProcessor, AutoProcessor, and SiglipVisionModel all initialize CUDA
    # as a side effect of import, which breaks fork-safe multiprocessing.
    # We use inline not `lazy_import` because `transformers` replaces its own
    # sys.modules entry during init, which is incompatible with LazyLoader.
    import transformers  # noqa: PLC0415 -- The loader keeps optional model dependencies off module import.

    logger = logging.getLogger(__name__)
    # ``transformers`` resolves attribute names lazily, so the lookup is untyped;
    # every ``Auto*`` class it names derives from ``_BaseAutoModelClass``.
    model_class_type = cast(
        "type[_BaseAutoModelClass]",
        getattr(transformers, model_class),
    )

    # No ``cache_dir=``: an explicit value OVERRIDES ``HF_HOME``, so passing
    # one here made every provisioned shared cache inert for this loader and
    # stranded weights in a second tree. Let huggingface_hub resolve its own
    # root from the environment.
    # ``dtype``, not ``torch_dtype``: transformers renamed it and now logs
    # "`torch_dtype` is deprecated! Use `dtype` instead!". The declared floor
    # (transformers>=4.57.0) already accepts the new spelling.
    if dtype is not None:
        kwargs["dtype"] = dtype

    # ``local_files_only`` controls offline/online behavior per call, so we
    # never mutate ``os.environ["HF_HUB_OFFLINE"]`` -- that env var is
    # process-global, and concurrent loads would interleave and clobber each
    # other's offline state.
    if force_redownload:
        logger.info("Force redownloading %s", model_id)
        model = model_class_type.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=trust_remote_code,
            local_files_only=False,
            force_download=True,
            **kwargs,
        )
    else:
        try:
            logger.debug("Attempting to load %s from cache (offline)", model_id)
            model = model_class_type.from_pretrained(
                model_id,
                revision=revision,
                trust_remote_code=trust_remote_code,
                local_files_only=True,
                force_download=False,
                **kwargs,
            )
            logger.debug("Loaded %s from cache", model_id)
        except OSError as e:
            # OSError only. ValueError here also caught malformed configs and
            # bad model code, so a genuinely broken checkpoint triggered a
            # network round-trip and surfaced the retry's traceback instead of
            # the real one. huggingface_hub raises LocalEntryNotFoundError --
            # a FileNotFoundError, hence OSError -- for an actual cache miss.
            logger.info("Cache miss for %s, downloading from HuggingFace", model_id)
            logger.debug("Cache miss reason: %s", e)
            model = model_class_type.from_pretrained(
                model_id,
                revision=revision,
                trust_remote_code=trust_remote_code,
                local_files_only=False,
                force_download=False,
                **kwargs,
            )

    if device is not None:
        model = model.to(device)

    return model


def resolve_hf_dtype(name: str) -> torch.dtype:
    """Map an HF ``torch_dtype`` string to a ``torch.dtype``.

    Args:
      name: Dtype name from HF ``config.json`` (e.g. ``"bfloat16"``).

    Returns:
      dtype: Corresponding ``torch.dtype``; defaults to ``float32``.

    """
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(
        name,
        torch.float32,
    )


# Transformers 5 writes ``dtype``; earlier versions wrote ``torch_dtype``.
def hf_config_dtype(hf_config: Mapping[str, object]) -> torch.dtype:
    """Return the dtype an HF ``config.json`` declares for its weights.

    Args:
      hf_config: The parsed ``config.json``.

    Returns:
      dtype: The declared ``torch.dtype``; bfloat16 when the config declares none,
        float32 when its ``torch_dtype`` is null. A ``dtype`` other than bfloat16,
        float16 and float32, such as ``"auto"``, counts as none.

    """
    declared = str(hf_config.get("dtype"))
    if declared not in {"bfloat16", "float16", "float32"}:
        declared = str(hf_config.get("torch_dtype", "bfloat16"))
    return resolve_hf_dtype(declared)


def load_local_state_dict(path: Path) -> dict[str, Tensor]:
    """Load sharded safetensors / pytorch_model.bin from a local dir.

    Args:
      path: Directory containing weight shards.

    Returns:
      state_dict: Merged state dict from all shards.

    """
    safetensors = sorted(path.glob("*.safetensors"))
    if safetensors:
        sd: dict[str, Tensor] = {}
        for shard in safetensors:
            sd.update(load_file(str(shard)))
        return sd
    pt = path / "pytorch_model.bin"
    if pt.exists():
        # torch.load is annotated `-> Any`; weights_only=True guarantees tensors.
        return cast(
            dict[str, Tensor],
            torch.load(str(pt), map_location="cpu", weights_only=True),
        )
    shards = sorted(path.glob("pytorch_model-*.bin"))
    if shards:
        pt_sd: dict[str, Tensor] = {}
        for shard in shards:
            pt_sd.update(
                cast(
                    dict[str, Tensor],
                    torch.load(str(shard), map_location="cpu", weights_only=True),
                ),
            )
        return pt_sd
    raise FileNotFoundError(f"No safetensors or pytorch_model weights found in {path}.")


def load_hf_checkpoint(
    path_or_repo: Path | str,
) -> tuple[dict[str, object], dict[str, Tensor]]:
    """Read an HF checkpoint's ``config.json`` and tensors as its files store them.

    The files are where :func:`hf_checkpoint_dir` finds them. Each tensor
    keeps its file's name and dtype. Building the model through
    transformers instead renames whatever its module tree names differently
    (transformers 5 fuses each layer's MoE experts into 3-D tensors) and
    materializes every weight on the host first.

    Args:
      path_or_repo: Local checkpoint directory, or a HuggingFace repo id.

    Returns:
      hf_config: The checkpoint's ``config.json`` as a dict.
      hf_sd: Every tensor of the checkpoint, on CPU, keyed by its file's name.

    Raises:
      ReadError: ``config.json`` is not a JSON object.

    """
    path = hf_checkpoint_dir(path_or_repo)
    hf_config = json_loads((path / "config.json").read_text(), dict[str, object])
    return hf_config, load_local_state_dict(path)


def hf_checkpoint_dir(path_or_repo: Path | str) -> Path:
    """Return an HF checkpoint's directory: a local one in place, else the Hub's.

    A local directory holding ``config.json`` is read in place; anything else
    is a Hub repo id, whose ``config.json`` and safetensors shards are
    downloaded into the Hugging Face cache.

    Args:
      path_or_repo: Local checkpoint directory, or a HuggingFace repo id.

    Returns:
      directory: Holds the checkpoint's ``config.json`` and weight shards.

    """
    path = Path(path_or_repo)
    if (path / "config.json").exists():
        return path
    return Path(
        snapshot_download(
            str(path_or_repo),
            allow_patterns=["config.json", "*.safetensors"],
        ),
    )


def hf_checkpoint_file(path_or_repo: Path | str, name: str) -> Path | None:
    """Return one file of an HF checkpoint, read in place or fetched from the Hub.

    A local directory holding ``config.json`` is read in place, as
    :func:`hf_checkpoint_dir` reads it; anything else is a Hub repo id.

    Args:
      path_or_repo: Local checkpoint directory, or a HuggingFace repo id.
      name: The file, e.g. ``tokenizer.json``.

    Returns:
      path: The file; ``None`` when the directory lacks it or the Hub reports
        the repo has no such entry. Any other Hub failure raises.

    """
    path = Path(path_or_repo)
    if (path / "config.json").exists():
        local = path / name
        return local if local.is_file() else None
    try:
        return Path(hf_hub_download(str(path_or_repo), name))
    except errors.RemoteEntryNotFoundError:
        return None


def hf_auxiliary_files(path_or_repo: Path | str, names: Iterable[str]) -> list[Path]:
    """Return those of ``names`` an HF checkpoint holds, in ``names``' order.

    Args:
      path_or_repo: Local checkpoint directory, or a HuggingFace repo id.
      names: Files wanted beside the weights, e.g. the tokenizer's.

    Returns:
      files: Each file of ``names`` the checkpoint has; see :func:`hf_checkpoint_file`.

    """
    return [
        path
        for name in names
        if (path := hf_checkpoint_file(path_or_repo, name)) is not None
    ]


def save_hf_checkpoint(
    path: Path | str,
    config: Mapping[str, object],
    state: Mapping[str, Tensor],
    *,
    auxiliary_files: Iterable[Path | str] = (),
) -> Path:
    """Save a Hugging Face checkpoint in a local directory.

    The checkpoint contains one ``config.json`` and one
    ``model.safetensors``. Large checkpoints are not split into shards because
    the loaders used here do not require Transformers' standard 5 GB sharding.

    Tensors are detached, moved to CPU, and made contiguous before saving, one
    at a time: each is released before the next is read, so a mapping that
    builds its tensors when read never holds two on the device.
    Their dtypes stay unchanged. Shared weights, such as a tied output head and
    token embedding, must appear only once in ``state``. Their sharing must be
    recorded in the config.

    The caller may also copy selected tokenizer or generation files. A new
    export is built in a temporary directory and published only after every
    file is written. An existing export is updated only when its config,
    auxiliary files, and file list still match. In that case, only
    ``model.safetensors`` is replaced.

    Args:
      path: Destination directory, created if absent.
      config: Values to write to ``config.json``.
      state: Tensors keyed by their Hugging Face names.
      auxiliary_files: Files to copy beside the config and weights. Each file
        is copied under its basename.

    Returns:
      directory: The checkpoint directory.

    Raises:
      ValueError: An auxiliary file conflicts with a checkpoint file, or an
        existing destination does not match the expected export.

    """
    directory = Path(path)
    metadata = _export_metadata(config, auxiliary_files=auxiliary_files)
    tensors: dict[str, Tensor] = {}
    # A mapping may build each tensor when read (a merged adapter on the device):
    # copy it to the host, then let it go before the next is built.
    for name, value in state.items():
        tensors[name] = value.detach().cpu().contiguous()
        del value
    if directory.exists():
        _validate_owned_export(directory, metadata)
        temporary = _sibling_temp_file(directory)
        try:
            save_file(tensors, str(temporary))
            temporary.replace(directory / "model.safetensors")
        finally:
            temporary.unlink(missing_ok=True)
        return directory

    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{directory.name}.staging-", dir=directory.parent),
    )
    try:
        for name, contents in metadata.items():
            (staging / name).write_bytes(contents)
        save_file(tensors, str(staging / "model.safetensors"))
        staging.rename(directory)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return directory


def _export_metadata(
    config: Mapping[str, object],
    *,
    auxiliary_files: Iterable[Path | str],
) -> dict[str, bytes]:
    """Materialize the immutable files an export will publish."""
    # Plain json, not treekle: HF readers reject ``py/*`` tags in config.json.
    metadata = {"config.json": (json.dumps(dict(config), indent=2) + "\n").encode()}
    for source in auxiliary_files:
        path = Path(source)
        name = path.name
        if name in metadata or name in _OWNED_CORE_FILES:
            raise ValueError(
                f"Auxiliary file conflicts with owned export file: {name}.",
            )
        if _is_weight_artifact(name):
            raise ValueError(f"Auxiliary file cannot be a weight artifact: {name}.")
        metadata[name] = path.read_bytes()
    return metadata


def _is_weight_artifact(name: str) -> bool:
    """Return whether a file name can add weights to an HF checkpoint."""
    return Path(name).suffix in _WEIGHT_SUFFIXES or name.endswith(".index.json")


def _validate_owned_export(directory: Path, metadata: Mapping[str, bytes]) -> None:
    """Require a complete export containing only the files this writer owns."""
    if not directory.is_dir():
        raise ValueError(f"HF export destination {directory} is not a directory.")
    entries = {entry.name: entry for entry in directory.iterdir()}
    weight_artifacts = sorted(
        name
        for name, entry in entries.items()
        if entry.is_file() and _is_weight_artifact(name) and name != "model.safetensors"
    )
    if weight_artifacts:
        raise ValueError(
            f"Refusing to write beside foreign/conflicting weight artifacts "
            f"{weight_artifacts} in {directory}.",
        )
    expected = set(metadata) | _OWNED_CORE_FILES
    unexpected = sorted(set(entries) - expected)
    missing = sorted(expected - set(entries))
    if unexpected or missing or any(not entry.is_file() for entry in entries.values()):
        raise ValueError(
            f"{directory} is not an owned HF export; missing={missing}, "
            f"unexpected={unexpected}.",
        )
    mismatched = [
        name
        for name, contents in metadata.items()
        if entries[name].read_bytes() != contents
    ]
    if mismatched:
        raise ValueError(
            f"{directory} immutable export metadata does not match: {mismatched}.",
        )


def _sibling_temp_file(directory: Path) -> Path:
    """Reserve a sibling temp path for an atomic weight replacement."""
    descriptor, name = tempfile.mkstemp(
        prefix=f".{directory.name}.weights-",
        suffix=".safetensors",
        dir=directory.parent,
    )
    os.close(descriptor)
    return Path(name)
