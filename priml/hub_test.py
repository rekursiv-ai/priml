from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, cast, override
from unittest.mock import MagicMock, Mock, patch

import json
import logging
import math
import os
import sys
import weakref

from huggingface_hub import errors
from torch import nn
from treekle import ReadError, json_loads

import httpx
import pytest
import torch

from priml import hub
from priml.hub import (
    get_cache_dir,
    hf_auxiliary_files,
    hf_checkpoint_dir,
    hf_checkpoint_file,
    hf_config_dtype,
    load_hf_checkpoint,
    load_local_state_dict,
    load_transformers_model,
    resolve_hf_dtype,
    save_hf_checkpoint,
)
from priml.lib.userdirs import cache_dir


if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from safetensors.torch import save_file
else:
    from wrapt import lazy_import

    save_file = lazy_import("safetensors.torch", "save_file")


class _AutoModelMock:
    def __init__(self) -> None:
        self.from_pretrained = MagicMock()


class _HubConfigMock:
    def __init__(self) -> None:
        self.to_dict = MagicMock()


class _HubModelMock:
    def __init__(self) -> None:
        self.to = MagicMock()
        self.state_dict = MagicMock()
        self.config = _HubConfigMock()


@contextmanager
def _mock_transformers(mock_auto_model: object) -> Generator[MagicMock]:
    """Inject a fake transformers module to avoid the ~3s real import."""
    fake = MagicMock()
    fake.AutoModel = mock_auto_model
    saved = sys.modules.get("transformers")
    sys.modules["transformers"] = cast(ModuleType, fake)
    try:
        yield fake
    finally:
        if saved is None:
            sys.modules.pop("transformers", None)
        else:
            sys.modules["transformers"] = saved


def test_get_cache_dir_follows_torch_home(monkeypatch: pytest.MonkeyPatch) -> None:
    """Weights with no library env var of their own share TORCH_HOME."""
    monkeypatch.setenv("TORCH_HOME", "/opt/scratch/models/torch")
    with patch("pathlib.Path.mkdir"):
        models_dir = get_cache_dir()
    assert models_dir == Path("/opt/scratch/models/torch")


def test_get_cache_dir_defers_to_userdirs(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no TORCH_HOME the location is per-user and userdirs owns it.

    Re-deriving the XDG layout here returned ``~/.cache`` on macOS, where
    ``cache_dir()`` resolves ``~/Library/Caches`` -- so hub wrote to a
    directory no other caller read.
    """
    monkeypatch.delenv("TORCH_HOME", raising=False)
    with patch("pathlib.Path.mkdir"):
        models_dir = get_cache_dir()
    assert models_dir == cache_dir() / "rekursiv-ai" / "models"


def test_get_cache_dir_creates_directory():
    """Test get_cache_dir creates directory if it doesn't exist."""
    with patch("pathlib.Path.mkdir") as mock_mkdir:
        get_cache_dir()
        mock_mkdir.assert_called_once_with(parents=True, exist_ok=True)


def test_load_transformers_model_with_class(caplog: pytest.LogCaptureFixture) -> None:
    """Test load_transformers_model with string class name."""
    mock_model = _HubModelMock()
    mock_model.to = MagicMock(return_value=mock_model)
    mock_auto_model = _AutoModelMock()
    mock_auto_model.from_pretrained.return_value = mock_model

    with (
        patch("pathlib.Path.mkdir"),
        _mock_transformers(mock_auto_model),
        caplog.at_level(logging.DEBUG, logger="priml.hub"),
    ):
        model = load_transformers_model("test/model", "AutoModel", device="cpu")

        assert model == mock_model
        assert [record.getMessage() for record in caplog.records] == [
            "Attempting to load test/model from cache (offline)",
            "Loaded test/model from cache",
        ]
        assert {record.name for record in caplog.records} == {"priml.hub"}
        mock_auto_model.from_pretrained.assert_called_once()
        call_kwargs = mock_auto_model.from_pretrained.call_args.kwargs
        # No cache_dir kwarg: passing one overrides HF_HOME, which is how a
        # provisioned shared cache became inert for every priml processor.
        assert "cache_dir" not in call_kwargs
        assert call_kwargs["revision"] is None
        assert call_kwargs["trust_remote_code"] is False


def test_load_transformers_model_with_revision():
    """Test load_transformers_model with specific revision."""
    mock_model = _HubModelMock()
    mock_auto_model = _AutoModelMock()
    mock_auto_model.from_pretrained.return_value = mock_model

    with _mock_transformers(mock_auto_model):
        load_transformers_model("test/model", "AutoModel", revision="v1.0")

        call_kwargs = mock_auto_model.from_pretrained.call_args.kwargs
        assert call_kwargs["revision"] == "v1.0"


def test_load_transformers_model_with_trust_remote_code():
    """Test load_transformers_model with trust_remote_code."""
    mock_model = _HubModelMock()
    mock_auto_model = _AutoModelMock()
    mock_auto_model.from_pretrained.return_value = mock_model

    with _mock_transformers(mock_auto_model):
        load_transformers_model("test/model", "AutoModel", trust_remote_code=True)

        call_kwargs = mock_auto_model.from_pretrained.call_args.kwargs
        assert call_kwargs["trust_remote_code"] is True


def test_load_transformers_model_with_device():
    """Test load_transformers_model moves to device."""
    mock_model = _HubModelMock()
    mock_auto_model = _AutoModelMock()
    mock_auto_model.from_pretrained.return_value = mock_model

    with _mock_transformers(mock_auto_model):
        load_transformers_model("test/model", "AutoModel", device="cpu")

        mock_model.to.assert_called_once_with("cpu")


def test_load_transformers_model_extra_kwargs():
    """Test load_transformers_model passes extra kwargs."""
    mock_model = _HubModelMock()
    mock_auto_model = _AutoModelMock()
    mock_auto_model.from_pretrained.return_value = mock_model

    with _mock_transformers(mock_auto_model):
        load_transformers_model(
            "test/model",
            "AutoModel",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )

        call_kwargs = mock_auto_model.from_pretrained.call_args.kwargs
        assert call_kwargs["torch_dtype"] == torch.float16
        assert call_kwargs["low_cpu_mem_usage"] is True


def test_dtype_uses_the_current_transformers_spelling() -> None:
    """``dtype=`` reaches from_pretrained as ``dtype``, not ``torch_dtype``.

    transformers deprecated ``torch_dtype`` and warns on every call that uses
    it; the declared floor already accepts the new name.
    """
    mock_auto_model = _AutoModelMock()
    mock_auto_model.from_pretrained.return_value = MagicMock()

    with _mock_transformers(mock_auto_model):
        load_transformers_model("test/model", "AutoModel", dtype=torch.float16)

    call_kwargs = mock_auto_model.from_pretrained.call_args.kwargs
    assert call_kwargs["dtype"] == torch.float16
    assert "torch_dtype" not in call_kwargs


def test_load_transformers_model_no_global_env_mutation() -> None:
    """load_transformers_model must not touch process-global offline state.

    The HF_HUB_OFFLINE env var and the transformers logger level are
    process-global; concurrent loads would interleave/clobber them. Offline
    behavior is controlled per-call via local_files_only instead.
    """
    sentinel = "w7-sentinel-value"
    transformers_logger = logging.getLogger("transformers")
    original_logger_level = transformers_logger.level

    # Capture process-global state *during* from_pretrained -- the old code
    # toggled it around the call and restored in finally, so the leak is only
    # observable mid-call.
    observed: dict[str, object] = {}

    def _capture(*_args: object, **_kwargs: object) -> MagicMock:
        observed["env"] = os.environ.get("HF_HUB_OFFLINE")
        observed["level"] = transformers_logger.level
        return MagicMock()

    mock_auto_model = _AutoModelMock()
    mock_auto_model.from_pretrained.side_effect = _capture

    with (
        patch.dict(os.environ, {"HF_HUB_OFFLINE": sentinel}, clear=False),
        _mock_transformers(mock_auto_model),
    ):
        load_transformers_model("test/model", "AutoModel")

    # Env var and logger level untouched even mid-call.
    assert observed["env"] == sentinel
    assert observed["level"] == original_logger_level
    # Cache-first path still requests offline via local_files_only.
    call_kwargs = mock_auto_model.from_pretrained.call_args.kwargs
    assert call_kwargs["local_files_only"] is True


def test_load_transformers_model_cache_miss_falls_back_online(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """On cache miss, retries with local_files_only=False (no env toggling)."""
    mock_model = _HubModelMock()
    mock_auto_model = _AutoModelMock()
    mock_auto_model.from_pretrained.side_effect = [OSError("cache miss"), mock_model]

    with (
        _mock_transformers(mock_auto_model),
        caplog.at_level(logging.DEBUG, logger="priml.hub"),
    ):
        model = load_transformers_model("test/model", "AutoModel")

    assert [record.getMessage() for record in caplog.records] == [
        "Attempting to load test/model from cache (offline)",
        "Cache miss for test/model, downloading from HuggingFace",
        "Cache miss reason: cache miss",
    ]
    assert model == mock_model
    assert mock_auto_model.from_pretrained.call_count == 2
    assert [call.args for call in mock_auto_model.from_pretrained.call_args_list] == [
        ("test/model",),
        ("test/model",),
    ]
    first_kwargs = mock_auto_model.from_pretrained.call_args_list[0].kwargs
    second_kwargs = mock_auto_model.from_pretrained.call_args_list[1].kwargs
    assert first_kwargs["local_files_only"] is True
    assert second_kwargs["local_files_only"] is False


def test_load_transformers_model_force_redownload_skips_the_cache(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_model = _HubModelMock()
    mock_auto_model = _AutoModelMock()
    mock_auto_model.from_pretrained.return_value = mock_model

    with (
        _mock_transformers(mock_auto_model),
        caplog.at_level(logging.DEBUG, logger="priml.hub"),
    ):
        model = load_transformers_model(
            "test/model",
            "AutoModel",
            force_redownload=True,
        )

    assert [record.getMessage() for record in caplog.records] == [
        "Force redownloading test/model",
    ]
    assert model == mock_model
    mock_auto_model.from_pretrained.assert_called_once_with(
        "test/model",
        revision=None,
        trust_remote_code=False,
        local_files_only=False,
        force_download=True,
    )
    call_kwargs = mock_auto_model.from_pretrained.call_args.kwargs
    assert call_kwargs["local_files_only"] is False
    assert call_kwargs["force_download"] is True


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("bfloat16", torch.bfloat16),
        ("float16", torch.float16),
        ("float32", torch.float32),
        ("int8", torch.float32),
    ],
)
def test_resolve_hf_dtype_maps_names_and_defaults_to_float32(
    name: str,
    expected: torch.dtype,
) -> None:
    assert resolve_hf_dtype(name) == expected


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        ({}, torch.bfloat16),
        ({"torch_dtype": "float16"}, torch.float16),
        ({"torch_dtype": "float32"}, torch.float32),
        ({"torch_dtype": None}, torch.float32),
        ({"dtype": "float32"}, torch.float32),
        ({"dtype": None}, torch.bfloat16),
        ({"dtype": None, "torch_dtype": "float16"}, torch.float16),
        ({"dtype": "float32", "torch_dtype": "float16"}, torch.float32),
        ({"dtype": "float16", "torch_dtype": "float32"}, torch.float16),
        ({"dtype": "bfloat16", "torch_dtype": "float16"}, torch.bfloat16),
    ],
)
def test_hf_config_dtype_reads_dtype_before_torch_dtype(
    declared: dict[str, object],
    expected: torch.dtype,
) -> None:
    assert hf_config_dtype(declared) == expected


@pytest.mark.parametrize("unfamiliar", ["auto", "torch.float16", {"": "float16"}])
@pytest.mark.parametrize(
    ("declared", "expected"),
    [({}, torch.bfloat16), ({"torch_dtype": "float16"}, torch.float16)],
)
def test_hf_config_dtype_passes_over_an_unfamiliar_dtype(
    unfamiliar: object,
    declared: dict[str, object],
    expected: torch.dtype,
) -> None:
    assert hf_config_dtype({"dtype": unfamiliar, **declared}) == expected


def test_load_local_state_dict_merges_pytorch_shards(tmp_path: Path) -> None:
    torch.save({"a": torch.ones(3)}, tmp_path / "pytorch_model-00001-of-00002.bin")
    torch.save({"b": torch.zeros(2)}, tmp_path / "pytorch_model-00002-of-00002.bin")

    state_dict = load_local_state_dict(tmp_path)

    assert set(state_dict) == {"a", "b"}
    torch.testing.assert_close(state_dict["b"], torch.zeros(2))


def test_load_local_state_dict_loads_single_pytorch_file_on_cpu(tmp_path: Path) -> None:
    checkpoint = tmp_path / "pytorch_model.bin"
    checkpoint.touch()
    expected = {"weight": torch.tensor([2.0, 3.0])}

    with patch("torch.load", return_value=expected) as load:
        result = load_local_state_dict(tmp_path)

    assert result == expected
    load.assert_called_once_with(str(checkpoint), map_location="cpu", weights_only=True)


def test_load_local_state_dict_rejects_a_directory_without_weights(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="No safetensors or pytorch_model"):
        load_local_state_dict(tmp_path)


def test_load_hf_checkpoint_reads_a_local_safetensors_directory(tmp_path: Path) -> None:
    """A directory with ``config.json`` never touches transformers."""
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "tiny", "hidden_size": 4}),
    )
    weights = {"a.weight": torch.arange(4.0), "b.bias": torch.zeros(2)}
    save_file(weights, str(tmp_path / "model.safetensors"))

    with patch("priml.hub.snapshot_download") as mock_download:
        hf_config, hf_sd = load_hf_checkpoint(tmp_path)

    mock_download.assert_not_called()
    assert hf_config == {"model_type": "tiny", "hidden_size": 4}
    assert hf_sd.keys() == weights.keys()
    for key, value in weights.items():
        torch.testing.assert_close(hf_sd[key], value)


def test_load_hf_checkpoint_reads_a_local_pytorch_bin(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "tiny"}))
    torch.save({"w": torch.ones(3)}, tmp_path / "pytorch_model.bin")

    hf_config, hf_sd = load_hf_checkpoint(str(tmp_path))

    assert hf_config == {"model_type": "tiny"}
    torch.testing.assert_close(hf_sd["w"], torch.ones(3))


def test_load_hf_checkpoint_does_not_treat_config_file_as_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_text("not a directory")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "tiny"}))
    snapshot = _hub_snapshot(tmp_path / "snapshot", {"model_type": "remote"})
    download = Mock(return_value=str(snapshot))
    monkeypatch.setattr(hub, "snapshot_download", download)

    config, _ = load_hf_checkpoint(checkpoint)

    assert download.call_args.args == (str(checkpoint),)
    assert config == {"model_type": "remote"}


def test_load_hf_checkpoint_rejects_a_non_object_config(tmp_path: Path) -> None:
    """A ``config.json`` that is not a JSON object is caller input, not a KeyError."""
    (tmp_path / "config.json").write_text(json.dumps([1, 2]))
    torch.save({}, tmp_path / "pytorch_model.bin")

    with pytest.raises(ReadError):
        load_hf_checkpoint(tmp_path)


def test_load_hf_checkpoint_reads_a_repo_ids_files_as_stored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A repo id is downloaded and read as a local directory is: names and dtypes kept.

    Through transformers the names were its module tree's, which differ from the
    files' (fused 3-D experts in transformers 5), and every tensor was cast.
    """
    stored = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": torch.ones(
            2,
            3,
            dtype=torch.bfloat16,
        ),
    }
    snapshot = _hub_snapshot(tmp_path, {"model_type": "tiny"}, stored)
    download = Mock(return_value=str(snapshot))
    monkeypatch.setattr(hub, "snapshot_download", download)

    hf_config, hf_sd = load_hf_checkpoint("org/tiny")

    download.assert_called_once_with(
        "org/tiny",
        allow_patterns=["config.json", "*.safetensors"],
    )
    assert hf_config == {"model_type": "tiny"}
    assert hf_sd.keys() == stored.keys()
    for key, value in stored.items():
        assert hf_sd[key].dtype == torch.bfloat16
        assert torch.equal(hf_sd[key], value)


def test_load_hf_checkpoint_rejects_a_non_object_remote_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _hub_snapshot(tmp_path, ["not", "an", "object"])
    monkeypatch.setattr(hub, "snapshot_download", Mock(return_value=str(snapshot)))

    with pytest.raises(ReadError):
        load_hf_checkpoint("org/tiny")


def test_hf_checkpoint_dir_reads_a_directory_in_place_and_fetches_a_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a repo's config and safetensors shards download: they are what loads."""
    local = tmp_path / "local"
    local.mkdir()
    (local / "config.json").write_text("{}")
    download = Mock(return_value=str(tmp_path / "snapshot"))
    monkeypatch.setattr(hub, "snapshot_download", download)

    assert hf_checkpoint_dir(str(local)) == local
    download.assert_not_called()
    assert hf_checkpoint_dir("org/tiny") == tmp_path / "snapshot"
    download.assert_called_once_with(
        "org/tiny",
        allow_patterns=["config.json", "*.safetensors"],
    )


def test_hf_checkpoint_file_reads_a_local_directory_in_place(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hub, "hf_hub_download", Mock(side_effect=AssertionError))
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "vocab.json").write_text("{}")
    assert hf_checkpoint_file(tmp_path, "vocab.json") == tmp_path / "vocab.json"
    assert hf_checkpoint_file(str(tmp_path), "merges.txt") is None


def test_hf_checkpoint_file_fetches_a_repo_and_maps_a_missing_entry_to_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "vocab.json").write_text("{}")
    download = _FakeHubDownload(tmp_path)
    monkeypatch.setattr(hub, "hf_hub_download", download)
    assert hf_checkpoint_file("org/tiny", "vocab.json") == tmp_path / "vocab.json"
    assert hf_checkpoint_file("org/tiny", "merges.txt") is None
    assert download.repo_ids == ["org/tiny", "org/tiny"]


def test_hf_checkpoint_file_raises_any_other_hub_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hub, "hf_hub_download", Mock(side_effect=ConnectionError))
    with pytest.raises(ConnectionError):
        hf_checkpoint_file("org/tiny", "vocab.json")


def test_hf_auxiliary_files_keep_the_named_order_and_skip_the_absent(
    tmp_path: Path,
) -> None:
    for name in ("config.json", "vocab.json", "tokenizer.json"):
        (tmp_path / name).write_text(name)
    assert hf_auxiliary_files(
        tmp_path,
        ["vocab.json", "merges.txt", "tokenizer.json"],
    ) == [tmp_path / "vocab.json", tmp_path / "tokenizer.json"]


def test_save_hf_checkpoint_round_trips_locally(tmp_path: Path) -> None:
    """Load back the exact config and tensors written by a local export."""
    config = {"model_type": "toy", "hidden_size": 4}
    state = {
        "model.embed_tokens.weight": torch.arange(12.0).reshape(3, 4),
        "lm_head.weight": torch.arange(12.0).reshape(4, 3),
        # Non-contiguous on arrival: safetensors refuses those, so the save
        # must make them contiguous without touching the values.
        "model.norm.weight": torch.arange(6.0).reshape(2, 3).t(),
    }
    directory = save_hf_checkpoint(
        tmp_path / "nested" / "deeper" / "out",
        config,
        state,
    )

    hf_config, hf_sd = load_hf_checkpoint(directory)

    assert hf_config == config
    for name, value in state.items():
        torch.testing.assert_close(hf_sd[name], value, rtol=0, atol=0)


class _BuiltOnRead(Mapping[str, torch.Tensor]):
    """Tensors built when read, each only once the one read before is gone.

    A device-resident policy builds each exported tensor (a merged adapter); a save
    that held them all would need a second copy of the policy on the device.
    """

    def __init__(self, shapes: dict[str, tuple[int, int]]) -> None:
        self.shapes = shapes
        self.alive: list[str] = []

    @override
    def __getitem__(self, name: str) -> torch.Tensor:
        assert not self.alive, f"{self.alive} still held when {name} was read"
        # Transposed, so the save's ``contiguous`` copies rather than aliasing.
        built = (
            torch.arange(float(math.prod(self.shapes[name])))
            .reshape(self.shapes[name][::-1])
            .t()
        )
        self.alive.append(name)
        weakref.finalize(built, self.alive.remove, name)
        return built

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self.shapes)

    @override
    def __len__(self) -> int:
        return len(self.shapes)


def test_save_hf_checkpoint_drops_each_tensor_before_reading_the_next(
    tmp_path: Path,
) -> None:
    state = _BuiltOnRead({"embed.weight": (3, 4), "norm.weight": (2, 5)})
    directory = save_hf_checkpoint(tmp_path / "out", {"model_type": "toy"}, state)
    _, saved = load_hf_checkpoint(directory)
    assert {name: tuple(t.shape) for name, t in saved.items()} == state.shapes


def test_save_hf_checkpoint_accepts_a_non_dict_mapping(tmp_path: Path) -> None:
    """Accept every mapping type promised by the public signature."""
    config = MappingProxyType({"model_type": "toy"})
    directory = save_hf_checkpoint(tmp_path / "out", config, {"weight": torch.ones(1)})

    saved = json_loads((directory / "config.json").read_text(), dict[str, object])
    assert saved == dict(config)


def test_save_hf_checkpoint_copies_only_explicit_auxiliary_files(
    tmp_path: Path,
) -> None:
    """Copy only the auxiliary files selected by the caller."""
    source = tmp_path / "source"
    source.mkdir()
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "config.json",
        "preprocessor_config.json",
        "model.safetensors",
        "old.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
    ):
        (source / name).write_bytes(b"stale")

    out = save_hf_checkpoint(
        tmp_path / "out",
        {"model_type": "toy"},
        {"w": torch.zeros(2, 3)},
        auxiliary_files=[
            source / "tokenizer.json",
            source / "tokenizer_config.json",
            source / "special_tokens_map.json",
            source / "generation_config.json",
        ],
    )

    assert {entry.name for entry in out.iterdir()} == {
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
    }


@pytest.mark.parametrize(
    "name",
    ["config.json", "model.safetensors", "weights.pt", "model.safetensors.index.json"],
)
def test_save_hf_checkpoint_rejects_conflicting_auxiliary_files(
    tmp_path: Path,
    name: str,
) -> None:
    """Reject auxiliary files that could replace owned checkpoint files."""
    source = tmp_path / name
    source.write_bytes(b"stale")
    with pytest.raises(ValueError, match="Auxiliary file"):
        save_hf_checkpoint(
            tmp_path / "out",
            {},
            {"w": torch.ones(1)},
            auxiliary_files=[source],
        )


def test_save_hf_checkpoint_rejects_duplicate_auxiliary_basenames(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first" / "tokenizer.json"
    second = tmp_path / "second" / "tokenizer.json"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"first tokenizer")
    second.write_bytes(b"second tokenizer")
    out = tmp_path / "out"

    with pytest.raises(ValueError, match="Auxiliary file"):
        save_hf_checkpoint(
            out,
            {},
            {"w": torch.zeros(2, 3)},
            auxiliary_files=[first, second],
        )

    assert not out.exists()
    assert first.read_bytes() == b"first tokenizer"
    assert second.read_bytes() == b"second tokenizer"


def test_save_hf_checkpoint_refuses_foreign_shards(tmp_path: Path) -> None:
    """A stale shard would merge into every later load of the directory."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "model-00001-of-00002.safetensors").write_bytes(b"stale")

    with pytest.raises(ValueError, match="foreign"):
        save_hf_checkpoint(out, {"model_type": "toy"}, {"w": torch.zeros(2, 3)})


@pytest.mark.parametrize(
    "name",
    [
        "pytorch_model.bin",
        "weights.pt",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    ],
)
def test_save_hf_checkpoint_refuses_all_conflicting_weight_artifacts(
    tmp_path: Path,
    name: str,
) -> None:
    """Refuse every recognized foreign weight artifact beside an export."""
    out = tmp_path / "out"
    out.mkdir()
    (out / name).write_bytes(b"stale")
    with pytest.raises(ValueError, match="weight artifacts"):
        save_hf_checkpoint(out, {}, {"w": torch.ones(1)})


def test_save_hf_checkpoint_refuses_a_file_destination(tmp_path: Path) -> None:
    """Refuse a destination path that is an existing regular file."""
    out = tmp_path / "out"
    out.write_bytes(b"not a directory")

    with pytest.raises(ValueError, match="is not a directory"):
        save_hf_checkpoint(out, {}, {"w": torch.ones(1)})

    assert out.read_bytes() == b"not a directory"


@pytest.mark.parametrize(
    ("extra", "remove", "match"),
    [
        ("notes.txt", None, r"unexpected=\['notes.txt'\]"),
        (None, "config.json", r"missing=\['config.json'\]"),
        ("subdir/", None, r"unexpected=\['subdir'\]"),
    ],
)
def test_save_hf_checkpoint_refuses_a_directory_it_does_not_own(
    tmp_path: Path,
    extra: str | None,
    remove: str | None,
    match: str,
) -> None:
    """Refuse to replace weights in a directory with a foreign file set."""
    out = save_hf_checkpoint(tmp_path / "out", {}, {"w": torch.ones(1)})
    before = (out / "model.safetensors").read_bytes()
    if extra is not None and extra.endswith("/"):
        (out / extra.rstrip("/")).mkdir()
    elif extra is not None:
        (out / extra).write_text("x")
    if remove is not None:
        (out / remove).unlink()

    with pytest.raises(ValueError, match=match):
        save_hf_checkpoint(out, {}, {"w": torch.zeros(1)})

    assert (out / "model.safetensors").read_bytes() == before


def _fail_save(state: object, filename: str) -> None:
    """Write a partial file, then fail as a safetensors write error would."""
    del state
    Path(filename).write_bytes(b"partial")
    raise RuntimeError("write failed")


def test_save_hf_checkpoint_failure_never_publishes_partial_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Leave no destination or staging directory after an initial save fails."""
    out = tmp_path / "out"
    monkeypatch.setattr(hub, "save_file", _fail_save)
    with pytest.raises(RuntimeError, match="write failed"):
        save_hf_checkpoint(out, {}, {"w": torch.ones(1)})

    assert list(tmp_path.iterdir()) == []


def test_save_hf_checkpoint_reports_the_write_error_when_cleanup_fails_too(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hub, "save_file", _remove_staging_and_fail)
    with pytest.raises(RuntimeError, match="write failed"):
        save_hf_checkpoint(tmp_path / "out", {}, {"w": torch.ones(1)})


def _remove_staging_and_fail(state: object, filename: str) -> None:
    del state
    staging = Path(filename).parent
    (staging / "config.json").unlink()
    staging.rmdir()
    raise RuntimeError("write failed")


def test_save_hf_checkpoint_writes_beside_the_export_it_renames_onto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rename is atomic only within one filesystem, which a sibling shares."""
    write = Mock(wraps=save_file)
    monkeypatch.setattr(hub, "save_file", write)
    out = tmp_path / "exports" / "out"
    for value in (1.0, 2.0):
        save_hf_checkpoint(out, {}, {"w": torch.tensor([value])})

    staged, replacement = (
        Path(cast(str, call.args[1])) for call in write.call_args_list
    )
    assert staged.parent.parent == replacement.parent == out.parent


def test_save_hf_checkpoint_updates_an_export_an_earlier_release_wrote(
    tmp_path: Path,
) -> None:
    """An update compares ``config.json`` byte for byte, so its layout is fixed."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "config.json").write_text('{\n  "model_type": "toy"\n}\n')
    save_file({"w": torch.ones(1)}, str(out / "model.safetensors"))

    save_hf_checkpoint(out, {"model_type": "toy"}, {"w": torch.zeros(1)})

    _, state = load_hf_checkpoint(out)
    assert torch.equal(state["w"], torch.zeros(1))


def test_save_hf_checkpoint_atomically_replaces_owned_weights(tmp_path: Path) -> None:
    """Replace only the weights when updating an owned export."""
    out = save_hf_checkpoint(
        tmp_path / "out",
        {"model_type": "toy"},
        {"w": torch.ones(1)},
    )
    save_hf_checkpoint(out, {"model_type": "toy"}, {"w": torch.zeros(1)})
    _, state = load_hf_checkpoint(out)
    torch.testing.assert_close(state["w"], torch.zeros(1))
    assert {entry.name for entry in out.iterdir()} == {
        "config.json",
        "model.safetensors",
    }


def test_save_hf_checkpoint_rejects_changed_immutable_metadata(tmp_path: Path) -> None:
    """Reject a re-export whose immutable metadata changed."""
    out = save_hf_checkpoint(
        tmp_path / "out",
        {"model_type": "toy"},
        {"w": torch.ones(1)},
    )
    before = (out / "model.safetensors").read_bytes()
    with pytest.raises(ValueError, match="metadata does not match"):
        save_hf_checkpoint(out, {"model_type": "other"}, {"w": torch.zeros(1)})
    assert (out / "model.safetensors").read_bytes() == before


def test_failed_owned_overwrite_preserves_old_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve the published weights when their replacement fails."""
    out = save_hf_checkpoint(
        tmp_path / "out",
        {"model_type": "toy"},
        {"w": torch.ones(1)},
    )
    before = (out / "model.safetensors").read_bytes()
    monkeypatch.setattr(hub, "save_file", _fail_save)
    with pytest.raises(RuntimeError, match="write failed"):
        save_hf_checkpoint(out, {"model_type": "toy"}, {"w": torch.zeros(1)})

    assert (out / "model.safetensors").read_bytes() == before
    assert list(tmp_path.iterdir()) == [out]


def test_load_local_state_dict_merges_safetensors_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = tmp_path / "a.safetensors"
    second = tmp_path / "b.safetensors"
    first.touch()
    second.touch()
    seen: list[str] = []

    def load_file(path: str) -> dict[str, torch.Tensor]:
        seen.append(path)
        if path == str(first):
            return {"shared": torch.tensor([2.0]), "first": torch.tensor([3.0])}
        return {"shared": torch.tensor([5.0]), "second": torch.tensor([7.0])}

    monkeypatch.setattr(hub, "load_file", load_file)

    state_dict = load_local_state_dict(tmp_path)

    assert seen == [str(first), str(second)]
    assert state_dict == {
        "shared": torch.tensor([5.0]),
        "first": torch.tensor([3.0]),
        "second": torch.tensor([7.0]),
    }


def test_load_local_state_dict_reads_pytorch_shards_with_safe_loading(
    tmp_path: Path,
) -> None:
    first = tmp_path / "pytorch_model-00001-of-00002.bin"
    second = tmp_path / "pytorch_model-00002-of-00002.bin"
    first.touch()
    second.touch()

    with patch(
        "torch.load",
        side_effect=[{"a": torch.tensor([2.0])}, {"b": torch.tensor([3.0])}],
    ) as load:
        state_dict = load_local_state_dict(tmp_path)

    assert state_dict == {"a": torch.tensor([2.0]), "b": torch.tensor([3.0])}
    assert [call.args[0] for call in load.call_args_list] == [str(first), str(second)]
    assert all(
        call.kwargs == {"map_location": "cpu", "weights_only": True}
        for call in load.call_args_list
    )


def test_load_torch_hub_distributed_rank_zero_broadcasts_success() -> None:
    model = nn.Linear(2, 3)

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.broadcast_object_list") as broadcast,
        patch("torch.hub.load", return_value=model) as load,
    ):
        result = hub.load_torch_hub_distributed("owner/repo", "entry")

    assert result is model
    load.assert_called_once_with("owner/repo", "entry", skip_validation=False)
    broadcast.assert_called_once_with([None], src=0)


def test_load_torch_hub_distributed_nonzero_rank_loads_after_broadcast() -> None:
    model = nn.Linear(2, 3)

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=1),
        patch("torch.distributed.broadcast_object_list") as broadcast,
        patch("torch.hub.load", return_value=model) as load,
    ):
        result = hub.load_torch_hub_distributed("owner/repo", "entry")

    assert result is model
    load.assert_called_once_with("owner/repo", "entry", skip_validation=False)
    broadcast.assert_called_once_with([None], src=0)


@pytest.mark.parametrize(("available", "initialized"), [(False, True), (True, False)])
def test_torch_hub_distributed_loads_directly_without_process_group(
    available: bool,
    initialized: bool,
) -> None:
    model = nn.Linear(2, 3)
    with (
        patch("torch.distributed.is_available", return_value=available),
        patch("torch.distributed.is_initialized", return_value=initialized),
        patch("torch.hub.load", return_value=model) as load,
        patch("torch.distributed.broadcast_object_list") as broadcast,
    ):
        result = hub.load_torch_hub_distributed("owner/repo", "entry")

    assert result is model
    load.assert_called_once_with("owner/repo", "entry", skip_validation=False)
    broadcast.assert_not_called()


@pytest.mark.parametrize(("initialized", "rank"), [(False, 0), (True, 0), (True, 1)])
def test_load_torch_hub_distributed_forwards_skip_validation(
    initialized: bool,
    rank: int,
) -> None:
    model = nn.Linear(2, 3)
    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=initialized),
        patch("torch.distributed.get_rank", return_value=rank),
        patch("torch.distributed.broadcast_object_list"),
        patch("torch.hub.load", return_value=model) as load,
    ):
        result = hub.load_torch_hub_distributed(
            "owner/repo:0123abc",
            "entry",
            skip_validation=True,
        )

    assert result is model
    load.assert_called_once_with("owner/repo:0123abc", "entry", skip_validation=True)


def test_load_torch_hub_distributed_broadcasts_remote_failure() -> None:
    def broadcast_failure(status: list[object], *, src: int) -> None:
        del src
        status[0] = "download failed"

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=1),
        patch(
            "torch.distributed.broadcast_object_list",
            side_effect=broadcast_failure,
        ) as broadcast,
        patch("torch.hub.load") as load,
        pytest.raises(
            RuntimeError,
            match=r"^rank 0 could not load owner/repo/entry: download failed$",
        ) as error,
    ):
        hub.load_torch_hub_distributed("owner/repo", "entry")

    assert str(error.value) == "rank 0 could not load owner/repo/entry: download failed"
    broadcast.assert_called_once_with(["download failed"], src=0)
    load.assert_not_called()


def test_load_torch_hub_distributed_broadcasts_rank_zero_failure() -> None:
    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.broadcast_object_list") as broadcast,
        patch("torch.hub.load", side_effect=OSError("download failed")),
        pytest.raises(OSError, match="download failed"),
    ):
        hub.load_torch_hub_distributed("owner/repo", "entry")

    broadcast.assert_called_once_with(["download failed"], src=0)


def test_load_transformers_model_forwards_options_on_forced_download() -> None:
    mock_model = _HubModelMock()
    mock_model.to.return_value = mock_model
    mock_auto_model = _AutoModelMock()
    mock_auto_model.from_pretrained.return_value = mock_model

    with _mock_transformers(mock_auto_model):
        result = load_transformers_model(
            "org/model",
            "AutoModel",
            device="cpu",
            dtype=torch.float16,
            revision="rev-7",
            trust_remote_code=True,
            force_redownload=True,
            low_cpu_mem_usage=True,
        )

    assert result == mock_model
    mock_auto_model.from_pretrained.assert_called_once_with(
        "org/model",
        revision="rev-7",
        trust_remote_code=True,
        local_files_only=False,
        force_download=True,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    mock_model.to.assert_called_once_with("cpu")


def test_load_transformers_model_fallback_keeps_caller_options() -> None:
    mock_model = _HubModelMock()
    mock_auto_model = _AutoModelMock()
    mock_auto_model.from_pretrained.side_effect = [OSError("offline miss"), mock_model]

    with _mock_transformers(mock_auto_model):
        result = load_transformers_model(
            "org/model",
            "AutoModel",
            revision="rev-3",
            trust_remote_code=True,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )

    assert result == mock_model
    assert [call.kwargs for call in mock_auto_model.from_pretrained.call_args_list] == [
        {
            "revision": "rev-3",
            "trust_remote_code": True,
            "local_files_only": True,
            "force_download": False,
            "dtype": torch.bfloat16,
            "low_cpu_mem_usage": True,
        },
        {
            "revision": "rev-3",
            "trust_remote_code": True,
            "local_files_only": False,
            "force_download": False,
            "dtype": torch.bfloat16,
            "low_cpu_mem_usage": True,
        },
    ]


class _FakeHubDownload:
    """``hf_hub_download`` serving a repo from a directory; a missing file is a 404."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.repo_ids: list[str] = []

    def __call__(self, repo_id: str, filename: str) -> str:
        self.repo_ids.append(repo_id)
        path = self.root / filename
        if not path.exists():
            url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
            raise errors.RemoteEntryNotFoundError(
                f"{filename} is not in {repo_id}.",
                response=httpx.Response(404, request=httpx.Request("GET", url)),
            )
        return str(path)


def _hub_snapshot(
    directory: Path,
    config: object,
    weights: dict[str, torch.Tensor] | None = None,
) -> Path:
    """Write a snapshot directory as ``snapshot_download`` leaves one."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    save_file(weights or {"w": torch.zeros(2)}, str(directory / "model.safetensors"))
    return directory


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
