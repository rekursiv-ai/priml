"""Checkpoint files resolve, verify their digests, and state their identity."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar, Final

import hashlib
import io
import os
import pickle
import threading

from safetensors.torch import save_file
from treekle.types import ReadError

import pytest
import torch

from priml.model.ae.checkpoint import (
    CheckpointFile,
    CheckpointWeights,
    HubFile,
    LocalFile,
    UrlFile,
    hub_or_local,
    read_json,
    read_shards,
    read_state,
    sha256_file,
)
from priml.model.linear import Linear


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from urllib import request

    from configgle import Makeable


_REVISION: Final = "0123456789abcdef0123456789abcdef01234567"


def _file(tmp_path: Path, payload: bytes = b"weights") -> tuple[Path, str]:
    path = tmp_path / "weights.pt"
    path.write_bytes(payload)
    return path, hashlib.sha256(payload).hexdigest()


def test_every_source_satisfies_the_protocol(tmp_path: Path) -> None:
    path, digest = _file(tmp_path)
    assert isinstance(LocalFile.Config(path=path).make(), CheckpointFile)
    assert isinstance(
        UrlFile.Config(url="https://example.com/a.pt", sha256=digest).make(),
        CheckpointFile,
    )
    assert isinstance(
        HubFile.Config(repo_id="o/r", filename="f", revision=_REVISION).make(),
        CheckpointFile,
    )


def test_local_file_verifies_its_digest(tmp_path: Path) -> None:
    path, digest = _file(tmp_path)
    assert LocalFile.Config(path=path, sha256=digest).make().path() == path
    with pytest.raises(RuntimeError, match="hashes to"):
        LocalFile.Config(path=path, sha256="0" * 64).make().path()


def test_local_file_identity_is_its_digest(tmp_path: Path) -> None:
    path, digest = _file(tmp_path)
    assert LocalFile.Config(path=path).make().identity() == {"sha256": digest}


def test_a_missing_local_file_is_named(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        LocalFile.Config(path=tmp_path / "absent.pt").make().path()


def test_local_file_needs_a_path() -> None:
    with pytest.raises(ValueError, match="needs a path"):
        LocalFile.Config().make()


def test_hub_file_needs_a_repository_and_a_file() -> None:
    with pytest.raises(ValueError, match="repo_id and filename"):
        HubFile.Config(repo_id="o/r", revision=_REVISION).make()


def test_url_file_identity_is_its_url_and_digest() -> None:
    assert UrlFile.Config(
        url="https://example.com/a.pt",
        sha256="0" * 64,
    ).make().identity() == {"url": "https://example.com/a.pt", "sha256": "0" * 64}


def test_hub_file_identity_preserves_the_complete_receipt() -> None:
    source = HubFile.Config()
    source.repo_id = "owner/autoencoder"
    source.filename = "encoder.safetensors"
    source.revision = _REVISION
    source.sha256 = "a" * 64

    assert source.make().identity() == {
        "repo_id": "owner/autoencoder",
        "filename": "encoder.safetensors",
        "revision": _REVISION,
        "sha256": "a" * 64,
    }


@pytest.mark.parametrize("revision", ["", "main", _REVISION[:12], _REVISION.upper()])
def test_hub_file_needs_a_pinned_revision(revision: str) -> None:
    """A branch or a short SHA can resolve to other bytes later."""
    with pytest.raises(ValueError, match="pinned revision"):
        HubFile.Config(repo_id="o/r", filename="f", revision=revision).make()


def _hub(digest: str) -> HubFile.Config:
    return HubFile.Config(
        repo_id="o/r",
        filename="f",
        revision=_REVISION,
        sha256=digest,
    )


def _url(digest: str) -> UrlFile.Config:
    return UrlFile.Config(url="https://example.com/a.pt", sha256=digest)


def _local(digest: str) -> LocalFile.Config:
    return LocalFile.Config(path="weights.pt", sha256=digest)


@pytest.mark.parametrize("digest", ["A" * 64, "../../escape", "0" * 63])
@pytest.mark.parametrize(
    ("source", "name"),
    [(_hub, "HubFile"), (_url, "UrlFile"), (_local, "LocalFile")],
    ids=["hub", "url", "local"],
)
def test_sources_refuse_a_malformed_digest(
    source: Callable[[str], Makeable[CheckpointFile]],
    name: str,
    digest: str,
) -> None:
    """Refused at construction, before a full hash or a cache path uses it."""
    with pytest.raises(ValueError, match=rf"^{name}\b.*64 lowercase hex digits"):
        source(digest).make()


def test_hub_file_downloads_the_pinned_revision_and_verifies_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, digest = _file(tmp_path)
    calls: list[dict[str, str]] = []

    def download(**kwargs: str) -> str:
        calls.append(kwargs)
        return str(path)

    # The module's lazy proxy is replaced whole: patching the real package would
    # import it, ~100 ms this test does not need.
    monkeypatch.setattr(
        "priml.model.ae.checkpoint.huggingface_hub",
        SimpleNamespace(hf_hub_download=download),
    )
    source = HubFile.Config(
        repo_id="o/r",
        filename="f",
        revision=_REVISION,
        sha256=digest,
    )
    assert source.make().path() == path
    assert calls == [{"repo_id": "o/r", "filename": "f", "revision": _REVISION}]
    assert source.make().identity()["revision"] == _REVISION
    source.sha256 = "0" * 64
    with pytest.raises(RuntimeError, match="hashes to"):
        source.make().path()


def test_url_file_needs_https_and_a_digest() -> None:
    with pytest.raises(ValueError, match="https"):
        UrlFile.Config(url="http://example.com/a.pt", sha256="0" * 64).make()
    with pytest.raises(ValueError, match="sha256"):
        UrlFile.Config(url="https://example.com/a.pt").make()


def test_url_file_reuses_a_cached_copy_keyed_by_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cached file with the right digest is returned without any download."""
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "cache"))
    payload = b"statistics"
    digest = hashlib.sha256(payload).hexdigest()
    cached = tmp_path / "cache" / "url" / digest / "stats.pt"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(payload)

    def refuse(*args: object) -> object:
        raise AssertionError(f"downloaded {args}")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    source = UrlFile.Config(url="https://example.com/x/stats.pt", sha256=digest)
    assert source.make().path() == cached


def test_url_file_names_its_copy_by_the_url_path_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A query string can carry a token or outrun the file-name limit."""
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "cache"))
    payload = b"statistics"
    digest = hashlib.sha256(payload).hexdigest()
    cached = tmp_path / "cache" / "url" / digest / "stats.pt"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(payload)
    url = f"https://example.com/x/stats.pt?token={'t' * 300}"
    assert UrlFile.Config(url=url, sha256=digest).make().path() == cached


@pytest.mark.parametrize("tail", ["", "/x/", "/x/.", "/x/.."])
def test_url_file_refuses_a_url_naming_no_file(tail: str) -> None:
    with pytest.raises(ValueError, match="naming a file"):
        UrlFile.Config(url=f"https://example.com{tail}", sha256="0" * 64).make()


def test_url_file_downloads_once_and_refuses_the_wrong_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "cache"))
    payload = b"statistics"
    digest = hashlib.sha256(payload).hexdigest()
    urls: list[str] = []

    def serve(http_request: request.Request) -> _Response:
        urls.append(http_request.full_url)
        return _Response(payload)

    monkeypatch.setattr("urllib.request.urlopen", serve)
    source = UrlFile.Config(url="https://example.com/x/stats.pt", sha256=digest)
    path = source.make().path()
    assert path.read_bytes() == payload
    assert source.make().path() == path
    assert urls == ["https://example.com/x/stats.pt"]
    wrong = UrlFile.Config(url="https://example.com/y/stats.pt", sha256="0" * 64)
    with pytest.raises(RuntimeError, match="unsatisfied"):
        wrong.make().path()


class _Response(io.BytesIO):
    """The part of ``HTTPResponse`` a whole, unranged download reads."""

    status = 200
    headers: ClassVar[dict[str, str]] = {}


def test_shards_are_verified_side_by_side_and_read_as_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shards: list[Makeable[CheckpointFile]] = []
    for number in range(2):
        path = tmp_path / f"{number}.safetensors"
        state = {
            f"a.{number}": number * torch.ones(2),
            "a.both": number * torch.ones(3),
        }
        save_file({**state, "b": torch.ones(2)}, path)
        shards.append(LocalFile.Config(path=path, sha256=sha256_file(path)))
    # Breaks unless two files are hashed at once.
    both = threading.Barrier(2, timeout=5)

    def waiting_sha256(path: Path) -> str:
        both.wait()
        return sha256_file(path)

    monkeypatch.setattr("priml.model.ae.checkpoint.sha256_file", waiting_sha256)

    state = read_shards(shards, prefixes=("a.",))

    assert {name: x.tolist() for name, x in state.items()} == {
        "a.0": [0, 0],
        "a.1": [1, 1],
        "a.both": [1, 1, 1],
    }


@pytest.mark.parametrize(
    ("payload", "later_ns"),
    [(b"longer weights", 0), (b"WEIGHTS", 1_000_000_000)],
    ids=["size", "mtime"],
)
def test_a_verified_file_is_hashed_once_until_it_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: bytes,
    later_ns: int,
) -> None:
    """Both halves of an autoencoder verify one weights file."""
    path, digest = _file(tmp_path)
    written_ns = path.stat().st_mtime_ns
    hashed: list[Path] = []

    def counting_sha256(target: Path) -> str:
        hashed.append(target)
        return sha256_file(target)

    monkeypatch.setattr("priml.model.ae.checkpoint.sha256_file", counting_sha256)
    source = LocalFile.Config(path=path, sha256=digest)
    for _ in range(2):
        source.make().path()
    assert len(hashed) == 1
    path.write_bytes(payload)
    os.utime(path, ns=(written_ns, written_ns + later_ns))
    with pytest.raises(RuntimeError, match="hashes to"):
        source.make().path()
    assert len(hashed) == 2


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    path, digest = _file(tmp_path, payload=b"x" * 100_000)
    assert sha256_file(path) == digest


def _state() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "encoder.weight": torch.randn(2, 3, generator=generator),
        "decoder.weight": torch.randn(3, 4, generator=generator),
        "quant.bias": torch.randn(4, generator=generator),
    }


@pytest.mark.parametrize("suffix", [".safetensors", ".pt"])
def test_read_state_keeps_only_the_prefixed_tensors(
    tmp_path: Path,
    suffix: str,
) -> None:
    state = _state()
    path = tmp_path / f"weights{suffix}"
    if suffix == ".safetensors":
        save_file(state, str(path))
    else:
        torch.save(state, path)
    kept = read_state(path, prefixes=("encoder.", "quant."))
    assert kept.keys() == {"encoder.weight", "quant.bias"}
    assert all(torch.equal(kept[name], state[name]) for name in kept)
    assert read_state(path).keys() == state.keys()


def test_read_state_places_every_tensor_on_the_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file saved from CUDA tensors reads on a host without a GPU."""
    path = tmp_path / "weights.pt"

    def cuda_tag(storage: object) -> str:
        del storage
        return "cuda:0"

    with monkeypatch.context() as patched:
        patched.setattr(torch.serialization, "location_tag", cuda_tag)
        torch.save(_state(), path)
    for name, tensor in read_state(path).items():
        assert tensor.device.type == "cpu"
        assert torch.equal(tensor, _state()[name])


def test_read_state_refuses_arbitrary_pickles(tmp_path: Path) -> None:
    path = tmp_path / "weights.pt"
    torch.save({"weight": _Opaque()}, path)
    with pytest.raises(pickle.UnpicklingError, match=r"^Weights only load failed"):
        read_state(path)


def test_hub_or_local_names_a_hub_file_when_no_directory_exists(tmp_path: Path) -> None:
    local = hub_or_local(tmp_path, "config.json", revision="0" * 40)
    assert local == LocalFile.Config(path=tmp_path / "config.json")
    hub = hub_or_local("owner/name", "config.json", revision="0" * 40)
    assert hub == HubFile.Config(
        repo_id="owner/name",
        filename="config.json",
        revision="0" * 40,
    )


def test_read_json_parses_the_object_a_source_names(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"hidden": 8, "name": "ae"}')
    assert read_json(LocalFile.Config(path=path)) == {"hidden": 8, "name": "ae"}
    path.write_text("[8]")
    with pytest.raises(ReadError):
        read_json(LocalFile.Config(path=path))


def _weights_config(
    tmp_path: Path,
    payload: object,
    *,
    state_path: tuple[str, ...] = (),
) -> CheckpointWeights.Config:
    path = tmp_path / "parent.pt"
    torch.save(payload, path)
    config = CheckpointWeights.Config()
    config.model = Linear.Config(3, 2)
    config.source = LocalFile.Config(path=path, sha256=sha256_file(path))
    config.state_path = state_path
    return config


@pytest.mark.parametrize("nested", [False, True])
def test_checkpoint_weights_replace_the_built_initialization(
    tmp_path: Path,
    *,
    nested: bool,
) -> None:
    parent = Linear.Config(3, 2).make().state_dict()
    config = (
        _weights_config(
            tmp_path,
            {"step": {"model": parent}},
            state_path=("step", "model"),
        )
        if nested
        else _weights_config(tmp_path, parent)
    )

    model = config.make()

    state = model.state_dict()
    assert state.keys() == parent.keys()
    assert all(torch.equal(state[name], parent[name]) for name in parent)


def test_checkpoint_weights_reject_a_partial_state(tmp_path: Path) -> None:
    parent = Linear.Config(3, 2).make().state_dict()
    parent.popitem()
    with pytest.raises(RuntimeError, match="Missing key"):
        _weights_config(tmp_path, parent).make()


class _Opaque:
    """An arbitrary pickled object; a weights-only load must refuse it."""


def test_checkpoint_weights_refuse_arbitrary_pickles(tmp_path: Path) -> None:
    with pytest.raises(pickle.UnpicklingError, match=r"^Weights only load failed"):
        _weights_config(tmp_path, {"weight": _Opaque()}).make()


def test_checkpoint_weights_reject_meta_construction(tmp_path: Path) -> None:
    config = _weights_config(tmp_path, Linear.Config(3, 2).make().state_dict())
    message = (
        r"^CheckpointWeights cannot load into meta tensors; build the model eagerly\.$"
    )
    with torch.device("meta"), pytest.raises(ValueError, match=message):
        config.make()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
