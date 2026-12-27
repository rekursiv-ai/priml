"""Tests for the TMax data preparation CLI."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import NoReturn, cast
from urllib import request

import hashlib
import json
import subprocess
import tarfile
import tempfile

from treekle import json_loads

import pyarrow as pa
import pytest

from priml.baselines.tmax.scripts import prepare_data, upstream


# The suite runs on the repository's 3.12 floor as well as on 3.14, and only 3.14 can
# WRITE zstd through tarfile. Compressing a plain tar with pyarrow keeps the fixture
# available on both.
def _write_zstd_tar(archive: Path, members: dict[str, str]) -> None:
    """Write a zstd-compressed tar without tarfile's 3.14-only ``w:zst`` mode."""
    with tempfile.TemporaryDirectory() as scratch:
        plain = Path(scratch) / "plain.tar"
        with tarfile.open(plain, "w:") as tar:
            for name, content in members.items():
                member = Path(scratch) / Path(name).name
                member.write_text(content, encoding="utf-8")
                tar.add(member, arcname=name)
        with pa.CompressedOutputStream(pa.OSFile(str(archive), "wb"), "zstd") as sink:
            sink.write(plain.read_bytes())


def _must_not_call(*args: object, **kwargs: object) -> NoReturn:
    del args, kwargs
    pytest.fail("must not be called")


def test_defaults_are_the_paths_exp000_uses(tmp_path: Path) -> None:
    """The preparer and exp000 resolve these paths independently.

    A divergence would let a successful preparation be followed by a run that
    cannot find what it needs.
    """
    assert prepare_data.default_directories() == (
        Path("/opt/scratch/models/Qwen3.5-4B"),
        Path("/opt/scratch/datasets/tmax/rollouts/published"),
    )
    assert prepare_data.default_directories(tmp_path) == (
        tmp_path / "models/Qwen3.5-4B",
        tmp_path / "datasets/tmax/rollouts/published",
    )


def test_main_stages_the_requested_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing assets are verified first; the manifest is written last."""
    checkpoint = tmp_path / "checkpoints"
    rollouts = tmp_path / "rollouts"
    dataset = tmp_path / "dataset"
    upstream_dir = tmp_path / "upstream"
    manifest = tmp_path / "manifest.json"
    calls = _run_main(
        monkeypatch,
        f"--checkpoint-dir={checkpoint}",
        f"--rollouts-dir={rollouts}",
        f"--dataset-dir={dataset}",
        f"--upstream-dir={upstream_dir}",
        f"--manifest-path={manifest}",
    )
    assert calls == [
        ("verify", manifest, checkpoint, rollouts, dataset),
        ("checkpoint", checkpoint),
        ("rollouts", rollouts),
        ("dataset", dataset),
        ("upstream", upstream_dir),
        ("manifest", checkpoint, rollouts, dataset, upstream_dir, manifest),
    ]


def test_main_accepts_a_first_run_with_the_real_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _run_main(monkeypatch, f"--base-dir={tmp_path}", stub_verification=False)
    assert [stage for stage, *_ in calls] == [
        "checkpoint",
        "rollouts",
        "dataset",
        "upstream",
        "manifest",
    ]


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    *flags: str,
    stub_verification: bool = True,
) -> list[tuple[object, ...]]:
    """Run the CLI with its stages stubbed; return the stages in call order."""
    calls: list[tuple[object, ...]] = []

    def record(stage: str, *paths: Path, **named: Path | None) -> Path:
        calls.append((stage, *paths, *named.values()))
        return Path("/manifest.json")

    for stage in ("checkpoint", "rollouts", "dataset", "upstream"):
        monkeypatch.setattr(prepare_data, f"_stage_{stage}", partial(record, stage))
    if stub_verification:
        monkeypatch.setattr(
            prepare_data,
            "_verify_staged_assets",
            partial(record, "verify"),
        )
    monkeypatch.setattr(prepare_data, "_write_manifest", partial(record, "manifest"))
    monkeypatch.setattr("sys.argv", ["prepare_data", *flags])
    assert prepare_data.main() == 0
    return calls


@pytest.mark.parametrize("rebased", [False, True])
def test_main_falls_back_to_the_default_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    rebased: bool,
) -> None:
    """Every omitted path is exp000's own, beneath the chosen base directory."""
    base = tmp_path if rebased else Path("/opt/scratch")
    calls = _run_main(monkeypatch, *([f"--base-dir={base}"] if rebased else []))
    checkpoint = base / "models/Qwen3.5-4B"
    rollouts = base / "datasets/tmax/rollouts/published"
    dataset = base / "datasets/tmax/tmax-15k-open-instruct"
    upstream_dir = base / "datasets/tmax/upstream/tmax"
    manifest = rollouts / prepare_data.MANIFEST_NAME
    assert calls == [
        ("verify", manifest, checkpoint, rollouts, dataset),
        ("checkpoint", checkpoint),
        ("rollouts", rollouts),
        ("dataset", dataset),
        ("upstream", upstream_dir),
        ("manifest", checkpoint, rollouts, dataset, upstream_dir, None),
    ]


def test_a_staged_checkpoint_is_left_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Idempotence: a second run must not re-download 8 GB."""

    def fail(*_args: object, **_kwargs: object) -> None:
        message = "a staged checkpoint must not be re-fetched"
        raise AssertionError(message)

    monkeypatch.setattr(prepare_data, "list_repo_files", fail)
    (tmp_path / "config.json").write_text("{}")
    prepare_data._stage_checkpoint(tmp_path)


def test_the_checkpoint_is_fetched_at_the_pinned_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every repo file is fetched, all at one revision."""
    fetched: list[tuple[str, str]] = []

    def repo_files(repo: str, *, revision: str) -> list[str]:
        assert repo == prepare_data.CHECKPOINT_REPO
        assert revision == prepare_data.CHECKPOINT_REVISION
        return ["config.json", "model.safetensors"]

    def download(*, repo_id: str, filename: str, revision: str, local_dir: Path) -> str:
        assert repo_id == prepare_data.CHECKPOINT_REPO
        fetched.append((filename, revision))
        return str(Path(local_dir) / filename)

    monkeypatch.setattr(prepare_data, "list_repo_files", repo_files)
    monkeypatch.setattr(prepare_data, "hf_hub_download", download)
    prepare_data._stage_checkpoint(tmp_path)
    assert fetched == [
        ("config.json", prepare_data.CHECKPOINT_REVISION),
        ("model.safetensors", prepare_data.CHECKPOINT_REVISION),
    ]


def test_a_staged_shard_is_left_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not download an already-staged shard again."""

    def fail(*_args: object, **_kwargs: object) -> None:
        message = "a staged shard must not be re-downloaded"
        raise AssertionError(message)

    monkeypatch.setattr(prepare_data, "_download", fail)
    (tmp_path / prepare_data.SHARD_NAME).write_text("")
    prepare_data._stage_rollouts(tmp_path)


@pytest.mark.parametrize("missing", ["parquet", "archive", "both"])
def test_the_dataset_is_fetched_at_its_pinned_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing: str,
) -> None:
    """Fetch the parquet and task archive whenever either is missing."""
    if missing == "archive":
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "train-00000-of-00001.parquet").write_bytes(b"rows")
    if missing == "parquet":
        (tmp_path / "task-data.tar.gz").write_bytes(b"tasks")
    fetched: list[tuple[str, str, Path]] = []
    extracted: list[tuple[Path, Path]] = []

    def repo_files(repo: str, *, revision: str, repo_type: str) -> list[str]:
        assert repo == prepare_data.DATASET_REPO
        assert revision == prepare_data.DATASET_REVISION
        assert repo_type == "dataset"
        return ["data/train-00000-of-00001.parquet", "task-data.tar.gz"]

    def download(
        *,
        repo_id: str,
        filename: str,
        revision: str,
        repo_type: str,
        local_dir: Path,
    ) -> str:
        assert repo_type == "dataset"
        fetched.append((repo_id, revision, Path(filename)))
        return str(local_dir / filename)

    monkeypatch.setattr(prepare_data, "list_repo_files", repo_files)
    monkeypatch.setattr(prepare_data, "hf_hub_download", download)

    def extract(archive: Path, target: Path) -> None:
        extracted.append((archive, target))

    monkeypatch.setattr(prepare_data, "_extract_task_data", extract)
    prepare_data._stage_dataset(tmp_path)

    assert fetched == [
        (
            prepare_data.DATASET_REPO,
            prepare_data.DATASET_REVISION,
            Path("data/train-00000-of-00001.parquet"),
        ),
        (
            prepare_data.DATASET_REPO,
            prepare_data.DATASET_REVISION,
            Path("task-data.tar.gz"),
        ),
    ]
    assert extracted == [
        (tmp_path / "task-data.tar.gz", tmp_path / prepare_data.TASK_DATA_DIRNAME),
    ]


def test_downloaded_task_data_is_extracted_without_refetching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train-00000-of-00001.parquet").write_bytes(b"rows")
    (tmp_path / "instruction.md").write_text("fix it", encoding="utf-8")
    with tarfile.open(tmp_path / "task-data.tar.gz", "w:gz") as tar:
        tar.add(tmp_path / "instruction.md", arcname="task-1/instruction.md")
    monkeypatch.setattr(prepare_data, "list_repo_files", _must_not_call)
    prepare_data._stage_dataset(tmp_path)
    tasks = tmp_path / prepare_data.TASK_DATA_DIRNAME
    assert (tasks / "task-1" / "instruction.md").read_text() == "fix it"


def test_task_data_is_extracted_to_upstreams_layout(tmp_path: Path) -> None:
    """Extract task data into the layout expected by upstream."""
    archive = tmp_path / "task-data.tar.gz"
    source = tmp_path / "task"
    source.mkdir()
    (source / "instruction.md").write_text("fix it", encoding="utf-8")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname="task-1")

    target = tmp_path / prepare_data.TASK_DATA_DIRNAME
    prepare_data._extract_task_data(archive, target)

    assert (target / "task-1" / "instruction.md").read_text() == "fix it"
    assert not target.with_name(target.name + ".partial").exists()


def test_a_pinned_upstream_checkout_is_left_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A verified checkout must not be cloned again."""

    def verified(directory: Path) -> Path:
        return directory

    monkeypatch.setattr(upstream, "verify_checkout", verified)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a staged checkout must not be cloned")

    monkeypatch.setattr(subprocess, "run", fail)
    with caplog.at_level("INFO", logger=prepare_data.logger.name):
        prepare_data._stage_upstream(tmp_path)
    assert caplog.messages == [f"upstream: already staged at {tmp_path}"]


def test_an_upstream_checkout_at_the_wrong_commit_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A different checkout must not be silently replaced."""

    def wrong_commit(directory: Path) -> Path:
        del directory
        raise ValueError("wrong TMax commit")

    monkeypatch.setattr(upstream, "verify_checkout", wrong_commit)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a wrong checkout must not be cloned over")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(ValueError, match="wrong TMax commit"):
        prepare_data._stage_upstream(tmp_path)


def test_the_pinned_archive_is_verified_then_staged(tmp_path: Path) -> None:
    """The happy path: a cached archive, its sha256 checked, the shard extracted."""
    directory = tmp_path / "rollouts"
    archive = prepare_data._archive_path(directory)
    archive.parent.mkdir()
    _write_zstd_tar(archive, {"rollouts/rollouts_part000.jsonl": '{"prompt": "ls"}\n'})
    prepare_data._stage_rollouts(
        directory,
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
    )
    staged = directory / prepare_data.SHARD_NAME
    assert staged.read_text() == '{"prompt": "ls"}\n'


def test_rollout_archive_cache_stays_under_the_asset_root(tmp_path: Path) -> None:
    rollouts = tmp_path / "datasets/tmax/rollouts/published"
    assert prepare_data._archive_path(rollouts) == (
        tmp_path / "datasets/tmax/rollouts/cache/tmax_rollouts_part000.tar.zst"
    )


def test_an_archive_that_fails_its_pin_is_refused(tmp_path: Path) -> None:
    """The sha256 pin is what makes this a reproduction, not a lookalike."""
    archive = tmp_path / "rollouts.tar.zst"
    archive.write_bytes(b"not the pinned archive")
    with pytest.raises(ValueError, match="is not the pinned archive"):
        prepare_data._verify_sha256(archive, sha256=prepare_data.ARCHIVE_SHA256)


def test_archive_download_never_publishes_an_interrupted_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep interrupted downloads in a partial file."""
    target = tmp_path / "rollouts.tar.zst"
    partial = target.with_suffix(target.suffix + ".partial")
    complete = b"complete pinned archive"
    sha256 = hashlib.sha256(complete).hexdigest()

    def interrupt(url: str, destination: Path) -> None:
        del url
        destination.write_bytes(b"incomplete")
        raise OSError("network interrupted")

    monkeypatch.setattr(request, "urlretrieve", interrupt)
    with pytest.raises(OSError, match="network interrupted"):
        prepare_data._download(prepare_data.ARCHIVE_URL, target, sha256=sha256)
    assert not target.exists()
    assert partial.read_bytes() == b"incomplete"

    def finish(url: str, destination: Path) -> None:
        del url
        destination.write_bytes(complete)

    monkeypatch.setattr(request, "urlretrieve", finish)
    prepare_data._download(prepare_data.ARCHIVE_URL, target, sha256=sha256)
    assert target.read_bytes() == complete
    assert not partial.exists()


def test_the_shard_is_extracted_from_the_archive(tmp_path: Path) -> None:
    archive = tmp_path / "rollouts.tar.zst"
    _write_zstd_tar(archive, {"rollouts/rollouts_part000.jsonl": '{"prompt": "ls"}\n'})
    target = tmp_path / prepare_data.SHARD_NAME
    prepare_data._extract_shard(archive, target)
    assert target.read_text() == '{"prompt": "ls"}\n'
    # The partial file is renamed over the target, never left behind.
    assert not target.with_suffix(".jsonl.partial").exists()


def test_a_gzip_archive_is_refused(tmp_path: Path) -> None:
    """Reject gzip archives because the rollout extractor expects zstd."""
    archive = tmp_path / "rollouts.tar.gz"
    member = tmp_path / "rollouts_part000.jsonl"
    member.write_text('{"prompt": "ls"}\n')
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(member, arcname="rollouts/rollouts_part000.jsonl")

    with pytest.raises(tarfile.ReadError):
        prepare_data._extract_shard(archive, tmp_path / prepare_data.SHARD_NAME)


def test_an_archive_without_exactly_one_shard_is_refused(tmp_path: Path) -> None:
    """Two shards would silently stage the wrong one."""
    archive = tmp_path / "rollouts.tar.zst"
    _write_zstd_tar(archive, {"a.jsonl": "", "b.jsonl": ""})
    with pytest.raises(ValueError, match="Expected one JSONL shard, found 2"):
        prepare_data._extract_shard(archive, tmp_path / prepare_data.SHARD_NAME)


def test_manifest_records_all_staged_files_and_source_pins(tmp_path: Path) -> None:
    """Record the experiment, source pins, and staged file digests."""
    checkpoint = tmp_path / "checkpoint"
    rollouts = tmp_path / "rollouts"
    checkpoint.mkdir()
    rollouts.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "weights").mkdir()
    (checkpoint / "weights" / "model.safetensors").write_bytes(b"weights")
    (rollouts / prepare_data.SHARD_NAME).write_text("{}\n")

    first = prepare_data._write_manifest(checkpoint, rollouts).read_bytes()
    manifest = prepare_data._write_manifest(checkpoint, rollouts)
    assert manifest == rollouts / prepare_data.MANIFEST_NAME
    assert manifest.read_bytes() == first
    payload = json_loads(manifest.read_text(encoding="utf-8"), dict[str, object])
    dataset = cast(dict[str, object], payload["dataset"])

    assert payload["experiment"] == "exp000"
    assert payload["upstream_tmax_commit"] == "6d3d606"
    assert dataset["revision"] == prepare_data.DATASET_REVISION
    assert payload["files"] == {
        "checkpoint/config.json": hashlib.sha256(
            (checkpoint / "config.json").read_bytes(),
        ).hexdigest(),
        "checkpoint/weights/model.safetensors": hashlib.sha256(b"weights").hexdigest(),
        f"rollouts/{prepare_data.SHARD_NAME}": hashlib.sha256(
            (rollouts / prepare_data.SHARD_NAME).read_bytes(),
        ).hexdigest(),
    }


def test_manifest_records_the_upstream_pin_without_hashing_it(tmp_path: Path) -> None:
    """Pin the upstream checkout by commit instead of hashing its files."""
    checkpoint = tmp_path / "checkpoint"
    rollouts = tmp_path / "rollouts"
    checkpoint.mkdir()
    rollouts.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (rollouts / prepare_data.SHARD_NAME).write_text("{}\n")
    upstream_dir = tmp_path / "upstream"

    manifest = prepare_data._write_manifest(
        checkpoint,
        rollouts,
        upstream_dir=upstream_dir,
    )
    payload = json_loads(manifest.read_text(), dict[str, object])

    assert payload["upstream"] == {
        "repo": upstream.UPSTREAM_REPO,
        "commit": upstream.UPSTREAM_COMMIT,
        "path": str(upstream_dir),
    }
    files = cast(dict[str, str], payload["files"])
    assert not any(name.startswith("upstream/") for name in files)


def test_a_manifest_beside_its_assets_still_verifies(tmp_path: Path) -> None:
    checkpoint, rollouts = tmp_path / "checkpoint", tmp_path / "rollouts"
    checkpoint.mkdir()
    rollouts.mkdir()
    (rollouts / prepare_data.SHARD_NAME).write_text("{}\n")
    manifest = prepare_data._write_manifest(checkpoint, rollouts)
    assert manifest.parent == rollouts
    prepare_data._verify_staged_assets(
        manifest,
        checkpoint,
        rollouts,
        tmp_path / "dataset",
    )


def test_a_staged_asset_that_drifted_from_its_manifest_is_refused(
    tmp_path: Path,
) -> None:
    """Existence is not identity: the manifest is a pin, not a log.

    Marker-file acceptance would take a half-written or hand-modified staging
    as the pinned revision; re-hashing every recorded file is what makes a
    re-run refuse a changed asset instead of silently training on it.
    """
    checkpoint = tmp_path / "checkpoint"
    rollouts = tmp_path / "rollouts"
    dataset = tmp_path / "dataset"
    for directory in (checkpoint, rollouts, dataset):
        directory.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (rollouts / prepare_data.SHARD_NAME).write_text("{}\n")
    (dataset / "task-data.tar.gz").write_bytes(b"tasks")
    manifest = prepare_data._write_manifest(
        checkpoint,
        rollouts,
        dataset_dir=dataset,
        path=tmp_path / "manifests" / "tmax" / prepare_data.MANIFEST_NAME,
    )

    prepare_data._verify_staged_assets(manifest, checkpoint, rollouts, dataset)

    (rollouts / prepare_data.SHARD_NAME).write_text("tampered\n")
    with pytest.raises(ValueError, match="Staged rollouts assets no longer match"):
        prepare_data._verify_staged_assets(manifest, checkpoint, rollouts, dataset)
    (checkpoint / "config.json").unlink()
    with pytest.raises(ValueError, match="Staged checkpoint assets no longer match"):
        prepare_data._verify_staged_assets(manifest, checkpoint, rollouts, dataset)


def test_verification_passes_silently_without_a_manifest(tmp_path: Path) -> None:
    """A first run has no manifest to verify against; staging writes one."""
    prepare_data._verify_staged_assets(
        tmp_path / prepare_data.MANIFEST_NAME,
        tmp_path / "checkpoint",
        tmp_path / "rollouts",
        tmp_path / "dataset",
    )


@pytest.mark.parametrize("label", ["checkpoint", "rollouts", "dataset"])
def test_verification_refuses_existing_assets_without_a_manifest(
    tmp_path: Path,
    label: str,
) -> None:
    """Reject existing assets that have no manifest."""
    checkpoint = tmp_path / "checkpoint"
    (tmp_path / label).mkdir()
    (tmp_path / label / "config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match=rf"without a prior manifest: .*{label}"):
        prepare_data._verify_staged_assets(
            tmp_path / prepare_data.MANIFEST_NAME,
            checkpoint,
            tmp_path / "rollouts",
            tmp_path / "dataset",
        )


def test_verification_refuses_a_manifest_with_different_source_pins(
    tmp_path: Path,
) -> None:
    """Reject a manifest with different source pins."""
    checkpoint = tmp_path / "checkpoint"
    rollouts = tmp_path / "rollouts"
    dataset = tmp_path / "dataset"
    for directory in (checkpoint, rollouts, dataset):
        directory.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (rollouts / prepare_data.SHARD_NAME).write_text("{}\n", encoding="utf-8")
    manifest = prepare_data._write_manifest(
        checkpoint,
        rollouts,
        dataset_dir=dataset,
        path=tmp_path / prepare_data.MANIFEST_NAME,
    )
    payload = json_loads(manifest.read_text(encoding="utf-8"), dict[str, object])
    dataset_payload = cast("dict[str, object]", payload["dataset"])
    dataset_payload["revision"] = "different"
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=r"different source pins: \['dataset"):
        prepare_data._verify_staged_assets(manifest, checkpoint, rollouts, dataset)


def test_verification_refuses_an_unrecorded_extra_file(tmp_path: Path) -> None:
    """Reject staged files that the manifest did not record."""
    checkpoint = tmp_path / "checkpoint"
    rollouts = tmp_path / "rollouts"
    dataset = tmp_path / "dataset"
    for directory in (checkpoint, rollouts, dataset):
        directory.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (rollouts / prepare_data.SHARD_NAME).write_text("{}\n", encoding="utf-8")
    manifest = prepare_data._write_manifest(
        checkpoint,
        rollouts,
        dataset_dir=dataset,
        path=tmp_path / prepare_data.MANIFEST_NAME,
    )
    (checkpoint / "foreign.safetensors").write_bytes(b"wrong")

    with pytest.raises(ValueError, match="inventory"):
        prepare_data._verify_staged_assets(manifest, checkpoint, rollouts, dataset)


def test_a_manifest_that_cannot_be_read_is_refused(tmp_path: Path) -> None:
    """A corrupt manifest cannot verify anything, so it must not pass quietly."""
    manifest = tmp_path / prepare_data.MANIFEST_NAME
    manifest.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="could not be read"):
        prepare_data._verify_staged_assets(
            manifest,
            tmp_path / "checkpoint",
            tmp_path / "rollouts",
            tmp_path / "dataset",
        )


def test_a_manifest_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    """Only the object the writer records can be verified against."""
    manifest = tmp_path / prepare_data.MANIFEST_NAME
    manifest.write_text("[]", encoding="utf-8")
    with pytest.raises(TypeError, match="object"):
        prepare_data._verify_staged_assets(
            manifest,
            tmp_path / "checkpoint",
            tmp_path / "rollouts",
            tmp_path / "dataset",
        )


def _manifest(tmp_path: Path, payload: object) -> Path:
    path = tmp_path / prepare_data.MANIFEST_NAME
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _pinned_manifest(*, files: object) -> dict[str, object]:
    """Return a manifest whose source pins match, carrying ``files``."""
    return {
        "schema": 1,
        "experiment": "exp000",
        "upstream_tmax_commit": upstream.UPSTREAM_SHORT,
        "checkpoint": {
            "repo": prepare_data.CHECKPOINT_REPO,
            "revision": prepare_data.CHECKPOINT_REVISION,
        },
        "dataset": {
            "repo": prepare_data.DATASET_REPO,
            "revision": prepare_data.DATASET_REVISION,
        },
        "rollouts": {
            "archive_url": prepare_data.ARCHIVE_URL,
            "archive_sha256": prepare_data.ARCHIVE_SHA256,
            "shard_name": prepare_data.SHARD_NAME,
        },
        "files": files,
    }


@pytest.mark.parametrize(
    ("files", "match"),
    [
        (["not", "a", "map"], "records no file map"),
        ({"a": "short"}, "invalid file digest"),
    ],
)
def test_a_manifest_with_a_malformed_file_map_is_refused(
    tmp_path: Path,
    files: object,
    match: str,
) -> None:
    manifest = _manifest(tmp_path, _pinned_manifest(files=files))
    with pytest.raises(TypeError, match=match):
        prepare_data._verify_staged_assets(
            manifest,
            tmp_path / "checkpoint",
            tmp_path / "rollouts",
            tmp_path / "dataset",
        )


def test_a_manifest_without_files_vouches_for_none(tmp_path: Path) -> None:
    payload = _pinned_manifest(files={})
    del payload["files"]
    manifest = _manifest(tmp_path, payload)
    checkpoint = tmp_path / "checkpoint"
    directories = (checkpoint, tmp_path / "rollouts", tmp_path / "dataset")
    prepare_data._verify_staged_assets(manifest, *directories)
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint file inventory"):
        prepare_data._verify_staged_assets(manifest, *directories)


def test_a_manifest_that_cannot_be_opened_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _manifest(tmp_path, {})

    def unreadable(path: Path, **kwargs: object) -> str:
        del path, kwargs
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "read_text", unreadable)
    with pytest.raises(ValueError, match="could not be read: denied"):
        prepare_data._verify_staged_assets(
            manifest,
            tmp_path / "checkpoint",
            tmp_path / "rollouts",
            tmp_path / "dataset",
        )


@pytest.mark.parametrize("cached", [False, True])
def test_a_missing_or_corrupt_cached_archive_is_downloaded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cached: bool,
) -> None:
    directory = tmp_path / "datasets" / "rollouts" / "published"
    archive = prepare_data._archive_path(directory)
    if cached:
        directory.mkdir(parents=True)
        archive.parent.mkdir()
        archive.write_bytes(b"corrupt")
    good = tmp_path / "good.tar.zst"
    _write_zstd_tar(good, {"rollouts/part.jsonl": '{"prompt": "ls"}\n'})
    downloads: list[str] = []

    def retrieve(url: str, destination: Path) -> None:
        downloads.append(url)
        destination.write_bytes(good.read_bytes())

    monkeypatch.setattr(request, "urlretrieve", retrieve)
    prepare_data._stage_rollouts(
        directory,
        sha256=hashlib.sha256(good.read_bytes()).hexdigest(),
    )
    assert downloads == [prepare_data.ARCHIVE_URL]
    assert archive.read_bytes() == good.read_bytes()
    assert (directory / prepare_data.SHARD_NAME).is_file()


def test_a_fully_staged_dataset_is_left_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train-00000-of-00001.parquet").write_text(
        "",
        encoding="utf-8",
    )
    (tmp_path / "task-data.tar.gz").write_text("", encoding="utf-8")
    (tmp_path / prepare_data.TASK_DATA_DIRNAME).mkdir()
    monkeypatch.setattr(prepare_data, "list_repo_files", _must_not_call)
    prepare_data._stage_dataset(tmp_path)


def test_task_extraction_is_skipped_when_already_extracted(tmp_path: Path) -> None:
    target = tmp_path / "extracted"
    target.mkdir()
    prepare_data._extract_task_data(tmp_path / "absent.tar.gz", target)


def test_task_extraction_requires_the_archive(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="task archive is missing"):
        prepare_data._extract_task_data(tmp_path / "absent.tar.gz", tmp_path / "out")


def test_an_interrupted_task_extraction_is_refused(tmp_path: Path) -> None:
    archive = tmp_path / "tasks.tar.gz"
    archive.write_bytes(b"")
    (tmp_path / "out.partial").mkdir()
    with pytest.raises(ValueError, match="Incomplete task extraction"):
        prepare_data._extract_task_data(archive, tmp_path / "out")


def test_a_missing_upstream_checkout_is_cloned_at_the_pinned_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verifications: list[Path] = []

    def verify(directory: Path) -> Path:
        verifications.append(directory)
        if len(verifications) == 1:
            raise FileNotFoundError(directory)
        return directory

    commands: list[list[str]] = []

    def run(command: list[str], *, check: bool) -> None:
        assert check
        commands.append(command)

    monkeypatch.setattr(upstream, "verify_checkout", verify)
    monkeypatch.setattr(subprocess, "run", run)
    target = tmp_path / "upstream" / "tmax"
    prepare_data._stage_upstream(target)
    assert commands == [
        ["git", "clone", upstream.UPSTREAM_REPO, str(target)],
        ["git", "-C", str(target), "checkout", upstream.UPSTREAM_COMMIT],
    ]
    assert verifications == [target, target]


def test_a_verified_partial_download_is_published_without_refetching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "archive.tar.zst"
    partial = target.with_suffix(target.suffix + ".partial")
    partial.write_bytes(b"payload")
    monkeypatch.setattr(request, "urlretrieve", _must_not_call)
    prepare_data._download(
        "https://example.invalid/a",
        target,
        sha256=hashlib.sha256(b"payload").hexdigest(),
    )
    assert target.read_bytes() == b"payload"
    assert not partial.exists()


def test_an_archive_with_a_non_shard_member_still_stages_the_one_shard(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "a.tar.zst"
    _write_zstd_tar(
        archive,
        {"README.md": "docs", "rollouts/part.jsonl": '{"prompt": "ls"}\n'},
    )
    target = tmp_path / prepare_data.SHARD_NAME
    prepare_data._extract_shard(archive, target)
    assert target.read_text(encoding="utf-8") == '{"prompt": "ls"}\n'


def test_a_manifest_cannot_record_a_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Cannot manifest missing checkpoint"):
        prepare_data._write_manifest(tmp_path / "absent", tmp_path)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
