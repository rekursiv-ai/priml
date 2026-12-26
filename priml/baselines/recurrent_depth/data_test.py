from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist

from priml.baselines.recurrent_depth.data import (
    BatchStream,
    Huginn,
    RowStream,
    collate,
    shard_files,
)


if TYPE_CHECKING:
    from collections.abc import Iterable


LENGTH: Final = 5
"""Tokens per row: the input and label windows are one shorter."""

PAD: Final = 9
EOS: Final = 8


def write_shard(path: Path, rows: list[list[int]], *, group: int) -> None:
    """Write ``rows`` as a parquet file of ``input_ids``, ``group`` rows per row group."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))})
    pq.write_table(table, path, row_group_size=group)


def _rows(first: int, count: int) -> list[list[int]]:
    """``count`` distinct rows, row ``i`` holding ``first + i`` then four more."""
    return [[first + i, *range(4)] for i in range(count)]


def _files(root: Path) -> list[Path]:
    """Two files of five rows in groups of two, so each holds three groups."""
    names = [root / "b.parquet", root / "a.parquet"]
    for index, name in enumerate(names):
        write_shard(name, _rows(10 * index, 5), group=2)
    return names


def _expected(files: list[Path], seed: int) -> list[int]:
    """Their order: each group shuffled by one generator, served from its end."""
    rng = random.Random(seed)  # noqa: S311 -- The order under test.
    order: list[int] = []
    for path in files:
        table = pq.ParquetFile(path)
        for group in range(table.num_row_groups):
            column = table.read_row_group(group).column("input_ids").to_pylist()
            rows = [cast(list[int], row)[0] for row in column]
            rng.shuffle(rows)
            order += reversed(rows)
    return order


def _firsts(rows: Iterable[torch.Tensor]) -> list[int]:
    return [int(row[0]) for row in rows]


def test_shard_files_sorts_shuffles_and_strides_from_the_rank(tmp_path: Path) -> None:
    for name in ("c", "a", "d", "b", "e"):
        (tmp_path / f"{name}.parquet").touch()
    (tmp_path / "skip.txt").touch()
    names = sorted(str(p) for p in tmp_path.glob("*.parquet"))
    random.Random(3).shuffle(names)  # noqa: S311 -- The order under test.
    shuffled = [Path(n) for n in names]

    def files(rank: int, world: int, floor: int) -> list[Path]:
        return shard_files(
            tmp_path,
            prefix="",
            seed=3,
            rank=rank,
            world=world,
            stride_floor=floor,
        )

    assert files(0, 1, 0) == shuffled
    assert files(1, 2, 0) == shuffled[1::2]
    assert files(1, 2, 3) == shuffled[1::3]
    assert files(1, 4, 3) == shuffled[1::4]
    assert shard_files(
        tmp_path,
        prefix="c",
        seed=3,
        rank=0,
        world=1,
        stride_floor=8,
    ) == [tmp_path / "c.parquet"]


def test_a_stream_serves_each_shuffled_group_from_its_end(tmp_path: Path) -> None:
    files = _files(tmp_path)
    stream = RowStream(files, seed=7, shuffle=True, stateful=True)
    rows = list(stream)
    assert _firsts(rows) == _expected(files, 7)
    assert all(row.dtype == torch.long and row.shape == (LENGTH,) for row in rows)
    unshuffled = RowStream(files, seed=7, shuffle=False, stateful=True)
    assert _firsts(unshuffled) == [1, 0, 3, 2, 4, 11, 10, 13, 12, 14]


def test_a_stateful_stream_continues_and_a_stateless_one_restarts(
    tmp_path: Path,
) -> None:
    files = _files(tmp_path)
    expected = _expected(files, 7)
    stateful = RowStream(files, seed=7, shuffle=True, stateful=True)
    stateless = RowStream(files, seed=7, shuffle=True, stateful=False)
    for stream, second in ((stateful, expected[3:6]), (stateless, expected[:3])):
        first = iter(stream)
        assert _firsts(next(first) for _ in range(3)) == expected[:3]
        again = iter(stream)
        assert _firsts(next(again) for _ in range(3)) == second


def test_a_rank_without_files_is_refused() -> None:
    with pytest.raises(ValueError, match=r"^This rank's shard holds no file\.$"):
        RowStream([], seed=0, shuffle=True, stateful=True)


def test_a_resumed_stream_rereads_its_group_as_theirs_does(tmp_path: Path) -> None:
    files = _files(tmp_path)
    expected = _expected(files, 7)
    stream = RowStream(files, seed=7, shuffle=True, stateful=True)
    rows = iter(stream)
    seen = _firsts(next(rows) for _ in range(3))
    state = stream.state_dict()
    assert (state["file_index"], state["group_index"], state["rows_left"]) == (0, 1, 1)
    resumed = RowStream(files, seed=7, shuffle=True, stateful=True)
    resumed.load_state_dict(state)
    # The rest of the open group, then that group again, shuffled anew: their
    # resume does not advance past the group it re-read.
    served = _firsts(resumed)
    assert served[0] == expected[3]
    assert sorted(served[1:3]) == sorted(expected[2:4])
    assert served[3] == expected[4]
    assert seen == expected[:3]
    fresh = RowStream(files, seed=7, shuffle=True, stateful=True)
    fresh.load_state_dict(fresh.state_dict())
    # Resumed before its first group, it reads that group twice: the first
    # time kept empty, the second shuffled by the generator's next draw.
    assert sorted(_firsts(fresh)[:2]) == sorted(expected[:2])


def test_a_spent_stream_resumes_spent(tmp_path: Path) -> None:
    files = _files(tmp_path)
    stream = RowStream(files, seed=7, shuffle=True, stateful=True)
    assert len(list(stream)) == 10
    resumed = RowStream(files, seed=7, shuffle=True, stateful=True)
    next(iter(resumed))
    resumed.load_state_dict(stream.state_dict())
    assert list(resumed) == []
    assert resumed.state_dict() == stream.state_dict()


@pytest.mark.parametrize("served", [6, 7, 8])
def test_a_stream_saved_inside_a_file_needs_that_file_to_resume(
    tmp_path: Path,
    served: int,
) -> None:
    files = _files(tmp_path)
    stream = RowStream(files, seed=7, shuffle=True, stateful=True)
    rows = iter(stream)
    for _ in range(served):
        next(rows)
    shortened = RowStream(files[:1], seed=7, shuffle=True, stateful=True)
    with pytest.raises(IndexError):
        shortened.load_state_dict(stream.state_dict())


def test_collate_shifts_and_replaces_pad_in_the_inputs_only() -> None:
    rows = [torch.tensor([1, PAD, 2, 3, PAD]), torch.tensor([PAD, 4, 5, 6, 7])]
    batch = collate(rows, pad_id=PAD, eos_id=EOS)
    assert torch.equal(batch["media"], torch.tensor([[1, EOS, 2, 3], [EOS, 4, 5, 6]]))
    assert torch.equal(batch["label"], torch.tensor([[PAD, 2, 3, PAD], [4, 5, 6, 7]]))
    assert batch["media"].is_contiguous()
    assert batch["label"].dtype == torch.long


def test_batches_keep_a_short_last_one(tmp_path: Path) -> None:
    files = _files(tmp_path)
    stream = RowStream(files, seed=7, shuffle=True, stateful=True)
    # Thirteen begins one row only: its input becomes the end-of-text id.
    batches = list(BatchStream(stream, batch_size=3, pad_id=13, eos_id=EOS))
    assert [len(b["media"]) for b in batches] == [3, 3, 3, 1]
    firsts = [int(row[0]) for b in batches for row in b["media"]]
    assert firsts == [EOS if f == 13 else f for f in _expected(files, 7)]


def _dataset(tmp_path: Path) -> Huginn.Config:
    for split in ("train", "validation"):
        write_shard(tmp_path / split / "a.parquet", _rows(0, 5), group=2)
        write_shard(tmp_path / split / "b.parquet", _rows(10, 5), group=2)
    config = Huginn.Config()
    config.base_dir = tmp_path
    config.working_dir = "/"
    config.batch_size = 2
    config.pad_id = PAD
    config.eos_id = EOS
    return config


def test_the_dataset_resolves_under_its_base(tmp_path: Path) -> None:
    config = Huginn.Config()
    config.base_dir = tmp_path
    assert (
        config.copy_tree().finalize().working_dir
        == tmp_path / "datasets/recurrent_depth"
    )


def test_each_loader_iter_draws_one_int64_from_torch(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path).make()
    torch.manual_seed(0)
    iter(dataset.train_dataloader())
    iter(dataset.eval_dataloader())
    drawn = torch.get_rng_state()
    torch.manual_seed(0)
    torch.empty((), dtype=torch.int64).random_()
    torch.empty((), dtype=torch.int64).random_()
    assert torch.equal(drawn, torch.get_rng_state())


def test_training_continues_and_validation_restarts(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path).make()
    assert dataset.files["train"] == shard_files(
        tmp_path / "train",
        prefix="",
        seed=233,
        rank=0,
        world=1,
        stride_floor=8,
    )
    train = [b["media"] for b in dataset.train_dataloader()]
    assert [len(b) for b in train] == [2, 2, 1]
    assert list(dataset.train_dataloader()) == []
    first = next(iter(dataset.eval_dataloader()))
    again = next(iter(dataset.eval_dataloader()))
    assert torch.equal(first["media"], again["media"])


def test_both_loaders_read_this_rank_s_files_in_their_shuffled_order(
    tmp_path: Path,
) -> None:
    # Six files of two rows: file and row orders each have many outcomes.
    for split in ("train", "validation"):
        for index in range(6):
            write_shard(
                tmp_path / split / f"{index}.parquet",
                _rows(10 * index, 2),
                group=2,
            )
    config = _dataset(tmp_path)
    config.stride_floor = 0
    config.pad_id = 50
    dataset = config.make()
    for split, loader in (
        ("train", dataset.train_dataloader()),
        ("validation", dataset.eval_dataloader()),
    ):
        files = shard_files(
            tmp_path / split,
            prefix="",
            seed=233,
            rank=0,
            world=1,
            stride_floor=0,
        )
        assert len(files) == 8
        order = _expected(files, 233)
        served = [int(row[0]) for b in loader for row in b["media"]]
        assert served == [EOS if f == 50 else f for f in order]
    # One loader restarts its validation stream at every ``iter``.
    loader = dataset.eval_dataloader()
    assert torch.equal(next(iter(loader))["media"], next(iter(loader))["media"])


def test_the_dataset_checkpoints_the_stream_and_the_pass_count(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path).make()
    loader = iter(dataset.train_dataloader())
    next(loader)
    dataset.timer_epoch.global_count = 2
    state = dataset.state_dict()
    resumed = _dataset(tmp_path).make()
    resumed.load_state_dict(state)
    assert resumed.timer_epoch.global_count == 2
    saved, restored = state["stream"], resumed.train_stream.state_dict()
    assert (restored["file_index"], restored["rows_left"], restored["rng"]) == (
        saved["file_index"],
        saved["rows_left"],
        saved["rng"],
    )


def test_a_rank_reads_its_own_shard_and_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _dataset(tmp_path)
    config.stride_floor = 0
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    dataset = config.make()
    assert (dataset.rank, dataset.seed) == (1, 234)
    assert dataset.files["validation"] == shard_files(
        tmp_path / "validation",
        prefix="",
        seed=234,
        rank=1,
        world=2,
        stride_floor=0,
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
