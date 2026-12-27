"""Tests for the ETTh1 data loader."""

from pathlib import Path

import csv

import numpy as np
import pytest
import torch

from priml.baselines.etth1.data import Etth1Data, _ForecastBatches
from priml.testing.golden import mismatches


def fixture_row(index: int) -> list[int]:
    """Return row ``index``'s channels; the last is constant until training ends."""
    return [index, index**2, index % 5, 7 if index < 17 else 9]


def fixture_config(directory: Path) -> Etth1Data.Config:
    """Build a tiny CSV with distinguishable channels, rows, and split boundaries."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "ETTh1.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["date", "a", "b", "c", "d"])
        for index in range(36):
            writer.writerow(["2000-01-01", *fixture_row(index)])
    cfg = Etth1Data.Config()
    cfg.working_dir = directory
    cfg.seq_len = 5
    cfg.pred_len = 3
    cfg.channels = 4
    cfg.train_rows = 17
    cfg.val_rows = 8
    cfg.test_rows = 11
    cfg.batch_size = 2
    cfg.eval_batch_size = 2
    return cfg


def test_split_boundaries_training_only_scaling_and_tail(tmp_path: Path) -> None:
    dataset = fixture_config(tmp_path).make()
    raw = np.asarray([fixture_row(i) for i in range(36)], dtype=np.float64)
    mean = raw[:17].mean(axis=0)
    scale = raw[:17].std(axis=0)
    scale[-1] = 1
    expected = torch.from_numpy((raw - mean) / scale)
    assert torch.equal(dataset.train, expected[:17])
    assert torch.equal(dataset.val, expected[12:25])
    assert torch.equal(dataset.test, expected[20:36])
    assert len(dataset.train_dataloader()) == 5
    assert len(dataset.val_dataloader()) == 3
    test = list(dataset.test_dataloader())
    assert len(test) == 4
    assert torch.equal(test[0]["media"][0], expected[20:25].float())
    assert torch.equal(test[0]["label"][0], expected[25:28].float())
    assert torch.equal(test[-1]["label"][-1], expected[32:35].float())


@pytest.mark.parametrize("shuffle", [False, True])
def test_batch_order_and_rng_match_torch_dataloader(shuffle: bool) -> None:
    values = torch.arange(17 * 4, dtype=torch.float64).reshape(17, 4)
    x = torch.stack([values[i : i + 5] for i in range(10)])
    y = torch.stack([values[i + 5 : i + 8] for i in range(10)])
    source = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y),
        batch_size=2,
        shuffle=shuffle,
        drop_last=True,
    )
    torch.manual_seed(23)
    expected = list(source)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(23)
    actual = list(
        _ForecastBatches(
            values,
            seq_len=5,
            pred_len=3,
            batch_size=2,
            shuffle=shuffle,
            device="cpu",
        ),
    )
    for batch, (media, label) in zip(actual, expected, strict=True):
        assert not mismatches({"media": media.float(), "label": label.float()}, batch)
    assert torch.equal(expected_rng, torch.get_rng_state())


def test_batches_land_on_the_device_and_a_finished_pass_resets_the_cursor() -> None:
    batches = _ForecastBatches(
        torch.arange(17 * 4, dtype=torch.float64).reshape(17, 4),
        seq_len=5,
        pred_len=3,
        batch_size=2,
        shuffle=True,
        device="meta",
    )
    first = next(iter(batches))
    assert first["media"].device == first["label"].device == torch.device("meta")
    assert first["media"].dtype == first["label"].dtype == torch.float32
    list(batches)
    assert batches.state_dict() == {"order": None, "position": 0}


def test_training_shuffles_and_draws_as_the_torch_dataloader(tmp_path: Path) -> None:
    dataset = fixture_config(tmp_path).make()
    source = torch.utils.data.DataLoader(
        [torch.tensor(start) for start in range(10)],
        batch_size=2,
        shuffle=True,
        drop_last=True,
    )
    torch.manual_seed(37)
    order = [int(start) for start in torch.cat(list(source))]
    expected_rng = torch.get_rng_state()
    assert order != list(range(10))
    torch.manual_seed(37)
    media = torch.cat([batch["media"] for batch in dataset.train_dataloader()])
    for window, start in zip(media, order, strict=True):
        assert torch.equal(window, dataset.train[start : start + 5].float())
    assert torch.equal(expected_rng, torch.get_rng_state())


def test_validation_preserves_reference_test_iterator_draw(tmp_path: Path) -> None:
    dataset = fixture_config(tmp_path).make()
    torch.manual_seed(31)
    source = torch.utils.data.DataLoader(list(range(6)), batch_size=2, shuffle=True)
    list(source)
    list(
        torch.utils.data.DataLoader(
            list(range(9)),
            batch_size=2,
            shuffle=False,
            drop_last=True,
        ),
    )
    expected = torch.get_rng_state()
    torch.manual_seed(31)
    list(dataset.val_dataloader())
    assert torch.equal(expected, torch.get_rng_state())


def test_resume_preserves_next_batch_and_rng(tmp_path: Path) -> None:
    cfg = fixture_config(tmp_path)
    dataset = cfg.make()
    torch.manual_seed(41)
    iterator = iter(dataset.train_dataloader())
    next(iterator)
    state = dataset.state_dict()
    rng = torch.get_rng_state()
    expected = list(iterator)
    expected_rng = torch.get_rng_state()
    resumed = cfg.make()
    resumed.load_state_dict(state)
    torch.set_rng_state(rng)
    actual = list(resumed.train_dataloader())
    for want, got in zip(expected, actual, strict=True):
        assert not mismatches(want, got)
    assert torch.equal(expected_rng, torch.get_rng_state())


def test_only_the_first_loader_after_a_restore_resumes(tmp_path: Path) -> None:
    cfg = fixture_config(tmp_path)
    dataset = cfg.make()
    next(iter(dataset.train_dataloader()))
    resumed = cfg.make()
    resumed.load_state_dict(dataset.state_dict())
    assert resumed.train_dataloader().state_dict()["position"] == cfg.batch_size
    assert resumed.train_dataloader().state_dict() == {"order": None, "position": 0}


def test_eval_dataloader_yields_validation_windows(tmp_path: Path) -> None:
    dataset = fixture_config(tmp_path).make()
    torch.manual_seed(43)
    expected = list(dataset.val_dataloader())
    torch.manual_seed(43)
    actual = list(dataset.eval_dataloader())
    for want, got in zip(expected, actual, strict=True):
        assert not mismatches(want, got)


def test_finish_train_epoch_requires_and_counts_complete_epoch(tmp_path: Path) -> None:
    dataset = fixture_config(tmp_path).make()
    assert not dataset.train_epoch_complete
    iterator = iter(dataset.train_dataloader())
    next(iterator)
    assert not dataset.train_epoch_complete
    with pytest.raises(RuntimeError, match="unread batches"):
        dataset.finish_train_epoch()
    for _ in range(4):
        next(iterator)
    assert dataset.train_epoch_complete
    dataset.timer_epoch.global_count = 4
    resumed = fixture_config(tmp_path).make()
    resumed.load_state_dict(dataset.state_dict())
    assert resumed.train_epoch_complete
    resumed.timer_epoch.local_count = 2
    resumed.finish_train_epoch()
    assert not resumed.train_epoch_complete
    assert resumed.state_dict()["loader"] is None
    assert resumed.timer_epoch.global_count == 5
    assert resumed.timer_epoch.local_count == 3
    fresh = fixture_config(tmp_path).make()
    fresh.load_state_dict(dataset.state_dict())
    fresh.finish_train_epoch()
    assert fresh.timer_epoch.global_count == 5
    assert fresh.timer_epoch.local_count == 1


def test_split_shorter_than_batch_fails(tmp_path: Path) -> None:
    cfg = fixture_config(tmp_path)
    cfg.batch_size = 11
    with pytest.raises(ValueError, match="complete batch"):
        cfg.make().train_dataloader()


@pytest.mark.parametrize(
    "field",
    ["seq_len", "pred_len", "channels", "batch_size", "eval_batch_size"],
)
def test_empty_windows_channels_and_batches_fail(tmp_path: Path, field: str) -> None:
    cfg = fixture_config(tmp_path)
    setattr(cfg, field, 0)
    with pytest.raises(ValueError, match="must be positive"):
        cfg.make()


def test_the_smallest_geometry_serves_one_window(tmp_path: Path) -> None:
    (tmp_path / "ETTh1.csv").write_text("date,a\nd,-1\nd,1\nd,3\nd,5\n")
    cfg = Etth1Data.Config()
    cfg.working_dir = tmp_path
    cfg.seq_len = cfg.pred_len = cfg.channels = 1
    cfg.train_rows, cfg.val_rows, cfg.test_rows = 2, 1, 1
    cfg.batch_size = cfg.eval_batch_size = 1
    dataset = cfg.make()
    served = [
        [(b["media"].tolist(), b["label"].tolist()) for b in loader]
        for loader in (
            dataset.train_dataloader(),
            dataset.val_dataloader(),
            dataset.test_dataloader(),
        )
    ]
    assert served == [[([[[-1]]], [[[1]]])], [([[[1]]], [[[3]]])], [([[[3]]], [[[5]]])]]


@pytest.mark.parametrize(
    ("field", "value"),
    [("channels", 3), ("train_rows", 6), ("val_rows", 2), ("test_rows", 99)],
)
def test_invalid_dataset_geometry_fails(tmp_path: Path, field: str, value: int) -> None:
    cfg = fixture_config(tmp_path)
    setattr(cfg, field, value)
    with pytest.raises(ValueError, match=r"positive|columns|split|horizon|rows"):
        cfg.make()


def test_empty_and_missing_csv_fail(tmp_path: Path) -> None:
    cfg = fixture_config(tmp_path)
    path = tmp_path / "ETTh1.csv"
    path.unlink()
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        cfg.make()
    for text in ("", "date,a,b,c,d\n"):
        path.write_text(text)
        with pytest.raises(ValueError, match="header"):
            cfg.make()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
