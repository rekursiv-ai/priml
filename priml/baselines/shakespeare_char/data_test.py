from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
import torch

from priml.baselines.shakespeare_char.data import ShakespeareChar, windows
from priml.testing.golden import assert_tensor_golden, expect_golden_mismatch


_CWD: Final[Path] = Path(__file__).resolve().parent

TEXT: Final = "abcdefghij" * 3 + "jihgfedcba" * 2
"""50 characters: the first 45 train, the last 5 validate."""

LENGTH: Final = 3
BATCH: Final = 2


def _data(tmp_path: Path, *, vocab_size: int = 10) -> ShakespeareChar:
    (tmp_path / "input.txt").write_text(TEXT)
    config = ShakespeareChar.Config(working_dir=tmp_path, vocab_size=vocab_size)
    config.max_seq_len = LENGTH
    config.batch_size = BATCH
    config.eval_batch_size = BATCH + 2
    config.num_train_batches = 3
    config.num_eval_batches = 5
    return config.make()


def test_ids_are_sorted_characters_split_ninety_ten(tmp_path: Path) -> None:
    data = _data(tmp_path)
    assert data.chars == sorted(set(TEXT))
    assert len(data.train) == 45
    assert data.train.dtype == torch.long
    assert _decoded(data, data.eval) == TEXT[45:]


def _with_test_slice(tmp_path: Path, chars: int) -> ShakespeareChar:
    (tmp_path / "input.txt").write_text(TEXT)
    config = ShakespeareChar.Config(working_dir=tmp_path, vocab_size=10)
    config.max_seq_len = LENGTH
    config.batch_size = BATCH
    config.eval_batch_size = BATCH + 2
    config.num_eval_batches = 5
    config.num_test_chars = chars
    return config.make()


def test_the_test_slice_is_cut_from_the_start_of_the_training_text(
    tmp_path: Path,
) -> None:
    """Training still ends where validation begins, as in nanoGPT."""
    data = _with_test_slice(tmp_path, 13)
    assert _decoded(data, data.test) == TEXT[:13]
    assert _decoded(data, data.train) == TEXT[13:45]
    assert _decoded(data, data.eval) == TEXT[45:]


def test_the_test_split_serves_fixed_windows_covering_the_slice_once(
    tmp_path: Path,
) -> None:
    """Windows of LENGTH and their successors tile the slice; the generator is untouched."""
    data = _with_test_slice(tmp_path, 13)
    before = data.generator.get_state()
    batches = list(data.eval_dataloader("test"))
    media = torch.cat([b["media"] for b in batches])
    label = torch.cat([b["label"] for b in batches])
    # (13 - 1) // 3 = 4 windows: each needs its LENGTH characters and a successor.
    assert media.shape == (4, LENGTH)
    assert [len(b["media"]) for b in batches] == [BATCH + 2]
    assert _decoded(data, media.flatten()) == TEXT[: 4 * LENGTH]
    assert _decoded(data, label.flatten()) == TEXT[1 : 4 * LENGTH + 1]
    assert torch.equal(data.generator.get_state(), before)
    again = list(data.eval_dataloader("test"))
    for got, want in zip(again, batches, strict=True):
        assert torch.equal(got["media"], want["media"])


def test_a_partial_last_test_batch_is_served(tmp_path: Path) -> None:
    data = _with_test_slice(tmp_path, 19)
    # (19 - 1) // 3 = 6 windows: a batch of 4, then 2.
    assert [len(b["media"]) for b in data.eval_dataloader("test")] == [BATCH + 2, 2]


def test_no_test_slice_keeps_nanogpt_s_split(tmp_path: Path) -> None:
    data = _data(tmp_path)
    assert len(data.train) == 45
    assert len(data.test) == 0
    assert list(data.eval_dataloader("test")) == []


def test_a_test_slice_longer_than_the_training_text_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="num_test_chars 45 leaves no training text"):
        _with_test_slice(tmp_path, 45)


def test_a_test_slice_may_leave_one_training_character(tmp_path: Path) -> None:
    data = _with_test_slice(tmp_path, 44)
    assert _decoded(data, data.train) == TEXT[44]


def test_test_windows_stay_on_the_cpu_under_another_default_device(
    tmp_path: Path,
) -> None:
    """The launcher builds data under the run's device; the ids stay on the CPU."""
    data = _with_test_slice(tmp_path, 13)
    expected = list(data.eval_dataloader("test"))
    with torch.device("meta"):
        drawn = list(data.eval_dataloader("test"))
    for got, want in zip(drawn, expected, strict=True):
        assert torch.equal(got["label"], want["label"])


def test_an_unknown_split_is_refused(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="eval"):
        next(_data(tmp_path).eval_dataloader("eval"))


def test_a_declared_vocabulary_must_match_the_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="holds 10 distinct characters"):
        _data(tmp_path, vocab_size=11)


def test_a_missing_file_names_the_preparation(tmp_path: Path) -> None:
    config = ShakespeareChar.Config(working_dir=tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        config.make()


def test_a_window_is_labelled_with_its_successors() -> None:
    ids = torch.arange(20)
    batch = windows(ids, batch_size=BATCH, max_seq_len=LENGTH, generator=None)
    assert batch["media"].shape == batch["label"].shape == (BATCH, LENGTH)
    torch.testing.assert_close(batch["label"], batch["media"] + 1)


def test_windows_draw_their_starts_as_get_batch_does() -> None:
    ids = torch.arange(20)
    _ = torch.manual_seed(5)
    starts = torch.randint(len(ids) - LENGTH, (BATCH,))
    _ = torch.manual_seed(5)
    batch = windows(ids, batch_size=BATCH, max_seq_len=LENGTH, generator=None)
    torch.testing.assert_close(batch["media"][:, 0], ids[starts])
    seeded = windows(
        ids,
        batch_size=BATCH,
        max_seq_len=LENGTH,
        generator=torch.Generator().manual_seed(5),
    )
    torch.testing.assert_close(seeded["media"], batch["media"])


def _stacked(
    ids: torch.Tensor,
    generator: torch.Generator,
    batch_size: int,
) -> torch.Tensor:
    """train.py's ``get_batch``: per-window slices, stacked; ``[2, B, T]``."""
    ix = torch.randint(len(ids) - LENGTH, (batch_size,), generator=generator)
    media = torch.stack([ids[i : i + LENGTH] for i in ix])
    label = torch.stack([ids[i + 1 : i + 1 + LENGTH] for i in ix])
    return torch.stack([media, label])


def test_every_stream_draws_get_batch_s_stacked_windows(tmp_path: Path) -> None:
    """Training then both evaluation splits, from one generator state."""
    data = _data(tmp_path)
    reference = torch.Generator().manual_seed(data.config.seed)
    expected = [
        _stacked(ids, reference, size)
        for ids, size, count in (
            (data.train, BATCH, 2),
            (data.train, BATCH + 2, 5),
            (data.eval, BATCH + 2, 5),
        )
        for _ in range(count)
    ]
    stream = iter(data.train_dataloader())
    drawn = [next(stream) for _ in range(1)]
    drawn += [b for split in ("train", "val") for b in data.eval_dataloader(split)]
    # The stream drew one batch ahead: training batches 0 and 1 are both drawn.
    served = [torch.stack([b["media"], b["label"]]) for b in drawn]
    for got, want in zip(served, expected[:1] + expected[2:], strict=True):
        assert torch.equal(got, want)
        assert got[0].is_contiguous()
        assert got[1].is_contiguous()
    assert torch.equal(data.generator.get_state(), reference.get_state())


def test_windows_draw_on_the_cpu_under_another_default_device() -> None:
    """The launcher builds data under the run's device; a CPU generator must still feed it."""
    ids = torch.arange(20)
    expected = windows(
        ids,
        batch_size=BATCH,
        max_seq_len=LENGTH,
        generator=torch.Generator().manual_seed(5),
    )
    with torch.device("meta"):
        drawn = windows(
            ids,
            batch_size=BATCH,
            max_seq_len=LENGTH,
            generator=torch.Generator(device="cpu").manual_seed(5),
        )
    assert torch.equal(drawn["media"], expected["media"])


def _drawn(ids: torch.Tensor, batch_size: int) -> torch.Tensor:
    """One ``get_batch`` draw from torch's global generator, as train.py draws."""
    return windows(ids, batch_size=batch_size, max_seq_len=LENGTH, generator=None)[
        "media"
    ]


def test_a_pass_serves_its_batches_from_the_training_text(tmp_path: Path) -> None:
    data = _data(tmp_path)
    batches = [b["media"] for b in data.train_dataloader()]
    assert len(batches) == 3
    for media in batches:
        assert media.shape == (BATCH, LENGTH)
        for row in media:
            assert _decoded(data, row) in TEXT[:45]


def test_evaluation_draws_as_estimate_loss_from_the_training_generator(
    tmp_path: Path,
) -> None:
    """Train split then validation, each ``eval_iters`` batches, one generator.

    The reference's ``estimate_loss`` calls ``get_batch`` on torch's global
    generator, which its training batches also come from; the batch drawn after
    an evaluation is drawn from where the evaluation left it.
    """
    data = _data(tmp_path)
    _ = torch.manual_seed(data.config.seed)
    expected = [
        _drawn(ids, BATCH + 2) for ids in (data.train, data.eval) for _ in range(5)
    ]
    following = _drawn(data.train, BATCH)
    drawn = [
        b["media"] for split in ("train", "val") for b in data.eval_dataloader(split)
    ]
    for got, want in zip(drawn, expected, strict=True):
        assert torch.equal(got, want)
    assert torch.equal(next(iter(data.train_dataloader()))["media"], following)


def test_training_draws_each_batch_one_update_ahead_as_train_py_does(
    tmp_path: Path,
) -> None:
    """train.py draws batch 0 (line 250), then each update its successor (line 303).

    So an evaluation between updates 1 and 2 comes after batch 2 is drawn.
    """
    data = _data(tmp_path)
    _ = torch.manual_seed(data.config.seed)
    reference = [_drawn(data.train, BATCH), _drawn(data.train, BATCH)]
    reference.append(_drawn(data.train, BATCH))
    evaluation = [
        _drawn(ids, BATCH + 2) for ids in (data.train, data.eval) for _ in range(5)
    ]
    stream = iter(data.train_dataloader())
    served = [next(stream)["media"], next(stream)["media"]]
    scored = [
        b["media"] for split in ("train", "val") for b in data.eval_dataloader(split)
    ]
    served.append(next(stream)["media"])
    for got, want in zip(served + scored, reference + evaluation, strict=True):
        assert torch.equal(got, want)


def test_the_state_round_trips_the_generator(tmp_path: Path) -> None:
    data = _data(tmp_path)
    list(data.eval_dataloader())
    data.timer_epoch.global_count = 2
    restored = _data(tmp_path)
    restored.load_state_dict(data.state_dict())
    assert restored.timer_epoch.global_count == 2
    for got, want in zip(
        restored.eval_dataloader("train"),
        data.eval_dataloader("train"),
        strict=True,
    ):
        assert torch.equal(got["media"], want["media"])


def _record(data: ShakespeareChar) -> dict[str, torch.Tensor]:
    record = {"train_ids": data.train, "eval_ids": data.eval}
    for name, batch in (
        ("train", next(iter(data.train_dataloader()))),
        ("eval", next(data.eval_dataloader())),
    ):
        record[f"{name}_media"] = batch["media"]
        record[f"{name}_label"] = batch["label"]
    return record


def test_the_split_and_first_batches_match_the_golden(tmp_path: Path) -> None:
    """Pin OUR split and first train and eval batches on the tiny text, bit for bit.

    Minted from this code after ``scripts/nanogpt_parity.py`` proved the ids
    and batches equal to nanoGPT's; this compares with that snapshot only.
    """
    assert_tensor_golden(_CWD / "testdata" / "data.pt", _record(_data(tmp_path)))


def test_the_data_golden_detects_another_split(tmp_path: Path) -> None:
    data = _data(tmp_path)
    data.config.train_fraction = 0.8
    data = ShakespeareChar(data.config)
    with expect_golden_mismatch("train_ids"):
        assert_tensor_golden(_CWD / "testdata" / "data.pt", _record(data))


def test_the_data_golden_detects_another_seed(tmp_path: Path) -> None:
    data = _data(tmp_path)
    data.config.seed = 1
    data = ShakespeareChar(data.config)
    with expect_golden_mismatch("train_media"):
        assert_tensor_golden(_CWD / "testdata" / "data.pt", _record(data))


def _decoded(data: ShakespeareChar, ids: torch.Tensor) -> str:
    return "".join(data.chars[int(i)] for i in ids)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
