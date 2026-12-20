from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
import torch

from priml.baselines.shakespeare_char.data import (
    RandomWindows,
    ShakespeareChar,
    StridedWindows,
    split_ids,
    windows,
)
from priml.testing.golden import assert_tensor_golden, expect_golden_mismatch


_CWD: Final[Path] = Path(__file__).resolve().parent

TEXT: Final = "abcdefghij" * 3 + "jihgfedcba" * 2
"""50 characters: the first 45 train, the last 5 validate."""

LENGTH: Final = 3
BATCH: Final = 2


def _config(tmp_path: Path, *, vocab_size: int = 10) -> ShakespeareChar.Config:
    (tmp_path / "input.txt").write_text(TEXT)
    config = ShakespeareChar.Config(working_dir=tmp_path, vocab_size=vocab_size)
    config.max_seq_len = LENGTH
    config.batch_size = BATCH
    config.eval_batch_size = BATCH + 2
    config.num_train_batches = 3
    for scorer in config.scorers.values():
        assert isinstance(scorer, RandomWindows.Config)
        scorer.num_batches = 5
    return config


def _data(tmp_path: Path, *, vocab_size: int = 10) -> ShakespeareChar:
    return _config(tmp_path, vocab_size=vocab_size).make()


def _tiled(
    tmp_path: Path,
    *,
    stride: int = -1,
    batch_size: int = -1,
) -> ShakespeareChar:
    """TEXT cut 70/30, the "test" share scored by ``StridedWindows``."""
    config = _config(tmp_path)
    config.splits = [("train", 0.7), ("test", 0.3)]
    scorer = StridedWindows.Config()
    scorer.stride = stride
    scorer.batch_size = batch_size
    config.scorers = {"test": scorer}
    return config.make()


def test_ids_are_sorted_characters_split_ninety_ten(tmp_path: Path) -> None:
    data = _data(tmp_path)
    assert data.chars == sorted(set(TEXT))
    assert list(data.splits) == ["train", "val"]
    assert _decoded(data, data.splits["train"]) == TEXT[:45]
    assert data.splits["train"].dtype == torch.long
    assert _decoded(data, data.splits["val"]) == TEXT[45:]


def test_splits_are_contiguous_in_file_order_with_cumulative_ends(
    tmp_path: Path,
) -> None:
    """TFDS's 90/5/5: ends at int(50 * 0.9) = 45, int(50 * 0.95) = 47, then 50."""
    config = _config(tmp_path)
    config.splits = [("train", 0.9), ("val", 0.05), ("test", 0.05)]
    data = config.make()
    assert [_decoded(data, ids) for ids in data.splits.values()] == [
        TEXT[:45],
        TEXT[45:47],
        TEXT[47:],
    ]


def test_the_order_of_the_splits_is_their_order_in_the_file(tmp_path: Path) -> None:
    """Validation first: the head of the text validates, the rest trains."""
    config = _config(tmp_path)
    config.splits = [("val", 0.1), ("train", 0.9)]
    data = config.make()
    assert _decoded(data, data.splits["val"]) == TEXT[:5]
    assert _decoded(data, data.splits["train"]) == TEXT[5:]


def test_the_last_split_ends_at_the_text_s_end_when_shares_round_below_one() -> None:
    """0.7 + 0.2 + 0.1 sums to 0.9999999999999999, whose int(10 * ...) is 9."""
    shares = [("train", 0.7), ("val", 0.2), ("test", 0.1)]
    splits = split_ids(torch.arange(10), shares)
    assert [s.tolist() for s in splits.values()] == [list(range(7)), [7, 8], [9]]


def test_a_repeated_split_name_is_refused() -> None:
    with pytest.raises(ValueError, match="names repeat"):
        split_ids(torch.arange(10), [("train", 0.5), ("train", 0.5)])


def test_the_data_holds_its_held_out_splits(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.splits = [("train", 0.8), ("val", 0.1), ("test", 0.1)]
    config.held_out = ["test"]
    data = config.make()
    assert "test" in data.held_out
    assert "val" not in data.held_out


@pytest.mark.parametrize(
    "shares",
    [
        [("train", 0.9), ("val", 0.2)],
        [("train", 1.1), ("val", -0.1)],
        [("train", 1.0), ("val", 0.0)],
    ],
)
def test_shares_must_be_positive_and_sum_to_one(
    shares: list[tuple[str, float]],
) -> None:
    with pytest.raises(ValueError, match="positive and sum to 1"):
        split_ids(torch.arange(10), shares)


def test_a_split_set_without_training_is_refused(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.splits = [("fit", 0.9), ("val", 0.1)]
    with pytest.raises(ValueError, match="name no 'train' split"):
        config.make()


@pytest.mark.parametrize("field", ["scorers", "held_out"])
def test_scoring_an_unknown_split_is_refused(tmp_path: Path, field: str) -> None:
    config = _config(tmp_path)
    if field == "held_out":
        config.held_out = ["test"]
    else:
        config.scorers["test"] = RandomWindows.Config()
    with pytest.raises(ValueError, match=r"\['test'\], not among the splits"):
        config.make()


def test_normalize_transforms_the_text_before_the_vocabulary(tmp_path: Path) -> None:
    config = _config(tmp_path, vocab_size=10)
    (tmp_path / "input.txt").write_text(TEXT.upper())
    config.normalize = str.lower
    data = config.make()
    assert _decoded(data, data.splits["train"]) == TEXT[:45]


def test_the_data_fills_a_scorer_s_unset_shape_and_keeps_a_set_one() -> None:
    config = ShakespeareChar.Config()
    config.max_seq_len = 7
    config.eval_batch_size = 5
    strided = config.scorers["val"] = StridedWindows.Config()
    strided.batch_size = 3
    final = config.finalize()
    train, val = final.scorers["train"], final.scorers["val"]
    assert isinstance(train, RandomWindows.Config)
    assert isinstance(val, StridedWindows.Config)
    assert (train.context, train.batch_size) == (7, 5)
    assert (val.context, val.batch_size, val.stride) == (7, 3, -1)


def test_tiled_windows_cover_the_split_once_and_score_every_label(
    tmp_path: Path,
) -> None:
    """At the default stride, windows of LENGTH tile the split; the generator is untouched."""
    data = _tiled(tmp_path)
    before = data.generator.get_state()
    batches = list(data.eval_dataloader("test"))
    media = torch.cat([b["media"] for b in batches])
    label = torch.cat([b["label"] for b in batches])
    # The 15-character share: (15 - 1) // 3 = 4 windows, each with a successor.
    assert media.shape == (4, LENGTH)
    assert [len(b["media"]) for b in batches] == [BATCH + 2]
    assert _decoded(data, media.flatten()) == TEXT[35:47]
    assert _decoded(data, label.flatten()) == TEXT[36:48]
    assert torch.equal(data.generator.get_state(), before)


def test_stride_one_scores_each_character_after_the_first_context_once(
    tmp_path: Path,
) -> None:
    """Shakespare_Res's protocol: each scored character has exactly LENGTH before it."""  # spellchecker:disable-line
    data = _tiled(tmp_path, stride=1, batch_size=BATCH + 3)
    batches = list(data.eval_dataloader("test"))
    # 15 - LENGTH = 12 windows, in batches of 5, 5, 2.
    assert [len(b["media"]) for b in batches] == [BATCH + 3, BATCH + 3, 2]
    media = torch.cat([b["media"] for b in batches])
    label = torch.cat([b["label"] for b in batches])
    assert torch.all(label[:, : LENGTH - 1] == -1)
    assert _decoded(data, label[:, -1]) == TEXT[35 + LENGTH :]
    for row, start in zip(media, range(35, 47), strict=True):
        assert _decoded(data, row) == TEXT[start : start + LENGTH]


def test_a_stride_outside_one_to_context_is_refused() -> None:
    for stride in (0, LENGTH + 1):
        config = StridedWindows.Config(context=LENGTH, stride=stride, batch_size=2)
        with pytest.raises(ValueError, match=r"must be in 1\.\.context"):
            config.make()


def test_strided_windows_weight_each_batch_by_its_windows() -> None:
    scorer = StridedWindows.Config(context=LENGTH, batch_size=2).make()
    assert scorer.mean([1.0, 4.0], [3, 1]) == (1.0 * 3 + 4.0 * 1) / 4


def test_strided_windows_refuse_losses_and_counts_of_different_lengths() -> None:
    scorer = StridedWindows.Config(context=LENGTH, batch_size=2).make()
    with pytest.raises(ValueError, match="zip"):
        scorer.mean([1.0, 4.0], [3])


def test_strided_windows_refuse_a_split_with_no_window() -> None:
    scorer = StridedWindows.Config(context=LENGTH, batch_size=2).make()
    with pytest.raises(ValueError, match="no window"):
        scorer.mean([], [])


def test_random_windows_average_in_a_cpu_float32_vector_under_any_default() -> None:
    """train.py's ``losses = torch.zeros(eval_iters)``: float32, on the CPU.

    The float32 mean differs from the float64 one, and a vector built on the
    default device would be meta here, with no value.
    """
    scorer = RandomWindows.Config().make()
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with torch.device("meta"):
            got = scorer.mean([0.1, 0.7], [BATCH, BATCH])
    finally:
        torch.set_default_dtype(previous)
    assert got == torch.tensor([0.1, 0.7], dtype=torch.float32).mean().item()
    assert got != (0.1 + 0.7) / 2


def test_scored_windows_stay_on_the_cpu_under_another_default_device(
    tmp_path: Path,
) -> None:
    """The launcher builds data under the run's device; the ids stay on the CPU."""
    data = _tiled(tmp_path, stride=1)
    expected = list(data.eval_dataloader("test"))
    with torch.device("meta"):
        drawn = list(data.eval_dataloader("test"))
    for got, want in zip(drawn, expected, strict=True):
        assert torch.equal(got["label"], want["label"])


def test_a_split_without_a_scorer_is_refused(tmp_path: Path) -> None:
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
    torch.manual_seed(5)
    starts = torch.randint(len(ids) - LENGTH, (BATCH,))
    torch.manual_seed(5)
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
            (data.splits["train"], BATCH, 2),
            (data.splits["train"], BATCH + 2, 5),
            (data.splits["val"], BATCH + 2, 5),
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
    torch.manual_seed(data.config.seed)
    expected = [
        _drawn(ids, BATCH + 2) for ids in data.splits.values() for _ in range(5)
    ]
    following = _drawn(data.splits["train"], BATCH)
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
    torch.manual_seed(data.config.seed)
    train = data.splits["train"]
    reference = [_drawn(train, BATCH), _drawn(train, BATCH)]
    reference.append(_drawn(train, BATCH))
    evaluation = [
        _drawn(ids, BATCH + 2) for ids in data.splits.values() for _ in range(5)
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
    record = {"train_ids": data.splits["train"], "eval_ids": data.splits["val"]}
    for name, batch in (
        ("train", next(iter(data.train_dataloader()))),
        ("eval", next(data.eval_dataloader())),
    ):
        record[f"{name}_media"] = batch["media"]
        record[f"{name}_label"] = batch["label"]
    return record


def test_the_split_and_first_batches_match_the_golden(
    tmp_path: Path,
    regenerate_b4b: bool,
) -> None:
    """Pin OUR split and first train and eval batches on the tiny text, bit for bit.

    Minted from this code after ``scripts/nanogpt_parity.py`` proved the ids
    and batches equal to nanoGPT's; this compares with that snapshot only.
    """
    assert_tensor_golden(
        _CWD / "testdata" / "data.pt",
        _record(_data(tmp_path)),
        regenerate=regenerate_b4b,
    )


def test_the_data_golden_detects_another_split(tmp_path: Path) -> None:
    data = _data(tmp_path)
    data.config.splits = [("train", 0.8), ("val", 0.2)]
    data = ShakespeareChar(data.config)
    with expect_golden_mismatch("train_ids"):
        assert_tensor_golden(
            _CWD / "testdata" / "data.pt",
            _record(data),
            regenerate=False,
        )


def test_the_data_golden_detects_another_seed(tmp_path: Path) -> None:
    data = _data(tmp_path)
    data.config.seed = 1
    data = ShakespeareChar(data.config)
    with expect_golden_mismatch("train_media"):
        assert_tensor_golden(
            _CWD / "testdata" / "data.pt",
            _record(data),
            regenerate=False,
        )


def _decoded(data: ShakespeareChar, ids: torch.Tensor) -> str:
    return "".join(data.chars[int(i)] for i in ids)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
