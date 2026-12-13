from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
import torch

from priml.baselines.long_range_arena import generator
from priml.baselines.long_range_arena.data import (
    VOCAB,
    BufferShuffle,
    Encoder,
    ListOps,
    pad_batch,
    read_split,
    rename_close_brackets,
)
from priml.testing.golden import assert_tensor_golden, stored


_CWD: Final[Path] = Path(__file__).resolve().parent

_TINY: Final = ("[MIN", "X", "1", "[SM", "2")
"""A vocabulary of two operators, the bracket, and two digits."""


def test_brackets_become_x_and_parentheses_go() -> None:
    assert rename_close_brackets("( ( [MIN 1 ) ] )") == "  [MIN 1  X "


def test_the_encoder_keeps_operators_whole_and_shifts_ids_past_padding() -> None:
    encoder = Encoder(_TINY)
    assert encoder.reserved == frozenset({"[MIN", "[SM"})
    assert encoder.encode("[MIN 1 [SM 2 X X") == [1, 3, 4, 5, 2, 2]
    assert encoder.vocab_size == len(_TINY) + 2


def test_an_unknown_token_takes_the_one_oov_id() -> None:
    encoder = Encoder(_TINY)
    assert encoder.encode("7 [MAX 1") == [6, 6, 3]


def test_without_operators_words_split_on_non_word_characters() -> None:
    encoder = Encoder(["ab", "c"])
    assert encoder.reserved == frozenset()
    assert encoder.encode("ab-c  ab") == [1, 2, 1]


def test_the_vocabulary_is_their_tokens_in_measured_order() -> None:
    """Fifteen tokens: four operators, ten digits, and the renamed bracket."""
    assert sorted(VOCAB) == sorted(
        ["[MIN", "[MAX", "[MED", "[SM", "X", *map(str, range(10))],
    )


def test_a_buffer_of_one_keeps_the_order() -> None:
    shuffle = BufferShuffle(BufferShuffle.Config(buffer_size=1))
    assert list(shuffle(iter(range(7)), torch.Generator().manual_seed(0))) == list(
        range(7),
    )


def test_a_buffer_shuffle_draws_from_what_it_holds() -> None:
    """Output ``k`` is one of the first ``k + buffer_size`` inputs; all come out once."""
    shuffle = BufferShuffle(BufferShuffle.Config(buffer_size=3))
    generator_ = torch.Generator().manual_seed(1)
    order = list(shuffle(iter(range(11)), generator_))
    assert sorted(order) == list(range(11))
    assert all(item < k + 3 for k, item in enumerate(order))
    assert order != list(range(11))
    again = list(shuffle(iter(range(11)), torch.Generator().manual_seed(1)))
    assert again == order


def test_a_buffer_shuffle_draws_on_the_cpu_under_any_default_device() -> None:
    """Its generator lives on the CPU, so its draws must too."""
    shuffle = BufferShuffle(BufferShuffle.Config(buffer_size=3))
    expected = list(shuffle(iter(range(7)), torch.Generator().manual_seed(2)))
    with torch.device("meta"):
        order = list(shuffle(iter(range(7)), torch.Generator().manual_seed(2)))
    assert order == expected


def test_a_buffer_must_hold_something() -> None:
    with pytest.raises(ValueError, match="buffer_size 0 must be positive"):
        BufferShuffle(BufferShuffle.Config(buffer_size=0))


def test_a_split_reads_header_named_columns_and_cuts_ids(tmp_path: Path) -> None:
    path = tmp_path / "basic_val.tsv"
    path.write_text("Target\tSource\r\n4\t( [MIN 1 2 ] )\r\n")
    (example,) = read_split(path, Encoder(_TINY), 3)
    assert example["label"] == 4
    assert example["ids"].tolist() == [1, 3, 5]


def test_an_empty_source_reads_as_no_int64_ids(tmp_path: Path) -> None:
    path = tmp_path / "basic_val.tsv"
    path.write_text("Source\tTarget\r\n( )\t2\r\n")
    (example,) = read_split(path, Encoder(_TINY), 3)
    assert example["ids"].dtype == torch.int64
    assert example["ids"].numel() == 0


def test_a_batch_pads_with_zeros_to_the_length() -> None:
    batch = pad_batch(
        [
            {"ids": torch.tensor([3, 4]), "label": 1},
            {"ids": torch.tensor([5]), "label": 7},
        ],
        4,
    )
    assert batch["media"].tolist() == [[3, 4, 0, 0], [5, 0, 0, 0]]
    assert batch["label"].tolist() == [1, 7]
    assert batch["media"].dtype == batch["label"].dtype == torch.int64


def _write_listops(directory: Path) -> None:
    """Their generator at a small size: 7 training, 5 validation, 4 test examples."""
    splits = generator.generate(
        generator.seeded(0),
        num_train=7,
        num_valid=5,
        num_test=4,
        max_depth=3,
        max_args=3,
        min_length=4,
        max_length=20,
    )
    for split, rows in splits.items():
        generator.write_tsv(directory / f"basic_{split}.tsv", rows)


def _config(directory: Path) -> ListOps.Config:
    config = ListOps.Config()
    config.working_dir = directory
    config.max_length = 6
    config.batch_size = 3
    for shuffle in (*config.train_shuffles, *config.eval_shuffles):
        assert isinstance(shuffle, BufferShuffle.Config)
        shuffle.buffer_size = 2
    return config


def test_passes_reshuffle_and_batches_end_short(tmp_path: Path) -> None:
    _write_listops(tmp_path)
    data = ListOps(_config(tmp_path).finalize())
    loader = data.train_dataloader()
    first, second = list(loader), list(loader)
    assert [len(b["label"]) for b in first] == [3, 3, 1]
    assert all(b["media"].shape[1] == 6 for b in first)
    labels = [torch.cat([b["label"] for b in p]).sort().values for p in (first, second)]
    assert torch.equal(labels[0], labels[1])
    assert [b["media"].tolist() for b in first] != [b["media"].tolist() for b in second]
    assert [len(b["label"]) for b in data.eval_dataloader("test")] == [3, 1]


def test_the_generator_state_restores_the_next_pass(tmp_path: Path) -> None:
    _write_listops(tmp_path)
    data = ListOps(_config(tmp_path).finalize())
    data.timer_epoch.global_count = 2
    state = data.state_dict()
    expected = list(data.train_dataloader())
    restored = ListOps(_config(tmp_path).finalize())
    restored.load_state_dict(state)
    assert restored.timer_epoch.global_count == 2
    for want, got in zip(expected, restored.train_dataloader(), strict=True):
        assert torch.equal(want["media"], got["media"])


def test_a_missing_split_names_the_preparation(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        ListOps(_config(tmp_path).finalize())


def test_two_shuffled_passes_and_the_splits_match_the_golden(tmp_path: Path) -> None:
    """Pin OUR encoding, padding, buffer shuffles, and batching: two passes, every split."""
    _write_listops(tmp_path)
    data = ListOps(_config(tmp_path).finalize())
    loader = data.train_dataloader()
    record: dict[str, torch.Tensor] = {}
    for name, batches in (
        ("train", [b for _ in range(2) for b in loader]),
        # The loop asks for no split: the default is validation.
        ("val", list(data.eval_dataloader())),
        ("test", list(data.eval_dataloader("test"))),
    ):
        record[f"{name}/media"] = stored(torch.cat([b["media"] for b in batches]))
        record[f"{name}/label"] = stored(torch.cat([b["label"] for b in batches]))
    assert_tensor_golden(_CWD / "testdata" / "data.pt", record)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
