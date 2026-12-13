from __future__ import annotations

from pathlib import Path
from typing import Final, cast

import numpy as np
import pytest
import torch

from priml.baselines.mqar.data import Mqar, MqarSegment, SegmentBatches
from priml.testing.golden import assert_tensor_golden, expect_golden_mismatch


_CWD: Final[Path] = Path(__file__).resolve().parent

VOCAB: Final = 21
"""Odd, so the key half is a floor division: ``21 / 2`` would admit key 10."""
LENGTH: Final = 12
PAIRS: Final = 2
EXAMPLES: Final = 5


def _segment(
    *,
    seq_len: int = LENGTH,
    num_examples: int = EXAMPLES,
    vocab_size: int = VOCAB,
    num_kv_pairs: int = PAIRS,
    random_non_queries: bool = False,
) -> MqarSegment.Config:
    config = MqarSegment.Config()
    config.vocab_size = vocab_size
    config.seq_len = seq_len
    config.num_kv_pairs = num_kv_pairs
    config.num_examples = num_examples
    config.random_non_queries = random_non_queries
    return config


def tiny_data() -> Mqar.Config:
    """Two training segments (the second shorter) and one test."""
    config = Mqar.Config()
    config.train = [_segment(), _segment(seq_len=LENGTH - 2)]
    config.test = [_segment(num_examples=EXAMPLES - 1)]
    config.batch_size = 2
    config.eval_batch_size = 3
    return config


def test_an_example_lists_its_pairs_then_queries_each_key_once() -> None:
    segment = MqarSegment(_segment()).generate(7)
    inputs, labels = segment["inputs"], segment["labels"]
    assert inputs.shape == labels.shape == (EXAMPLES, LENGTH)
    assert inputs.dtype == labels.dtype == torch.int64
    keys, values = inputs[:, 0 : 2 * PAIRS : 2], inputs[:, 1 : 2 * PAIRS : 2]
    assert bool(((keys >= 1) & (keys < VOCAB // 2)).all())
    assert bool(((values >= VOCAB // 2) & (values < VOCAB)).all())
    for row in range(EXAMPLES):
        query = inputs[row, 2 * PAIRS :]
        # Each query's label sits at the query's own position: the next token.
        positions = (labels[row] != -100).nonzero().flatten()
        assert len(positions) == PAIRS
        for position in positions:
            pair = (keys[row] == inputs[row, position]).nonzero().flatten()
            assert torch.equal(labels[row, position].reshape(1), values[row, pair])
        assert torch.equal(query[query != 0].sort().values, keys[row].sort().values)
        # Every query lands on an even offset of the query region.
        assert bool(((positions - 2 * PAIRS) % 2 == 0).all())


def test_the_filler_replaces_every_zero_from_torch_s_generator() -> None:
    config = _segment(random_non_queries=True)
    torch.manual_seed(3)
    filled = MqarSegment(config).generate(7)
    torch.manual_seed(3)
    expected = torch.randint(VOCAB, (EXAMPLES, LENGTH))
    plain = MqarSegment(_segment()).generate(7)
    zeros = plain["inputs"] == 0
    assert torch.equal(filled["inputs"][zeros], expected[zeros])
    assert torch.equal(filled["inputs"][~zeros], plain["inputs"][~zeros])
    assert torch.equal(filled["labels"], plain["labels"])


def test_one_seed_gives_one_segment() -> None:
    first = MqarSegment(_segment()).generate(7)
    again = MqarSegment(_segment()).generate(7)
    other = MqarSegment(_segment()).generate(8)
    assert torch.equal(first["inputs"], again["inputs"])
    assert not torch.equal(first["inputs"], other["inputs"])


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (_segment(seq_len=LENGTH + 1), "must be even"),
        (_segment(vocab_size=LENGTH), "must exceed seq_len"),
        (
            _segment(num_kv_pairs=LENGTH // 4 + 1),
            "^4 pairs and their queries need 16 tokens; seq_len is 12.$",
        ),
    ],
)
def test_a_segment_that_cannot_hold_its_pairs_is_refused(
    config: MqarSegment.Config,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        MqarSegment(config)


def test_the_largest_pair_count_that_fits_is_accepted() -> None:
    segment = MqarSegment(_segment(num_kv_pairs=LENGTH // 4)).generate(7)
    assert segment["inputs"].shape == (EXAMPLES, LENGTH)


def test_segment_seeds_come_from_one_generator_train_then_test() -> None:
    """``prepare_data``: train seeds below 2**31, test seeds at or above it."""
    config = tiny_data()
    rng = np.random.RandomState(config.seed)
    seeds = cast(list[int], rng.randint(0, 2**31, size=2).tolist())
    seeds += cast(list[int], rng.randint(2**31, 2**32, size=1).tolist())
    data = config.make()
    for segment, generated, seed in zip(
        config.train + config.test,
        data.train + data.test,
        seeds,
        strict=True,
    ):
        expected = MqarSegment(segment).generate(seed)
        assert torch.equal(generated["inputs"], expected["inputs"])


def test_each_segment_is_batched_alone_in_order_every_pass() -> None:
    data = tiny_data().make()
    first, second = list(data.train_dataloader()), list(data.train_dataloader())
    sizes = [len(b["media"]) for b in first]
    # Five examples in twos, then five more: no batch mixes two segments.
    assert sizes == [2, 2, 1, 2, 2, 1]
    assert [b["media"].shape[1] for b in first] == [LENGTH] * 3 + [LENGTH - 2] * 3
    for one, other in zip(first, second, strict=True):
        assert torch.equal(one["media"], other["media"])
    media = torch.cat([b["media"] for b in first[:3]])
    assert torch.equal(media, data.train[0]["inputs"])
    test = list(data.eval_dataloader())
    assert [len(b["label"]) for b in test] == [3, 1]
    assert torch.equal(torch.cat([b["label"] for b in test]), data.test[0]["labels"])


def test_batches_of_no_segment_are_none() -> None:
    assert len(SegmentBatches([], batch_size=2)) == 0


def test_every_pass_draws_one_seed_from_torch_s_generator() -> None:
    """Their ``DataLoader``'s ``iter`` draws a seed; the dropout masks follow it."""
    data = tiny_data().make()
    for loader in (data.train_dataloader(), data.eval_dataloader()):
        torch.manual_seed(0)
        iter(loader)
        after = torch.get_rng_state()
        torch.manual_seed(0)
        torch.empty((), dtype=torch.int64).random_()
        assert torch.equal(torch.get_rng_state(), after)


def test_the_state_round_trips_the_pass_count() -> None:
    data = tiny_data().make()
    data.timer_epoch.global_count = 2
    restored = tiny_data().make()
    restored.load_state_dict(data.state_dict())
    assert restored.timer_epoch.global_count == 2


def _record(config: Mqar.Config) -> dict[str, torch.Tensor]:
    data = config.make()
    record: dict[str, torch.Tensor] = {}
    for split, loader in (
        ("train", data.train_dataloader()),
        ("test", data.eval_dataloader()),
    ):
        for index, batch in enumerate(loader):
            record[f"{split}/{index}/media"] = batch["media"]
            record[f"{split}/{index}/label"] = batch["label"]
    return record


def test_every_batch_matches_the_golden() -> None:
    """Pin OUR examples, labels, and batches on tiny segments, bit for bit.

    Minted from this code after ``scripts/zoology_parity.py`` proved every
    example and batch of exp000 equal to Zoology's; this compares with that
    snapshot only.
    """
    assert_tensor_golden(_CWD / "testdata" / "data.pt", _record(tiny_data()))


def test_the_data_golden_detects_another_seed() -> None:
    config = tiny_data()
    config.seed = 124
    with expect_golden_mismatch("train/0/media"):
        assert_tensor_golden(_CWD / "testdata" / "data.pt", _record(config))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
