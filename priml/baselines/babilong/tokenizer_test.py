"""Tests for GPT-2's tokenizer as BABILong calls it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

from priml.baselines.babilong.tokenizer import Gpt2Tokenizer, clean_up_tokenization


if TYPE_CHECKING:
    from pathlib import Path


def byte_level_tokenizer(path: Path) -> Gpt2Tokenizer:
    """Return a byte-level tokenizer, GPT-2's design with a tiny vocabulary.

    Args:
      path: Where its ``tokenizer.json`` is written.

    Returns:
      tokenizer: One id per byte, through :class:`Gpt2Tokenizer`.

    """
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    model = models.BPE(vocab={c: i for i, c in enumerate(sorted(alphabet))}, merges=[])
    backend = Tokenizer(model)
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(path))
    return Gpt2Tokenizer(Gpt2Tokenizer.Config(path=path))


def test_ids_round_trip_and_decode_cleans_up_spaces(tmp_path: Path) -> None:
    tokenizer = byte_level_tokenizer(tmp_path / "tokenizer.json")
    ids = tokenizer.encode(" Mary went back . Is she ?")
    assert len(ids) == len(" Mary went back . Is she ?")
    assert tokenizer.decode(ids) == " Mary went back. Is she?"


def test_no_special_token_is_added_and_none_is_skipped(tmp_path: Path) -> None:
    """GPT-2's file adds none, so a tokenizer adding a BOS shows the flags hold."""
    plain = byte_level_tokenizer(tmp_path / "plain.json").encode("ab")
    backend = Tokenizer.from_file(str(tmp_path / "plain.json"))
    backend.add_special_tokens(["<s>"])
    bos = backend.token_to_id("<s>")
    assert bos is not None
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A",
        special_tokens=[("<s>", bos)],
    )
    backend.save(str(tmp_path / "bos.json"))
    with_bos = Gpt2Tokenizer(Gpt2Tokenizer.Config(path=tmp_path / "bos.json"))
    assert backend.encode("ab").ids == [bos, *plain]
    assert with_bos.encode("ab") == plain
    assert with_bos.decode([bos, *plain]) == "<s>ab"


def test_cleanup_replaces_each_artifact_in_order() -> None:
    assert clean_up_tokenization("a . b ? c ! d , e ' f") == "a. b? c! d, e'f"
    assert clean_up_tokenization("is n't I 'm it 's we 've they 're") == (
        "isn't I'm it's we've they're"
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
