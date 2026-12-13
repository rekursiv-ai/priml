"""GPT-2's tokenizer as BABILong's ``create_tasks.py`` calls it.

booydar/babilong ``data/create_tasks.py`` (commit
7a6efee29f5cac03c3c410e6799c80fd2ffe3610, Apache-2.0) measures every length
in GPT-2 tokens through ``AutoTokenizer.from_pretrained('gpt2')`` under
``transformers`` 4.44.2, its pinned version. That is a fast tokenizer: its
ids are the ``tokenizers`` model's, special tokens never added, and its
decode is the model's decode followed by ``clean_up_tokenization``, which
4.44.2 applies by default (``transformers`` 5 no longer does, so the
cleanup is named here rather than inherited).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from configgle import Fig
from tokenizers import Tokenizer


if TYPE_CHECKING:
    from collections.abc import Sequence


class TextTokenizer(Protocol):
    """Text to token ids and back."""

    def encode(self, text: str) -> list[int]:
        """Return the ids of ``text``, no special token added."""
        ...

    def decode(self, ids: Sequence[int]) -> str:
        """Return the text of ``ids``."""
        ...


class Gpt2Tokenizer:
    """GPT-2's ``tokenizer.json``, decoding with ``transformers`` 4.44.2's cleanup."""

    class Config(Fig["Gpt2Tokenizer"]):
        """Where the tokenizer file is."""

        path: str | Path = "/opt/scratch/datasets/babilong/gpt2/tokenizer.json"
        """GPT-2's ``tokenizer.json``, staged by ``scripts/prepare_data.py``."""

    def __init__(self, config: Config) -> None:
        self.tokenizer = Tokenizer.from_file(str(config.path))

    def encode(self, text: str) -> list[int]:
        """Return the ids of ``text``, as ``tokenizer.encode(text, add_special_tokens=False)``."""
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int]) -> str:
        """Return the text of ``ids``, as ``batch_decode`` returns it."""
        return clean_up_tokenization(
            self.tokenizer.decode(list(ids), skip_special_tokens=False),
        )


def clean_up_tokenization(text: str) -> str:
    """Remove the spaces GPT-2 decodes before punctuation and contractions.

    ``PreTrainedTokenizerBase.clean_up_tokenization`` of ``transformers`` 4.44.2
    (Apache-2.0), replacement for replacement and in its order.

    Args:
      text: Decoded text.

    Returns:
      cleaned: ``text`` with each artifact replaced.

    """
    return (
        text.replace(" .", ".")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" ,", ",")
        .replace(" ' ", "'")
        .replace(" n't", "n't")
        .replace(" 'm", "'m")
        .replace(" 's", "'s")
        .replace(" 've", "'ve")
        .replace(" 're", "'re")
    )
