"""The smoke corpora: synthetic stand-ins for every corpus RULER reads.

``testdata/smoke`` holds them, with a whitespace word-level tokenizer, so
every task generates in seconds with no staged data; tests and
``scripts/ruler_parity.py --smoke`` read them through :func:`smoke_corpora`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import itertools
import json
import shutil


_CWD: Final[Path] = Path(__file__).resolve().parent

SMOKE: Final[Path] = _CWD / "testdata" / "smoke"
"""Synthetic corpora and a whitespace tokenizer, as stored."""


def smoke_corpora(directory: Path) -> Path:
    """Copy ``testdata/smoke`` to ``directory`` and add its ``english_words.json``.

    The cwe task renders 4,096 words to size a word, so its English list needs
    more entries than the 32,768-byte testdata ceiling holds: it is built here,
    4,200 consonant-vowel-consonant-vowel words in order, keyed by position.

    Args:
      directory: Where the corpora go; created if absent.

    Returns:
      directory: The same path, for a config's ``working_dir``.

    """
    shutil.copytree(SMOKE, directory, dirs_exist_ok=True)
    consonants = "bcdfghjklmnpqrstvwxz"
    shapes = itertools.product(consonants, "aeiou", consonants, "aeiou")
    words = ["".join(shape) for shape in itertools.islice(shapes, 4200)]
    (directory / "english_words.json").write_text(
        json.dumps({str(i): word for i, word in enumerate(words)}) + "\n",
    )
    return directory
