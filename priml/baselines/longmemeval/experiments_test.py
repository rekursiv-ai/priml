from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from priml.baselines.longmemeval import experiments
from priml.baselines.longmemeval.chat import SagentChat
from priml.baselines.longmemeval.reader import EncodingBudget, ReaderPrompt
from priml.baselines.longmemeval.retrieval import Bm25
from priml.baselines.longmemeval.values import Sessions, Turns
from priml.testing.golden import assert_pprint_golden


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.longmemeval.benchmark import Benchmark


@pytest.mark.parametrize(
    ("name", "factory"),
    [
        ("exp000", experiments.exp000),
        ("exp001", experiments.exp001),
        ("exp002", experiments.exp002),
        ("exp_smoke", experiments.exp_smoke),
    ],
)
def test_config_pprint(
    name: str,
    factory: Callable[[], Benchmark.Config],
    regenerate_golden: bool,
) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=name,
        config=factory(),
    )


def test_exp000_is_bm25_over_sessions_of_m() -> None:
    final = experiments.exp000().finalize()
    assert isinstance(final.values, Sessions.Config)
    assert isinstance(final.retriever, Bm25.Config)
    assert str(final.dataset.path).endswith("longmemeval/longmemeval_m")
    assert final.reader is None
    assert final.judge is None


def test_each_fork_changes_one_thing() -> None:
    base = experiments.exp000()
    fork = experiments.exp001()
    assert isinstance(fork.values, Turns.Config)
    fork.values = Sessions.Config()
    fork.experiment_name = "exp000"
    assert fork == base
    smoke = experiments.exp_smoke()
    smoke.dataset.path = base.dataset.path
    smoke.experiment_name = "exp000"
    assert smoke == base


def test_exp002_reads_s_with_gpt_4o_and_judges_it() -> None:
    fork = experiments.exp002()
    assert str(fork.dataset.path).endswith("longmemeval/longmemeval_s")
    assert isinstance(fork.judge, SagentChat.Config)
    assert isinstance(fork.reader, ReaderPrompt.Config)
    assert isinstance(fork.reader.reader, SagentChat.Config)
    assert fork.reader.model == fork.judge.model == fork.reader.reader.model
    assert isinstance(fork.reader.truncation, EncodingBudget.Config)
    assert fork.reader.truncation.max_tokens == 128_000 - 800 - 1_000
    fork.dataset.path = experiments.exp000().dataset.path
    fork.reader = fork.judge = None
    fork.experiment_name = "exp000"
    assert fork == experiments.exp000()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
