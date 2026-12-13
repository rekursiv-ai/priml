from __future__ import annotations

from pathlib import Path

import json

from treekle import ReadError

import pytest

from priml.baselines.longmemeval.data import LongMemEval
from priml.baselines.longmemeval.testing import tiny_instances


def test_the_default_path_is_the_staged_m_file() -> None:
    final = LongMemEval.Config().finalize()
    assert final.path == Path(
        "/opt/scratch/datasets/longmemeval/longmemeval/longmemeval_m",
    )


def test_a_file_is_read_whole_in_order(tmp_path: Path) -> None:
    path = tmp_path / "longmemeval_x.json"
    path.write_text(json.dumps(tiny_instances()))
    config = LongMemEval.Config()
    config.base_dir = tmp_path
    config.path = "/longmemeval_x.json"
    data = config.make()
    assert data.path == path
    assert data.instances == tiny_instances()
    assert data.instances[1]["answer"] == 3


def test_a_malformed_instance_is_refused(tmp_path: Path) -> None:
    text = json.dumps(tiny_instances())
    path = tmp_path / "bad.json"
    path.write_text(text.replace('"has_answer": true', '"has_answer": "yes"', 1))
    config = LongMemEval.Config()
    config.base_dir = None
    config.path = path
    with pytest.raises(ReadError):
        config.make()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
