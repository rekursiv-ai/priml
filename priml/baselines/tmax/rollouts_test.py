"""Tests for the TMax artifact and packing seam."""

from __future__ import annotations

from pathlib import Path
from typing import Final, cast

import dataclasses
import gzip
import json

from treekle import ReadError, json_loads

import pytest
import torch

from priml.baselines.tmax.rollouts import (
    RolloutRecord,
    group_advantages,
    pack_rollouts,
    read_rollout_records,
    segment_positions,
)
from priml.math.advantage import centered_group_advantage
from priml.testing.bfb import host_agnostic_numerics


_CWD: Final[Path] = Path(__file__).resolve().parent
ROOT = _CWD


def _published_payload() -> dict[str, object]:
    """Return the first released rollout record, decoded."""
    packed = (ROOT / "testdata" / "recorded_rollout.jsonl.gz").read_bytes()
    return json_loads(
        gzip.decompress(packed).decode().splitlines()[0],
        dict[str, object],
    )


def _read_written(tmp_path: Path, payload: dict[str, object]) -> list[RolloutRecord]:
    """Write and parse one temporary rollout record."""
    path = tmp_path / "rollouts.jsonl"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return read_rollout_records(path)


def _record(*, mask: tuple[int, ...] | None = (1, 0)) -> RolloutRecord:
    """Return a small rollout record for packing tests."""
    return RolloutRecord(
        step=1,
        sample_idx=0,
        prompt_idx=0,
        prompt_tokens=(1, 2),
        response_tokens=(3, 4),
        logprobs=(-0.2, -0.4),
        reward=1.0,
        finish_reason="stop",
        tool_mask=mask,
    )


def test_group_advantages_matches_the_recorded_advantage_fixture() -> None:
    """Centered advantages reproduce the published fixture exactly."""
    payload = json_loads(
        (ROOT / "testdata" / "recorded_advantages.json").read_text(),
        dict[str, object],
    )
    groups = cast(list[dict[str, object]], payload["groups"])
    group = groups[0]
    actual = group_advantages(
        cast(list[float], group["reward"]),
        num_samples_per_prompt=cast(int, payload["num_samples_per_prompt_rollout"]),
        advantage_fn=centered_group_advantage,
    )
    torch.testing.assert_close(actual, torch.tensor(group["advantage"]))


def test_packing_keeps_tool_mask_and_shifts_nothing_early() -> None:
    """Every per-token field of a row stays aligned with its own rollout."""
    padded = dataclasses.replace(
        _record(mask=(0, 1, 1)),
        step=3,
        sample_idx=9,
        prompt_tokens=(5,),
        response_tokens=(6, 0, 7),
        logprobs=(-0.5, -0.9, -0.75),
    )
    [row] = pack_rollouts(
        [_record(mask=(1, 0)), _unanswered_record(), padded],
        advantages=torch.tensor([0.5, 0.25, -0.5]),
        pack_length=10,
        pad_token_id=0,
        mask_tool_use=True,
    )
    assert row.query_responses.tolist() == [1, 2, 3, 4, 8, 5, 6, 7]
    assert row.response_mask.tolist() == [0, 0, 1, 0, 0, 0, 0, 3]
    assert row.prompt_mask.tolist() == [1, 1, 0, 0, 1, 1, 0, 0]
    assert row.attention_mask.tolist() == [1, 1, 1, 1, 2, 3, 3, 3]
    assert row.position_ids.tolist() == [0, 1, 2, 3, 0, 0, 1, 2]
    assert row.rollout_sample_ids.tolist() == [0, 0, 0, 0, 7, 9, 9, 9]
    assert row.model_steps.tolist() == [1, 1, 1, 1, 2, 3, 3, 3]
    assert row.dones.tolist() == [0, 0, 0, 1, 2, 0, 0, 3]
    assert row.advantages.tolist() == [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, -0.5]
    nan = float("nan")
    torch.testing.assert_close(
        row.vllm_logprobs,
        torch.tensor([nan, nan, -0.2, -0.4, nan, nan, -0.5, -0.75]),
        equal_nan=True,
    )
    assert row.num_actions == 4
    assert row.packed_seq_lens == (4, 1, 3)
    assert row.original_responses == ((3, 4), (), (6, 7))


def _unanswered_record() -> RolloutRecord:
    """Return a one-token prompt whose response is empty."""
    return dataclasses.replace(
        _record(mask=()),
        step=2,
        sample_idx=7,
        prompt_tokens=(8,),
        response_tokens=(),
        logprobs=(),
    )


def test_packing_without_masking_trains_on_every_response_token() -> None:
    """The row is float32 whatever the ambient default dtype."""
    with host_agnostic_numerics():
        [row] = pack_rollouts(
            [_record(mask=None)],
            advantages=torch.tensor([0.5]),
            pack_length=10,
            pad_token_id=0,
            mask_tool_use=False,
        )
    assert row.response_mask.tolist() == [0, 0, 1, 1]
    assert row.advantages.dtype == row.vllm_logprobs.dtype == torch.float32


def test_packing_rejects_logprobs_that_do_not_cover_the_response() -> None:
    record = dataclasses.replace(_record(), logprobs=(-0.2,))
    with pytest.raises(ValueError, match="shorter"):
        pack_rollouts(
            [record],
            advantages=torch.tensor([1.0]),
            pack_length=10,
            pad_token_id=0,
        )


def test_segment_positions_restart_in_each_segment_on_its_device() -> None:
    segments = torch.tensor([1, 1, 2, 3, 3, 3], dtype=torch.int32)
    with torch.device("meta"):
        positions = segment_positions(segments)
    assert positions.tolist() == [0, 1, 0, 0, 1, 2]
    assert positions.dtype == torch.int64


def test_packing_refuses_published_records_without_tool_masks(
    recorded_rollout: Path,
) -> None:
    """Refuse tool masking when a published record has no tool mask."""
    record = read_rollout_records(recorded_rollout)[0]
    assert record.tool_mask is None
    with pytest.raises(ValueError, match="tool_mask"):
        pack_rollouts(
            [record],
            advantages=torch.tensor([record.reward]),
            pack_length=100_000,
            pad_token_id=0,
        )


def test_published_record_is_read_without_rewriting_its_schema(
    recorded_rollout: Path,
) -> None:
    """Parse the published shard without renaming or remapping fields."""
    record = read_rollout_records(recorded_rollout)[0]
    assert len(record.prompt_tokens) == 1_484
    assert len(record.response_tokens) == len(record.logprobs) == 1_370
    assert record.step == 91
    assert record.sample_idx == 216


def test_records_without_logprobs_are_refused(tmp_path: Path) -> None:
    """Require saved generation log probabilities for the DPPO ratio."""
    payload = _published_payload()
    del payload["logprobs"]
    with pytest.raises(ValueError, match="logprobs"):
        _read_written(tmp_path, payload)


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    """Treat a shard containing only blank lines as empty."""
    path = tmp_path / "rollouts.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    assert read_rollout_records(path) == []


def test_a_record_after_a_blank_line_is_read_whole(tmp_path: Path) -> None:
    payload: dict[str, object] = {
        "step": 4,
        "sample_idx": 5,
        "prompt_idx": 6,
        "prompt_tokens": [1, 2],
        "response_tokens": [3, 4],
        "logprobs": [-0.5, -0.25],
        "reward": 1,
        "finish_reason": "length",
        "tool_mask": [1, 0],
    }
    path = tmp_path / "rollouts.jsonl"
    path.write_text("\n" + json.dumps(payload) + "\n", encoding="utf-8")
    assert read_rollout_records(path) == [
        RolloutRecord(
            step=4,
            sample_idx=5,
            prompt_idx=6,
            prompt_tokens=(1, 2),
            response_tokens=(3, 4),
            logprobs=(-0.5, -0.25),
            reward=1.0,
            finish_reason="length",
            tool_mask=(1, 0),
            advantage=None,
        ),
    ]


def test_a_line_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "rollouts.jsonl"
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ReadError):
        read_rollout_records(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("step", "x"),
        ("prompt_idx", "x"),
        ("prompt_tokens", ["x"]),
        ("prompt_tokens", 5),
        ("response_tokens", 5),
        ("logprobs", ["x"]),
        ("logprobs", 5),
        ("tool_mask", ["x"]),
    ],
)
def test_a_malformed_field_names_its_line_and_field(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    payload = _published_payload()
    payload[field] = value
    with pytest.raises(ValueError, match=rf"rollouts\.jsonl:1: {field}"):
        _read_written(tmp_path, payload)


def test_a_logprob_count_mismatch_is_refused(tmp_path: Path) -> None:
    """Require one saved log probability for every response token."""
    payload = _published_payload()
    payload["logprobs"] = [0.0]
    with pytest.raises(ValueError, match="logprobs for"):
        _read_written(tmp_path, payload)


def test_a_tool_mask_length_mismatch_is_refused(tmp_path: Path) -> None:
    """Require one tool-mask value for every response token."""
    payload = _published_payload()
    payload["tool_mask"] = [1]
    with pytest.raises(ValueError, match="tool-mask values"):
        _read_written(tmp_path, payload)


def test_a_non_array_field_is_refused(tmp_path: Path) -> None:
    """Name the field when an expected JSON array is a scalar."""
    payload = _published_payload()
    payload["response_tokens"] = 5
    with pytest.raises(ValueError, match=r"response_tokens: expected a JSON array"):
        _read_written(tmp_path, payload)


def test_a_non_numeric_response_token_is_refused(tmp_path: Path) -> None:
    """Report the exact position of a non-integer response token."""
    payload = _published_payload()
    payload["response_tokens"] = ["x"] * len(
        cast(list[object], payload["response_tokens"]),
    )
    with pytest.raises(ValueError, match=r"response_tokens\[0\].*integer"):
        _read_written(tmp_path, payload)


@pytest.mark.parametrize("value", [True, 1.5, float("nan"), float("inf")])
def test_integer_fields_reject_inexact_values(tmp_path: Path, value: object) -> None:
    """Reject values that cannot represent an exact integer field."""
    payload = _published_payload()
    payload["sample_idx"] = value
    with pytest.raises(ValueError, match=r"rollouts.jsonl:1: sample_idx.*integer"):
        _read_written(tmp_path, payload)


def test_integer_fields_accept_integral_floats_and_preserve_large_ints(
    tmp_path: Path,
) -> None:
    """Accept integral floats without narrowing large integer IDs."""
    payload = _published_payload()
    payload["step"] = 3.0
    payload["sample_idx"] = 2**63 + 1
    record = _read_written(tmp_path, payload)[0]
    assert record.step == 3
    assert record.sample_idx == 2**63 + 1


@pytest.mark.parametrize(
    ("field", "value"),
    [("reward", True), ("reward", float("nan")), ("advantage", float("inf"))],
)
def test_floating_fields_reject_bool_and_nonfinite(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    """Reject booleans and non-finite rewards or advantages."""
    payload = _published_payload()
    payload[field] = value
    with pytest.raises(ValueError, match=rf"rollouts.jsonl:1: {field}.*finite"):
        _read_written(tmp_path, payload)


def test_float_array_errors_include_the_index(tmp_path: Path) -> None:
    """Include the bad array index in numeric parsing errors."""
    payload = _published_payload()
    logprobs = cast(list[object], payload["logprobs"])
    logprobs[2] = float("-inf")
    with pytest.raises(ValueError, match=r"logprobs\[2\].*finite"):
        _read_written(tmp_path, payload)


def test_group_advantages_rejects_a_non_positive_group_size() -> None:
    """Require at least one sample in an advantage group."""
    with pytest.raises(ValueError, match="must be positive"):
        group_advantages([1.0], num_samples_per_prompt=0)


def test_a_group_of_one_has_no_advantage_and_whole_rewards_stay_float32() -> None:
    """Whole-number rewards arrive as Python ints; the baseline still averages."""
    advantages = group_advantages([1, 0], num_samples_per_prompt=1)
    assert advantages.tolist() == [0.0, 0.0]
    assert advantages.dtype == torch.float32


def test_group_advantages_rejects_a_partial_group() -> None:
    """Reject an incomplete prompt group."""
    with pytest.raises(ValueError, match="whole number of groups"):
        group_advantages([1.0, 2.0, 3.0], num_samples_per_prompt=2)


def test_group_advantages_applies_the_injected_baseline_per_group() -> None:
    """The baseline sees ``[groups, samples]`` and its output is flattened."""
    advantages = group_advantages(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        num_samples_per_prompt=3,
        advantage_fn=lambda grouped: grouped - grouped[:, :1],
    )
    torch.testing.assert_close(advantages, torch.tensor([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]))


def test_packing_rejects_a_mismatched_advantage_count() -> None:
    """Require exactly one advantage for every rollout record."""
    with pytest.raises(ValueError, match="advantages for"):
        pack_rollouts(
            [_record()],
            advantages=torch.tensor([1.0, 2.0]),
            pack_length=10,
            pad_token_id=0,
            mask_tool_use=False,
        )


def test_packing_rejects_a_non_positive_min_num_batches() -> None:
    """Require a positive minimum number of packed rows."""
    with pytest.raises(ValueError, match="min_num_batches must be positive"):
        pack_rollouts(
            [_record()],
            advantages=torch.tensor([1.0]),
            pack_length=10,
            pad_token_id=0,
            mask_tool_use=False,
            min_num_batches=0,
        )


def test_min_num_batches_shrinks_the_effective_pack_length() -> None:
    """More rows than the token budget allows forces the rollouts apart."""
    rows = pack_rollouts(
        [_record(), _record()],
        advantages=torch.tensor([1.0, 1.0]),
        pack_length=100,
        pad_token_id=0,
        mask_tool_use=False,
        min_num_batches=4,
    )
    assert len(rows) == 2


@pytest.mark.parametrize(
    ("response", "expected"),
    [((3, 0), [(2, 2), (2, 2)]), ((0, 0), [(1, 1), (1, 1)])],
    ids=["eight-tokens", "four-tokens"],
)
def test_min_num_batches_splits_the_kept_tokens_evenly(
    response: tuple[int, ...],
    expected: list[tuple[int, ...]],
) -> None:
    """Padding never counts toward a row, and a row fills to its budget."""
    record = dataclasses.replace(
        _record(),
        prompt_tokens=(1,),
        response_tokens=response,
    )
    rows = pack_rollouts(
        [record] * 4,
        advantages=torch.zeros(4),
        pack_length=100,
        pad_token_id=0,
        min_num_batches=2,
    )
    assert [row.packed_seq_lens for row in rows] == expected


def test_the_smallest_row_budget_is_one_token() -> None:
    rows = pack_rollouts(
        [_unanswered_record()] * 2,
        advantages=torch.zeros(2),
        pack_length=100,
        pad_token_id=0,
        min_num_batches=2,
    )
    assert [row.packed_seq_lens for row in rows] == [(1,), (1,)]


def test_packing_refuses_a_padded_prompt() -> None:
    """Refuse a rollout artifact containing a padded prompt."""
    record = RolloutRecord(
        step=1,
        sample_idx=0,
        prompt_idx=0,
        prompt_tokens=(1, 0),
        response_tokens=(3,),
        logprobs=(-0.2,),
        reward=1.0,
        finish_reason="stop",
        tool_mask=(1,),
    )
    with pytest.raises(ValueError, match="prompt contains pad token"):
        pack_rollouts(
            [record],
            advantages=torch.tensor([1.0]),
            pack_length=10,
            pad_token_id=0,
            mask_tool_use=False,
        )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
