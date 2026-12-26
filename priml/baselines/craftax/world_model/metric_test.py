"""Check Craftax bits per byte, its per-target NLL, and the zstd reference."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, cast, override

import math

from configgle import Fig
from torch import nn

import pytest
import torch
import torch.distributed as dist

from priml.baselines.craftax.world_model.batch import (
    Kind,
    PackedBatch,
    Segment,
    pack_windows,
)
from priml.baselines.craftax.world_model.data import _pad_counts
from priml.baselines.craftax.world_model.loss import cross_entropy
from priml.baselines.craftax.world_model.metric import (
    MODALITIES,
    ZSTD_LEVEL,
    CraftaxBitsPerByte,
    NanochatSeries,
    _all_reduce,
    canonical_records,
    counted_nll,
    craftax_target_nll,
)
from priml.baselines.craftax.world_model.schema import FrameSchema, craftax_schema
from priml.baselines.craftax.world_model.testing import small_schema, tiny_model
from priml.lib import zstd_compat
from priml.testing.devices import fake_accelerator
from priml.train.tracker import AsyncTracker, FileTracker


RECORD: int = 1 + 152
"""Columns of one job's record: the action, then its 152 local slots."""

WINDOW: tuple[int, int] = (1, 7)
"""One packed window's ``[B, t_g]``: ``update`` takes a stratum and a weight per
position, and ``_one_episode`` packs one window of 7."""

_METRIC_DIST: Final = "priml.baselines.craftax.world_model.metric.dist"
"""The collective the metric's sums cross ranks through, as ``monkeypatch`` names it."""


def _segment(
    decisions: int,
    *,
    frames: int,
    starts: bool,
    terminal: bool,
    schema: FrameSchema | None = None,
) -> Segment:
    schema = schema or craftax_schema()
    generator = torch.Generator().manual_seed(decisions + 10 * frames)
    cells = torch.stack(
        [
            torch.randint(
                0,
                field.valid,
                (frames, schema.cell_slots),
                generator=generator,
            )
            for field in schema.cell_fields
        ],
        dim=-1,
    )
    aux = torch.stack(
        [
            torch.randint(low - 155, high - 154, (frames,), generator=generator)
            for low, high in schema.scalar_ranges
        ],
        dim=-1,
    )
    done = torch.zeros(decisions, dtype=torch.bool)
    done[-1] = terminal
    return Segment(
        cells=cells.to(torch.uint8),
        aux=aux.to(torch.int16),
        actions=torch.randint(0, 43, (decisions,), generator=generator).byte(),
        reward=torch.randint(-1, 4, (decisions,), generator=generator).short(),
        done=done,
        starts_episode=starts,
    )


def _batch(schema: FrameSchema | None = None) -> PackedBatch:
    """Two windows: a start, a terminal, a mid-episode cut, and padding."""
    return pack_windows(
        [
            [
                _segment(3, frames=3, starts=True, terminal=True, schema=schema),
                _segment(4, frames=5, starts=True, terminal=False, schema=schema),
            ],
            [_segment(2, frames=3, starts=False, terminal=False, schema=schema)],
        ],
        t_g=16,
        s_max=4,
    )


def _one_episode(*, terminal: bool = False) -> PackedBatch:
    """Return a start and three decisions; without a terminal every frame exists."""
    frames = 3 if terminal else 4
    segment = _segment(3, frames=frames, starts=True, terminal=terminal)
    return pack_windows([[segment]], t_g=7, s_max=1)


def _ones(batch: PackedBatch) -> torch.Tensor:
    """Return one nat for every record column of every job."""
    return torch.ones(len(batch.job_at) * RECORD)


# The model-scoring checks run over the cut schema, whose records lay out as the full
# one's: the action, reward and done, then each cell and scalar.
def test_craftax_target_nll_is_the_models_scored_terms_per_job() -> None:
    schema = small_schema()
    model, batch = tiny_model(schema), _batch(schema)
    with torch.no_grad():
        record = craftax_target_nll(model, batch).view(len(batch.job_at), -1)
        loss = model(batch)
    board = 3 + schema.cell_slots
    assert record.shape[1] == 1 + schema.local_slots
    flat = craftax_target_nll(model, batch)
    assert torch.equal(flat, record.flatten())
    assert flat.shape == (len(batch.job_at) * (1 + schema.local_slots),)
    assert torch.allclose(record[:, 0].sum(), loss.nll["action"])
    assert torch.allclose(record[:, 1].sum(), loss.nll["reward"])
    assert torch.allclose(record[:, 2].sum(), loss.nll["done"])
    assert torch.allclose(record[:, 3:board].sum(), loss.nll["board"])
    assert torch.allclose(record[:, board:].sum(), loss.nll["hud"])


def test_craftax_target_nll_refuses_a_model_that_scores_no_targets() -> None:
    with pytest.raises(TypeError, match="Linear does not score packed targets"):
        craftax_target_nll(nn.Linear(2, 2), _batch(small_schema()))


def test_each_job_records_the_nll_of_its_own_action() -> None:
    model, batch = tiny_model(small_schema()), _batch(small_schema())
    with torch.no_grad():
        record = craftax_target_nll(model, batch).view(len(batch.job_at), -1)
        logits = model.logits(batch).action.flatten(0, 1)
    acts = ~batch.job_is_start
    at = batch.job_at[acts].long()
    expected = cross_entropy(logits[at - 1], batch.action.flatten()[at].long()).nll
    assert torch.allclose(record[acts, 0], expected)
    assert bool((record[~acts, 0] == 0).all())


def test_records_are_exactly_the_targets_the_loss_scores() -> None:
    schema = small_schema()
    model, batch = tiny_model(schema), _batch(schema)
    with torch.no_grad():
        terms = model.target_terms(batch, model.logits(batch))
    acts = ~batch.job_is_start
    kind = batch.kind.flatten()
    scored_action = terms["action"][1].flatten()
    assert torch.equal(scored_action.nonzero().flatten() + 1, batch.job_at[acts].long())
    assert bool((kind[batch.job_at[acts].long()] == Kind.ACT).all())
    assert torch.equal(terms["reward"][1], acts)
    assert torch.equal(terms["done"][1], acts)
    has_next = batch.job_next >= 0
    board, hud = schema.cell_slots, len(schema.scalar_ranges)
    assert torch.equal(terms["board"][1], has_next[:, None].expand(-1, board))
    assert torch.equal(terms["hud"][1], has_next[:, None].expand(-1, hud))


def test_a_full_decision_is_898_bytes() -> None:
    batch = _one_episode()
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(_ones(batch), media=batch, stratum=torch.zeros(WINDOW).long())
    targets = 3 * 3 + 4 * 150
    assert targets / (math.log(2) * metric.compute()["bpb"]) == pytest.approx(
        894 + 3 * 898,
    )
    assert len(canonical_records(batch)) == 894 + 3 * 898


def test_a_metric_built_and_restored_under_another_device_scores_on_the_host() -> None:
    """The loop builds metrics under its runtime's device; ``meta`` stands in."""
    batch = _one_episode()
    with torch.device("meta"):
        metric = CraftaxBitsPerByte.Config().make()
        restored = CraftaxBitsPerByte.Config().make()
    nll, stratum = _ones(batch), torch.zeros(WINDOW).long()
    with torch.device("meta"):
        metric.update(nll, media=batch, stratum=stratum)
        restored.load_state_dict(metric.state_dict())
    expected = CraftaxBitsPerByte.Config().make()
    expected.update(nll, media=batch, stratum=stratum)
    expected.measure_reference = False
    assert metric.compute() == expected.compute()
    assert restored.state_dict() == expected.state_dict()
    for sums in (metric, restored):
        for tensor in (
            sums.natural_decisions,
            sums.reference,
            sums.nats,
            sums.bytes,
            sums.decisions,
        ):
            assert (tensor.device.type, tensor.dtype) == ("cpu", torch.float64)


def test_the_metric_waits_for_its_batch_to_reach_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copies: list[tuple[torch.device, bool]] = []
    move = PackedBatch.to

    def noting(
        batch: PackedBatch,
        device: torch.device,
        *,
        non_blocking: bool = True,
    ) -> PackedBatch:
        copies.append((device, non_blocking))
        return move(batch, device, non_blocking=non_blocking)

    monkeypatch.setattr(PackedBatch, "to", noting)
    batch = _one_episode()
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(_ones(batch), media=batch, stratum=torch.zeros(WINDOW).long())
    assert copies == [(torch.device("cpu"), False)]


def test_a_later_evaluation_measures_no_second_reference() -> None:
    batch, stratum = _one_episode(), torch.zeros(WINDOW).long()
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(_ones(batch), media=batch, stratum=stratum)
    first = metric.compute()
    metric.reset()
    metric.update(_ones(batch), media=batch, stratum=stratum)
    assert metric.reference[1] == len(canonical_records(batch))
    assert metric.compute() == first


def test_a_weight_far_below_one_scales_no_ratio() -> None:
    batch, stratum = _one_episode(), torch.zeros(WINDOW).long()
    results: list[dict[str, float]] = []
    for scale in (1.0, 1e-6):
        metric = CraftaxBitsPerByte.Config().make()
        metric.update(
            _ones(batch),
            media=batch,
            stratum=stratum,
            weight=torch.full(WINDOW, scale, dtype=torch.float64),
        )
        results.append(metric.compute())
    assert results[1] == pytest.approx(results[0])


def test_a_stratum_without_decisions_leaves_the_natural_mix() -> None:
    batch = _one_episode()
    metric = CraftaxBitsPerByte.Config().make()
    natural = torch.zeros(27, dtype=torch.float64)
    natural[0], natural[7] = 6, 5
    metric.natural_decisions = natural
    stratum = torch.tensor([[7, 0, 0, 0, 0, 0, 0]])
    metric.update(_ones(batch), media=batch, stratum=stratum)
    result = metric.compute()
    assert result["nats_per_decision_natural"] == pytest.approx(153)
    assert result["bpb_natural"] == pytest.approx(153 / (math.log(2) * 898))


def test_bits_per_byte_divides_nats_by_canonical_bytes() -> None:
    batch = _one_episode()
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(_ones(batch), media=batch, stratum=torch.zeros(WINDOW).long())
    result = metric.compute()
    targets = 3 * 3 + 4 * 150
    bits = math.log(2)
    assert result["bpb"] == pytest.approx(targets / (bits * (894 + 3 * 898)))
    assert result["bpb/board"] == pytest.approx(4 * 99 / (bits * 4 * 792))
    assert result["bpb/hud"] == pytest.approx(1 / (2 * bits))
    assert result["bpb/action"] == pytest.approx(1 / bits)
    assert result["bpb/reward"] == pytest.approx(1 / (2 * bits))
    assert result["bpb/done"] == pytest.approx(1 / bits)
    assert result["nats_per_decision"] == pytest.approx(targets / 3)
    assert "bpb_natural" not in result


def test_a_terminal_decision_scores_no_next_frame() -> None:
    batch = _one_episode(terminal=True)
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(_ones(batch), media=batch, stratum=torch.zeros(WINDOW).long())
    targets = 3 * 3 + 3 * 150
    expected = targets / (math.log(2) * (3 * 894 + 3 * 4))
    assert metric.compute()["bpb"] == pytest.approx(expected)


def test_canonical_records_hold_action_reward_and_done_bytes() -> None:
    batch = _one_episode(terminal=True)
    data = canonical_records(batch)
    assert len(data) == 3 * 894 + 3 * 4
    acts = (~batch.job_is_start).nonzero().flatten()
    heads = [data[894:898], data[2 * 894 + 4 : 2 * 894 + 8], data[-4:]]
    for job, head in zip(cast(Sequence[int], acts.tolist()), heads, strict=True):
        action = int(batch.action.flatten()[batch.job_at[job]])
        reward = int(batch.job_reward[job])
        done = int(batch.job_done[job])
        assert head == bytes([action]) + reward.to_bytes(2, "little", signed=True) + (
            bytes([done])
        )
    assert data[-1] == 1


def test_canonical_records_hold_each_jobs_head_then_the_frame_it_generates() -> None:
    batch = _batch()
    expected = bytearray()
    for job, at in enumerate(cast(Sequence[int], batch.job_at.tolist())):
        if not batch.job_is_start[job]:
            expected += bytes([int(batch.action.flatten()[at])])
            expected += int(batch.job_reward[job]).to_bytes(2, "little", signed=True)
            expected += bytes([int(batch.job_done[job])])
        frame = int(batch.job_next[job])
        if frame >= 0:
            expected += batch.cells[frame].numpy().tobytes()
            expected += batch.aux[frame].numpy().astype("<i2").tobytes()
    assert canonical_records(batch) == bytes(expected)


def test_strata_split_by_floor_and_by_event() -> None:
    batch = _one_episode()
    # The start and the first decision (positions 0-2) are floor 0 pre_death,
    # stratum 1; the two later decisions floor 1 ordinary, stratum 5.
    stratum = torch.tensor([[1, 1, 1, 5, 5, 5, 5]])
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(_ones(batch), media=batch, stratum=stratum)
    result = metric.compute()
    bits = math.log(2)
    first = (150 + 153) / (bits * (894 + 898))
    later = 2 * 153 / (bits * 2 * 898)
    assert result["bpb/floor_0"] == pytest.approx(first)
    assert result["bpb/pre_death"] == pytest.approx(first)
    assert result["bpb/floor_1"] == pytest.approx(later)
    assert result["bpb/ordinary"] == pytest.approx(later)
    assert "bpb/floor_2" not in result
    assert "bpb/entry" not in result


def test_each_target_counts_under_its_decisions_stratum() -> None:
    batch = _one_episode()
    stratum = torch.tensor([[0, 0, 0, 4, 4, 7, 7]])
    nll = torch.zeros(len(batch.job_at), RECORD)
    nll[:, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(nll.flatten(), media=batch, stratum=stratum)
    action = MODALITIES.index("action")
    assert metric.nats[action, [0, 4, 7]].tolist() == [1.0, 2.0, 3.0]
    assert metric.bytes[action, [0, 4, 7]].tolist() == [1.0, 1.0, 1.0]
    assert metric.decisions[[0, 4, 7]].tolist() == [1.0, 1.0, 1.0]


def test_a_start_mid_row_counts_under_its_own_episodes_stratum() -> None:
    batch = _batch()
    assert batch.kind[0, 6] == Kind.ACT
    assert batch.kind[0, 7] == Kind.START
    stratum = torch.zeros(2, 16, dtype=torch.long)
    stratum[0, :7], stratum[0, 7:] = 2, 9
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(_ones(batch), media=batch, stratum=stratum)
    board = MODALITIES.index("board")
    assert metric.bytes[board, [2, 9]].tolist() == [3 * 792.0, 5 * 792.0]


def test_strata_reweight_to_natural_counts() -> None:
    batch = _one_episode()
    stratum = torch.tensor([[0, 0, 0, 4, 4, 4, 4]])
    nll = torch.ones(len(batch.job_at), RECORD)
    nll[:, 0] = 0.0
    metric = CraftaxBitsPerByte.Config().make()
    natural = torch.zeros(27, dtype=torch.int64)
    natural[0], natural[4] = 1, 9
    metric.natural_decisions = natural.double()
    metric.update(nll.flatten(), media=batch, stratum=stratum)
    result = metric.compute()
    weights = torch.tensor([1.0 / 1.0, 9.0 / 2.0])
    nats = torch.tensor([150.0 + 152.0, 2 * 152.0])
    size = torch.tensor([894.0 + 898.0, 2 * 898.0])
    decided = torch.tensor([1.0, 2.0])
    per_decision = float((weights * nats).sum() / (weights * decided).sum())
    bpb = float((weights * nats).sum() / (math.log(2) * (weights * size).sum()))
    assert result["nats_per_decision_natural"] == pytest.approx(per_decision)
    assert result["bpb_natural"] == pytest.approx(bpb)
    assert result["nats_per_decision"] != pytest.approx(per_decision)


def test_each_record_counts_by_its_positions_weight() -> None:
    batch = _one_episode()
    # The start job at position 0, then act jobs at 2, 4, and 6; the first act
    # is unscored history.
    weight = torch.tensor([[1.0, 5.0, 0.0, 5.0, 2.0, 5.0, 3.0]])
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(
        _ones(batch),
        media=batch,
        stratum=torch.zeros(WINDOW).long(),
        weight=weight,
    )
    result = metric.compute()
    nats = 1 * 150 + (2 + 3) * 153
    assert result["nats_per_decision"] == pytest.approx(nats / (2 + 3))
    bytes_ = 1 * 894 + (2 + 3) * 898
    assert result["bpb"] == pytest.approx(nats / (math.log(2) * bytes_))


def test_unscored_records_stay_out_of_the_zstd_reference() -> None:
    batch = _one_episode()
    weight = torch.tensor([[0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 3.0]])
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(
        _ones(batch),
        media=batch,
        stratum=torch.zeros(WINDOW).long(),
        weight=weight,
    )
    scored = canonical_records(batch)[894 + 898 :]
    assert len(scored) == 2 * 898
    assert metric.compute()["zstd19_bpb"] == pytest.approx(_zstd_bpb(scored))


def test_counted_nll_is_the_nll_the_metric_counts_padding_included() -> None:
    segment = _segment(3, frames=4, starts=False, terminal=False)
    batch = _pad_counts(pack_windows([[segment]], t_g=7, s_max=1), 8)
    assert len(batch.job_at) == 8
    with torch.no_grad():
        nll = craftax_target_nll(tiny_model(craftax_schema()), batch)
    weight = torch.full(WINDOW, 2.0)
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(nll, media=batch, stratum=torch.zeros(WINDOW).long(), weight=weight)
    counted = counted_nll(nll, media=batch, weight=weight)
    torch.testing.assert_close(counted.double(), metric.nats.sum())
    assert (nll.view(8, -1) * 2.0).sum() > counted


def test_the_zstd_reference_does_not_depend_on_how_ranks_split_micro_batches() -> None:
    batches = [_one_episode(), _one_episode(terminal=True)]
    stratum = torch.zeros(WINDOW).long()
    together = CraftaxBitsPerByte.Config().make()
    alone = [CraftaxBitsPerByte.Config().make() for _ in batches]
    for batch, metric in zip(batches, alone, strict=True):
        together.update(_ones(batch), media=batch, stratum=stratum)
        metric.update(_ones(batch), media=batch, stratum=stratum)
    together.compute()
    for metric in alone:
        metric.compute()
    assert torch.equal(together.reference, alone[0].reference + alone[1].reference)


def test_a_micro_batch_with_no_counted_record_changes_nothing() -> None:
    batch, stratum = _one_episode(), torch.zeros(WINDOW).long()
    repeated = CraftaxBitsPerByte.Config().make()
    repeated.update(_ones(batch), media=batch, stratum=stratum)
    repeated.update(
        _ones(batch),
        media=batch,
        stratum=stratum,
        weight=torch.zeros(WINDOW),
    )
    single = CraftaxBitsPerByte.Config().make()
    single.update(_ones(batch), media=batch, stratum=stratum)
    assert repeated.compute() == single.compute()


def test_metric_reports_the_zstd_reference_of_its_records() -> None:
    batch = _one_episode()
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(_ones(batch), media=batch, stratum=torch.zeros(WINDOW).long())
    expected = _zstd_bpb(canonical_records(batch))
    assert metric.compute()["zstd19_bpb"] == pytest.approx(expected)


def test_a_metric_that_measures_no_reference_reports_none() -> None:
    batch = _one_episode()
    metric = CraftaxBitsPerByte.Config().make()
    metric.measure_reference = False
    metric.update(_ones(batch), media=batch, stratum=torch.zeros(WINDOW).long())
    result = metric.compute()
    assert "zstd19_bpb" not in result
    assert result["bpb"] > 0


def test_state_dict_round_trips() -> None:
    batch = _one_episode()
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(_ones(batch), media=batch, stratum=torch.zeros(WINDOW).long())
    restored = CraftaxBitsPerByte.Config().make()
    restored.load_state_dict(metric.state_dict())
    assert restored.compute()["bpb"] == metric.compute()["bpb"]


def test_a_restored_metric_measures_the_reference_of_its_own_records() -> None:
    trained, scored = _one_episode(), _one_episode(terminal=True)
    metric = CraftaxBitsPerByte.Config().make()
    metric.update(_ones(trained), media=trained, stratum=torch.zeros(WINDOW).long())
    metric.compute()
    restored = CraftaxBitsPerByte.Config().make()
    restored.load_state_dict(metric.state_dict())
    restored.reset()
    restored.update(_ones(scored), media=scored, stratum=torch.zeros(WINDOW).long())
    expected = _zstd_bpb(canonical_records(scored))
    assert restored.compute()["zstd19_bpb"] == pytest.approx(expected)


def test_empty_evaluation_raises() -> None:
    with pytest.raises(ValueError, match="no scored"):
        CraftaxBitsPerByte.Config().make().compute()


def test_ranks_sum_before_dividing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two ranks each score one batch; each reports what one process scoring both does.

    In one process: each rank's sums are first recorded as it hands them to the
    collective, then each computes against the other's.
    """
    batches = [_one_episode(), _one_episode(terminal=True)]
    strata = [torch.zeros(WINDOW).long(), torch.full(WINDOW, 5)]
    natural = torch.arange(1, 28, dtype=torch.float64)
    together = _scored(batches, strata, natural=natural)
    expected = together.compute()
    sent: list[torch.Tensor] = []
    for rank in range(2):
        collective = _PeerRank(peer=None)
        monkeypatch.setattr(_METRIC_DIST, collective)
        _scored([batches[rank]], [strata[rank]], natural=natural).compute()
        assert collective.sent is not None
        sent.append(collective.sent)
    for rank in range(2):
        monkeypatch.setattr(_METRIC_DIST, _PeerRank(peer=sent[1 - rank]))
        result = _scored([batches[rank]], [strata[rank]], natural=natural).compute()
        assert result.keys() == expected.keys()
        for key, value in expected.items():
            assert result[key] == pytest.approx(value), key
        assert result["zstd19_bpb"] == pytest.approx(
            _zstd_bpb(*(canonical_records(batch) for batch in batches)),
        )


def test_nccl_ranks_reduce_on_the_current_cuda_device_and_return_to_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collective = _NcclPeerRank(peer=None)
    monkeypatch.setattr(_METRIC_DIST, collective)
    sums = (torch.ones(3, dtype=torch.float64), torch.ones(2, 4, dtype=torch.float64))

    with fake_accelerator("the metric's sums"):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
        reduced = _all_reduce(*sums)

    assert collective.devices == [torch.device("cuda", 3)]
    assert [(part.device, part.shape) for part in reduced] == [
        (torch.device("cpu"), (3,)),
        (torch.device("cpu"), (2, 4)),
    ]


class _Recorder:
    """A tracker remembering every call."""

    class Config(Fig["_Recorder"]):
        """No options."""

    def __init__(self, config: Config) -> None:
        del config
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.steps: list[int] = []
        self.events: list[tuple[object, ...]] = []

    def log_metrics(
        self,
        metrics: Mapping[str, object],
        step: int,
        *,
        prefix: str = "",
    ) -> None:
        self.steps.append(step)
        self.calls.append((prefix, dict(metrics)))

    def log_images(self, key: str, images: list[object], step: int) -> None:
        self.events.append(("images", key, images, step))

    def log_notes(self, notes: str) -> None:
        self.events.append(("notes", notes))

    def close(self) -> None:
        """Note the close."""
        self.events.append(("close",))


def test_series_use_nanochat_names() -> None:
    config = NanochatSeries.Config()
    config.tracker = _Recorder.Config()
    series = config.make()
    recorder = series.tracker
    assert isinstance(recorder, _Recorder)
    series.log_metrics(
        {"loss": 1.0, "total_training_flops": 2.0, "total_training_time": 3.0},
        5,
        prefix="train/",
    )
    series.log_metrics(
        {
            "val_bpb": 0.5,
            "val_bpb/board": 0.4,
            "time": 9.0,
            "train_split_val_bpb": 0.3,
            "train_split_total_loss": 7.0,
        },
        5,
        prefix="eval/",
    )
    flat = {
        prefix + key: value
        for prefix, metrics in recorder.calls
        for key, value in metrics.items()
    }
    assert flat == {
        "train/loss": 1.0,
        "total_training_flops": 2.0,
        "total_training_time": 3.0,
        "val/bpb": 0.5,
        "val/bpb/board": 0.4,
        "eval/time": 9.0,
        "train_split/bpb": 0.3,
        "eval/train_split_total_loss": 7.0,
    }
    assert set(recorder.steps) == {5}


def test_series_without_a_prefix_pass_through_unchanged() -> None:
    config = NanochatSeries.Config()
    config.tracker = _Recorder.Config()
    series = config.make()
    recorder = series.tracker
    assert isinstance(recorder, _Recorder)
    series.log_metrics({"loss": 1.0}, 3)
    assert recorder.calls == [("", {"loss": 1.0})]
    assert recorder.steps == [3]


def test_series_hand_their_directory_to_a_tracker_beneath_an_async_wrapper(
    tmp_path: Path,
) -> None:
    wrapper = AsyncTracker.Config()
    wrapper.tracker = FileTracker.Config()
    config = NanochatSeries.Config()
    config.tracker = wrapper
    config.base_dir = tmp_path
    final = config.copy_tree().finalize().tracker
    assert isinstance(final, AsyncTracker.Config)
    assert isinstance(final.tracker, FileTracker.Config)
    assert Path(final.tracker.working_dir) == tmp_path / "metrics.json"


def _scored(
    batches: list[PackedBatch],
    strata: list[torch.Tensor],
    *,
    natural: torch.Tensor,
) -> CraftaxBitsPerByte:
    """Return a metric that scored two nats per record column of each batch."""
    scored = CraftaxBitsPerByte.Config().make()
    scored.natural_decisions = natural
    for batch, stratum in zip(batches, strata, strict=True):
        scored.update(_ones(batch) * 2.0, media=batch, stratum=stratum)
    return scored


class _PeerRank:
    """``torch.distributed`` as one rank of two sees it, in one process.

    ``all_reduce`` records what this rank sends, then adds ``peer``, what the
    other rank sent, if given.
    """

    ReduceOp = dist.ReduceOp

    def __init__(self, *, peer: torch.Tensor | None) -> None:
        self.peer = peer
        self.sent: torch.Tensor | None = None

    def is_available(self) -> bool:
        """Report the collective as built in."""
        return True

    def is_initialized(self) -> bool:
        """Report the group of two as initialized."""
        return True

    def get_backend(self) -> str:
        """Return gloo's name, so the sums stay on the CPU."""
        return "gloo"

    def all_reduce(self, tensor: torch.Tensor, op: object = dist.ReduceOp.SUM) -> None:
        """Sum ``tensor`` in place with the peer's, as the collective would."""
        assert op == dist.ReduceOp.SUM, op
        self.sent = tensor.clone()
        if self.peer is not None:
            tensor.add_(self.peer)


class _NcclPeerRank(_PeerRank):
    """``_PeerRank`` over NCCL, which reduces only on the current CUDA device."""

    def __init__(self, *, peer: torch.Tensor | None) -> None:
        super().__init__(peer=peer)
        self.devices: list[torch.device] = []

    @override
    def get_backend(self) -> str:
        """Return NCCL's name, so the sums move to the device first."""
        return "nccl"

    @override
    def all_reduce(self, tensor: torch.Tensor, op: object = dist.ReduceOp.SUM) -> None:
        """Record the device the sums arrived on, then reduce them."""
        self.devices.append(tensor.device)
        super().all_reduce(tensor, op)


def _zstd_bpb(*micro_batches: bytes) -> float:
    """Return the zstd reference of micro-batches' records, each compressed alone."""
    compressed = sum(
        len(zstd_compat.compress(data, level=ZSTD_LEVEL)) for data in micro_batches
    )
    return 8 * compressed / sum(len(data) for data in micro_batches)


def test_series_need_a_tracker() -> None:
    with pytest.raises(ValueError, match="child tracker"):
        NanochatSeries.Config().make()


def test_series_forward_images_notes_and_close() -> None:
    config = NanochatSeries.Config()
    config.tracker = _Recorder.Config()
    series = config.make()
    recorder = series.tracker
    assert isinstance(recorder, _Recorder)
    series.log_images("samples", ["image"], 3)
    series.log_notes("note")
    series.close()
    assert recorder.events == [
        ("images", "samples", ["image"], 3),
        ("notes", "note"),
        ("close",),
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
