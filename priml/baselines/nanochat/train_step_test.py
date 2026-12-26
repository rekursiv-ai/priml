"""Tests for the nanochat train step."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override

import math
import re

from configgle import PartialConfig
from torch import Tensor, nn
from treekle import from_plain

import pytest
import torch
import torch.distributed as dist

from priml.baselines.nanochat import experiments, train_step
from priml.baselines.nanochat.attention import CausalAttention
from priml.baselines.nanochat.model import (
    MemoryNanoChatLM,
    NanoChatLM,
    OutputNormFeedForward,
    ScaledSoftCap,
)
from priml.baselines.nanochat.optimizers import (
    BiasCorrectedRMSProp,
    FFNScaledNorMuon,
    ScheduledOptimizerUpdate,
)
from priml.baselines.nanochat.train_step import NanoChatTrainStep, nanochat_optimizer
from priml.math.schedules import trapezoidal
from priml.model.attention.value_gated_attention import (
    ValueGatedAttention,
    sdpa_attention,
)
from priml.model.linear import Linear
from priml.model.narrow_embedding import NarrowEmbedding
from priml.model.softcap import SoftCap
from priml.model.transformer.block import TransformerBlock
from priml.optimizers.composite import CompositeOptimizer
from priml.optimizers.fused_adamw import FusedAdamW
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.devices import DeviceOnly
from priml.testing.golden import assert_pprint_golden
from priml.train.grad_clip import GlobalNormClip
from priml.train.parallelism import NoParallel


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.loss.custom_types import LossOutput


_CWD: Final[Path] = Path(__file__).resolve().parent

VOCAB: Final = 32
SEQ: Final = 8


def test_reference_metric_accepts_single_byte_denominators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The metric accepts a positive one-byte count."""
    metric = train_step.ReferenceBitsPerByte.Config().make()
    metric.update(
        torch.ones(2, 3),
        score_mask=torch.ones(2, 3, dtype=torch.bool),
        evaluation_batch=0,
        evaluation_batches=1,
        reference_bytes=1,
        literal_bytes=1,
    )
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    assert metric.compute() == {"bpb": 6 / math.log(2), "literal_bpb": 6 / math.log(2)}


def test_reference_metric_refuses_a_sharded_evaluation_at_its_first_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second process is refused before the evaluation does any work."""
    metric = train_step.ReferenceBitsPerByte.Config().make()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    with pytest.raises(
        ValueError,
        match=r"^Exact reference evaluation requires one process\.$",
    ):
        metric.update(
            torch.ones(2, 3),
            score_mask=torch.ones(2, 3, dtype=torch.bool),
            evaluation_batch=0,
            evaluation_batches=1,
            reference_bytes=1,
            literal_bytes=1,
        )


def test_reference_metric_preserves_native_reduction_and_two_denominators() -> None:
    """Reference accounting must not silently replace FP32 sums with FP64."""
    metric = train_step.ReferenceBitsPerByte.Config().make()
    losses = torch.tensor([[2**24, 1.0, 1.0]])
    mask = torch.ones_like(losses, dtype=torch.bool)
    metric.update(
        losses,
        score_mask=mask,
        evaluation_batch=0,
        evaluation_batches=1,
        reference_bytes=17,
        literal_bytes=13,
    )
    nats = float((losses.view(-1) * mask.view(-1)).sum())
    assert nats != float(losses.double().sum())
    assert metric.compute() == {
        "bpb": nats / (math.log(2) * 17),
        "literal_bpb": nats / (math.log(2) * 13),
    }


def test_reference_metric_requires_complete_ordered_batches() -> None:
    """Missing or duplicated reference rows cannot produce a valid score."""
    metric = train_step.ReferenceBitsPerByte.Config().make()
    losses = torch.ones(3, 2)
    batch = {
        "score_mask": torch.ones(3, 2, dtype=torch.bool),
        "evaluation_batch": 0,
        "evaluation_batches": 2,
        "reference_bytes": 2,
        "literal_bytes": 2,
    }
    with pytest.raises(
        ValueError,
        match=r"^Reference evaluation batch order or extent changed\.$",
    ):
        metric.update(losses, **(batch | {"evaluation_batches": 0}))
    metric.update(losses, **batch)
    with pytest.raises(ValueError, match=r"^Reference evaluation is incomplete\.$"):
        metric.compute()
    with pytest.raises(
        ValueError,
        match=r"^Reference evaluation batch order or extent changed\.$",
    ):
        metric.update(losses, **batch)


def test_reference_metric_accumulates_batches_and_round_trips_state() -> None:
    """Every batch contributes, and reset discards the complete snapshot."""
    metric = train_step.ReferenceBitsPerByte.Config().make()
    losses = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    mask = torch.tensor([[True, False], [True, True]])
    for index, (reference_bytes, literal_bytes) in enumerate(((2, 1), (3, 2))):
        metric.update(
            losses + index,
            score_mask=mask,
            evaluation_batch=index,
            evaluation_batches=2,
            reference_bytes=reference_bytes,
            literal_bytes=literal_bytes,
        )
    expected = {
        "nats": 19.0,
        "bytes": 5,
        "literal_bytes": 3,
        "batches": 2,
        "expected_batches": 2,
    }
    assert metric.state_dict() == expected
    restored = train_step.ReferenceBitsPerByte.Config().make()
    restored.load_state_dict(expected)
    assert restored.state_dict() == expected
    assert restored.compute() == {
        "bpb": 19.0 / (math.log(2) * 5),
        "literal_bpb": 19.0 / (math.log(2) * 3),
    }
    restored.reset()
    assert restored.state_dict() == {
        "nats": 0.0,
        "bytes": 0,
        "literal_bytes": 0,
        "batches": 0,
        "expected_batches": 0,
    }
    with pytest.raises(ValueError, match=r"^Reference evaluation is incomplete\.$"):
        restored.compute()


def test_reference_metric_rejects_zero_denominators_and_bad_mask_metadata() -> None:
    """The metric rejects empty byte counts and either mask-contract violation."""
    metric = train_step.ReferenceBitsPerByte.Config().make()
    with pytest.raises(ValueError, match=r"^Reference evaluation is incomplete\.$"):
        metric.compute()
    metric.update(
        torch.ones(2, 3),
        score_mask=torch.ones(2, 3, dtype=torch.bool),
        evaluation_batch=0,
        evaluation_batches=1,
        reference_bytes=0,
        literal_bytes=1,
    )
    with pytest.raises(ValueError, match=r"^Reference evaluation is incomplete\.$"):
        metric.compute()
    for bad_mask in (torch.ones(2, 4, dtype=torch.bool), torch.ones(2, 3)):
        metric.reset()
        with pytest.raises(
            ValueError,
            match=r"^Reference scoring mask differs from loss geometry\.$",
        ):
            metric.update(
                torch.ones(2, 3),
                score_mask=bad_mask,
                evaluation_batch=0,
                evaluation_batches=1,
                reference_bytes=2,
                literal_bytes=1,
            )


def test_bounded_loss_preserves_saved_precision_and_ignored_gradient() -> None:
    """The bounded loss uses narrow logits and subtracts targets before casting."""
    loss = train_step.BoundedTokenCrossEntropy.Config(dtype=torch.bfloat16).make()
    logits = torch.tensor([[[0.0, 1.0, -1.0], [1.0, 0.0, -1.0]]], requires_grad=True)
    labels = torch.tensor([[1, -1]])
    output = loss(logits, label=labels)["loss"]
    narrow = logits.detach().to(torch.bfloat16).float()
    lse = torch.log(torch.exp(narrow - 15.0).sum(-1)) + 15.0
    assert torch.equal(output, torch.stack((lse[0, 0] - 1, lse[0, 1] * 0))[None])
    output.sum().backward()
    expected = torch.exp(narrow - lse.unsqueeze(-1))
    expected[0, 0, 1] -= 1
    expected[0, 1] = 0
    assert logits.grad is not None
    assert torch.equal(logits.grad, expected.to(torch.bfloat16).float())


@pytest.mark.parametrize("bound", [-1.0, 0.0, 40.5, float("inf")])
def test_bounded_loss_rejects_an_unsafe_fixed_shift(bound: float) -> None:
    """The symmetric logit domain must stay inside normal FP32 exponentials."""
    with pytest.raises(ValueError, match="logit_upper_bound"):
        train_step.BoundedTokenCrossEntropy.Config(logit_upper_bound=bound).make()


@pytest.mark.parametrize("bound", [0.5, 40.0])
def test_bounded_loss_matches_cross_entropy_across_its_whole_bound(
    bound: float,
) -> None:
    config = train_step.BoundedTokenCrossEntropy.Config(logit_upper_bound=bound)
    logits = torch.tensor([[[-bound, bound, 0.0], [-bound, -bound, -bound]]])
    label = torch.tensor([[0, 2]])
    torch.testing.assert_close(
        config.make()(logits, label=label)["loss"],
        train_step.TokenCrossEntropy.Config().make()(logits, label=label)["loss"],
    )


def test_bounded_loss_differentiates_on_the_logits_device() -> None:
    loss = train_step.BoundedTokenCrossEntropy.Config().make()
    logits = torch.zeros(2, 3, 4, device="meta", requires_grad=True)
    label = torch.zeros(2, 3, dtype=torch.long, device="meta")
    loss(logits, label=label)["loss"].sum().backward()
    assert logits.grad is not None
    assert logits.grad.device.type == "meta"


@pytest.mark.parametrize("capped", [False, True])
def test_bounded_loss_requires_a_matching_symmetric_readout(capped: bool) -> None:
    """An upper bound alone cannot prevent very negative rows from underflowing."""
    config = train_step.NgramTrainStep.Config()
    config.loss = train_step.BoundedTokenCrossEntropy.Config()
    config.model.lm_head = SoftCap.Config(cap=1000) if capped else Linear.Config()
    config.finalize()
    with pytest.raises(ValueError, match=r"symmetric.*bound"):
        config.make()


@pytest.mark.parametrize("step_type", [NanoChatTrainStep, train_step.NgramTrainStep])
def test_loading_is_charged_to_the_update_it_feeds(
    step_type: type[NanoChatTrainStep],
) -> None:
    """Loading update two is charged even before update two completes."""
    step = step_type.__new__(step_type)
    step.config = step_type.Config(budget_warmup_steps=1)
    step.elapsed_sec = 0.0
    step._steps_this_process = 0
    step.charge_budget(5.0)
    assert step.elapsed_sec == 0.0
    step._steps_this_process = 1
    step.charge_budget(5.0)
    assert step.elapsed_sec == 5.0


@pytest.mark.parametrize(
    "config",
    [NanoChatTrainStep.Config(), train_step.NgramTrainStep.Config()],
)
def test_every_pass_of_the_first_billed_update_is_charged(
    config: NanoChatTrainStep.Config,
) -> None:
    """Warmup zero bills update one -- its first pass and its loading included."""
    step = _step(config=config, tokens_per_optimizer_step=4 * SEQ)
    assert step.accumulate_passes == 2
    step.charge_budget(5.0)
    assert step.elapsed_sec == 5.0
    step.train_step(**_batch())
    assert step.global_step == 0
    assert step.elapsed_sec > 5.0


def test_an_injected_update_rejects_a_schedule_it_would_ignore() -> None:
    config = train_step.NgramTrainStep.Config()
    config.optimizer_update = PartialConfig(_no_update)
    config.schedule = PartialConfig(trapezoidal, flat=0.0)
    with pytest.raises(ValueError, match="schedule is ignored"):
        _step(config=config)


def _no_update(step: train_step.NgramTrainStep) -> dict[str, float | Tensor]:
    del step
    return {}


def test_an_injected_update_anneals_from_the_rates_the_optimizer_was_built_with() -> (
    None
):
    config = train_step.NgramTrainStep.Config()
    config.optimizer_update = ScheduledOptimizerUpdate.Config(
        adam_beta1_final=0.5,
        adam_beta1_members=(0,),
        muon_beta2_final=0.5,
    )
    step = _step(config=config, train_budget_sec=100.0)
    before = [dict(group) for group in _groups(step)]
    # Both warmdowns cover the last half of the budget, so this is halfway down.
    step.elapsed_sec = 75.0
    metrics = step.train_step(**_batch()).get("metrics", {})
    assert metrics == {"lr/muon_multiplier": 0.5, "lr/adam_multiplier": 0.5}
    after = _groups(step)
    for was, now in zip(before, after, strict=True):
        assert now["lr"] == pytest.approx(0.5 * cast(float, was["lr"]))
    assert before[0]["betas"] == (0.8, 0.95)
    assert after[0]["betas"] == pytest.approx((0.65, 0.95))
    assert after[1]["betas"] == before[1]["betas"]
    assert after[-1]["beta2"] == pytest.approx(
        (cast(float, before[-1]["beta2"]) + 0.5) / 2,
    )


def test_a_diverged_update_leaves_no_gradients_when_its_policy_kept_them() -> None:
    config = train_step.NgramTrainStep.Config()
    config.optimizer_update = PartialConfig(_no_update)
    step = _step(config=config, divergence_threshold=1e-6)
    with pytest.raises(RuntimeError, match="diverged"):
        step.train_step(**_batch())
    assert all(parameter.grad is None for parameter in step.model.parameters())


def test_a_loss_at_the_divergence_threshold_does_not_stop_the_run() -> None:
    batch = _batch()
    worst = float(_step().train_step(**batch)["loss"])
    step = _step(divergence_threshold=worst)
    step.train_step(**batch)
    assert step.global_step == 1


def test_momentum_ramps_over_its_warmup_updates_then_holds() -> None:
    step = _step(momentum_start=0.5, momentum_end=0.75, momentum_warmup_steps=2)
    muon = _groups(step)[-1]
    seen: list[tuple[object, object]] = []
    for update in range(4):
        step.timer_step.global_count = update
        seen.append((step._apply_update()["momentum"], muon["momentum"]))
    assert seen == [(momentum, momentum) for momentum in (0.5, 0.625, 0.75, 0.75)]
    assert all("momentum" not in group for group in _groups(step)[:-1])


@pytest.mark.parametrize(("decay_to_zero", "kept"), [(True, 0.25), (False, 1.0)])
def test_weight_decay_follows_the_budget_only_when_annealed(
    decay_to_zero: bool,
    kept: float,
) -> None:
    step = _step(train_budget_sec=100.0, decay_to_zero=decay_to_zero)
    step.elapsed_sec = 75.0
    initial = cast(float, _groups(step)[-1]["weight_decay"])
    assert initial > 0
    assert step._apply_update()["progress"] == 0.75
    assert _groups(step)[-1]["weight_decay"] == initial * kept


def test_an_optimizer_without_weight_decay_is_scheduled_without_it() -> None:
    step = _step(optimizer=PartialConfig(torch.optim.Rprop, lr=0.5))
    step._apply_update()
    assert "weight_decay" not in _groups(step)[0]


def _groups(step: NanoChatTrainStep) -> list[dict[str, object]]:
    return cast("list[dict[str, object]]", step.optimizer.param_groups)


def _media_loss(prediction: Tensor, *, media: Tensor, label: Tensor) -> LossOutput:
    del prediction, label
    return {"loss": media.float()}


def test_a_loss_receives_the_inputs_beside_the_targets() -> None:
    batch = _batch()
    scored = _step(loss=PartialConfig(_media_loss)).train_loss(**batch)["model"]
    assert torch.equal(scored, batch["media"].float())


def test_token_cross_entropy_scores_kept_targets_and_zeroes_ignored_ones() -> None:
    loss = train_step.TokenCrossEntropy.Config().make()
    logits = torch.tensor([[[0.0, 0.0, 0.0], [5.0, 1.0, 2.0]]])
    scored = loss(logits, label=torch.tensor([[2, -1]]))["loss"]
    torch.testing.assert_close(scored, torch.tensor([[math.log(3), 0.0]]))


class _EndpointTrajectory(nn.Module):
    """Three exp022 updates over all eight layers."""

    def __init__(self, *, fused_ngram: bool = False) -> None:
        super().__init__()
        config = experiments.exp022().step
        assert isinstance(config, train_step.NgramTrainStep.Config)
        model = config.model
        assert isinstance(model, MemoryNanoChatLM.Config)
        model.vocab_size = 2
        # Trigram attention reads three gate slices, so
        # ``3 * gate_channels <= channels_in`` with gate width two.
        model.channels_in = 6
        model.max_seq_len = 3
        model.dtype = torch.float32
        model.rope.dtype = torch.float32
        # Portable replay widens Torch arithmetic; opaque fused operators require
        # fixed FP32 sinks. Native kernel coverage is separate from this CPU replay.
        model.fused_ngram = fused_ngram
        model.ngram_dirty_clear = False
        embedding = model.embedding
        assert isinstance(embedding, NarrowEmbedding.Config)
        embedding.dtype = None
        assert isinstance(model.block, list)
        for block in model.block:
            assert isinstance(block, TransformerBlock.Config)
            attention = block.attn
            assert isinstance(attention, CausalAttention.Config)
            attention.channels_head = 2
            attention.gate_channels = 2
            attention.fused_qk_rope = False
            attention.window = model.max_seq_len if attention.window == 2048 else 2
            attention.kernel = PartialConfig(sdpa_attention)
            # A four-wide FFN retains the relu-square and output-norm paths.
            ffn = block.ffn
            assert isinstance(ffn, OutputNormFeedForward.Config)
            ffn.channels_hidden = 4
        for table in (*model.bigrams.values(), *model.trigrams.values()):
            table.num_embeddings = 4
        config.parallelism = NoParallel.Config(device="cpu")
        config.compile = None
        config.dtype_autocast = None
        config.rows_per_pass = 2
        config.tokens_per_optimizer_step = config.rows_per_pass * model.max_seq_len
        loss = config.loss
        assert isinstance(loss, train_step.BoundedTokenCrossEntropy.Config)
        loss.dtype = torch.float32
        optimizer = config.optimizer
        assert isinstance(optimizer, CompositeOptimizer.Config)
        for member in optimizer.optimizers:
            if isinstance(
                member,
                (PartialConfig, BiasCorrectedRMSProp.Config, FusedAdamW.Config),
            ):
                member.compile = False  # pyrefly: ignore[missing-attribute] -- pyrefly drops PartialConfig.__setattr__ inside a union; the attribute is a kwarg.
                if isinstance(member, BiasCorrectedRMSProp.Config):
                    member.sparse_rows = False
            elif isinstance(member, FFNScaledNorMuon.Config):
                member.channels_in = model.channels_in
                member.optimizer.compile = False
        step = config.make()
        assert isinstance(step, train_step.NgramTrainStep)
        self._step = step
        self.model = step.model

    @override
    def forward(self, rows: Tensor) -> Tensor:
        losses: list[Tensor] = []
        for progress in (0.0, 0.5, 1.0):
            self._step.elapsed_sec = progress * self._step.config.train_budget_sec
            result = self._step.train_step(media=rows[:, :-1], label=rows[:, 1:])
            losses.append(result["loss"])
        return torch.cat(losses)


# Marked: it pins exp022's eight distinct layers through three updates at the
# narrowest width they build at; its 0.4 s on x86 is the op-by-op bitwise replay.
@pytest.mark.compute_training
def test_exp022_three_updates_match_portable_golden(regenerate_b4b: bool) -> None:
    """Pin the CPU reference model and optimizer interaction across three updates."""
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="exp022",
        build_module=_EndpointTrajectory,
        build_input=lambda: torch.arange(8).remainder(2).reshape(2, 4),
        seed=42,
    )


def _step(
    *,
    config: NanoChatTrainStep.Config | None = None,
    **overrides: object,
) -> NanoChatTrainStep:
    if config is None:
        config = NanoChatTrainStep.Config()
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    config.compile = None
    # The recipe's own optimizer, stepping eagerly. Dynamo traces each member's
    # kernel on first use and never caches it -- 9 of these tests' 9.5 seconds
    # -- and what the compiled graph changes is the update's last bits, which
    # the test artifacts and parity script measure and none of these assert.
    config.optimizer = nanochat_optimizer(compile=False)
    config.model.vocab_size = VOCAB
    config.model.max_seq_len = SEQ
    config.model.channels_in = 16
    config.model.num_layers = 1
    attention = config.model.template.attn
    assert isinstance(attention, ValueGatedAttention.Config)
    attention.window_pattern = "L"
    attention.channels_head = 8
    attention.gate_channels = 4
    config.rows_per_pass = 2
    config.tokens_per_optimizer_step = 2 * SEQ
    config.budget_warmup_steps = 0
    for name, value in overrides.items():
        setattr(config, name, value)
    torch.manual_seed(0)
    built = config.make()
    assert isinstance(built, NanoChatTrainStep)
    return built


@pytest.mark.parametrize("injected", [False, True])
@pytest.mark.parametrize("limit", [1.0, float("inf")])
def test_ngram_updates_clip_both_parameter_gradients_and_persistent_sinks(
    injected: bool,
    limit: float,
) -> None:
    """The update policy must not bypass the configured global gradient norm."""
    step = _step(
        config=train_step.NgramTrainStep.Config(),
        clip=GlobalNormClip.Config(max_norm=limit) if math.isfinite(limit) else None,
    )
    assert isinstance(step, train_step.NgramTrainStep)
    parameters = list(step.model.parameters())
    optimizer = BiasCorrectedRMSProp.Config().make()(parameters)
    step.optimizer = optimizer
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
        group["initial_weight_decay"] = group["weight_decay"]
    parameters[0].grad = torch.ones_like(parameters[0])
    # Only the sink is consumed for this parameter; a stale .grad must not count.
    parameters[1].grad = torch.full_like(parameters[1], 1000)
    sink = torch.full_like(parameters[1], 2, dtype=torch.float32)
    optimizer.gradient_sinks[parameters[1]] = sink
    regular = parameters[0].grad
    initial_regular = regular.clone()
    initial_sink = sink.clone()
    before = nn.utils.get_total_norm([regular, sink])

    def update(step: train_step.NgramTrainStep) -> dict[str, float | Tensor]:
        del step
        return {"injected": 1.0}

    step._optimizer_update = update if injected else None
    metrics = step._apply_update()
    coefficient = torch.clamp(limit / (before + 1e-6), max=1.0)
    assert torch.equal(regular, initial_regular * coefficient)
    assert torch.equal(sink, initial_sink * coefficient)
    if math.isfinite(limit):
        measured = metrics["grad_norm"]
        assert isinstance(measured, Tensor)
        assert torch.equal(measured, before)
    else:
        assert "grad_norm" not in metrics


def _batch() -> dict[str, Tensor]:
    torch.manual_seed(1)
    rows = torch.randint(0, VOCAB, (2, SEQ + 1))
    return {"media": rows[:, :-1], "label": rows[:, 1:]}


def test_loss_decreases_over_a_few_steps() -> None:
    """The recipe actually learns on a repeated batch.

    Two steps rather than four: the orthogonalization is five batched matmuls
    per step and dominates the runtime here, and a second step is enough to
    show the loss moving the right way.
    """
    step = _step()
    batch = _batch()
    losses = [float(step.train_step(**batch)["loss"]) for _ in range(2)]
    assert losses[-1] < losses[0]


def test_the_optimizer_partitions_the_model() -> None:
    """NorMuon takes the matrices; AdamW takes the tables and the head.

    Each parameter belongs to exactly one member, which the composite
    verifies; this pins WHICH, since the split is the recipe.
    """
    step = _step()
    named = {id(p): n for n, p in step.model.named_parameters()}
    assigned = [
        {named[id(parameter)] for parameter in cast("list[Tensor]", group["params"])}
        for group in step.optimizer.param_groups
    ]
    everything: set[str] = set()
    for names in assigned:
        everything |= names
    assert everything == set(named.values())
    assert sum(len(names) for names in assigned) == len(everything)
    for names in assigned:
        if any("blocks" in name for name in names):
            assert not any("embed" in name or "lm_head" in name for name in names)


def test_an_optimizer_step_waits_for_the_whole_token_batch() -> None:
    """Gradient accumulation is what holds the token batch fixed.

    A step that updated per pass would train at a different batch size than
    the recipe was tuned for, and the budget comparison would be against a
    different experiment.
    """
    step = _step(tokens_per_optimizer_step=4 * SEQ)
    assert step.accumulate_passes == 2
    batch = _batch()
    step.train_step(**batch)
    assert step.global_step == 0
    step.train_step(**batch)
    assert step.global_step == 1


def test_checkpoint_refuses_a_partial_token_batch() -> None:
    """The incomplete token-batch gradients cannot be reconstructed on resume."""
    step = _step(tokens_per_optimizer_step=4 * SEQ)
    step.train_step(**_batch())

    with pytest.raises(RuntimeError, match="incomplete gradient accumulation"):
        step.state_dict()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rows_per_pass", 0),
        ("rows_per_pass", -1),
        ("tokens_per_optimizer_step", 0),
        ("tokens_per_optimizer_step", -1),
        ("divergence_threshold", 0.0),
        ("divergence_threshold", float("nan")),
        ("momentum_start", 1.0),
        ("momentum_end", 1.5),
        ("momentum_start", -0.1),
    ],
)
def test_an_invalid_geometry_is_rejected_by_name(field: str, value: float) -> None:
    """Every bound states its own field, at config time.

    ``tokens_per_optimizer_step=0`` is the sharp one: it passes a divisibility
    check, then makes ``accumulate_passes`` zero, so the run divides the loss
    by zero rather than ever stepping. ``rows_per_pass=0`` would reach a modulo
    by zero. Both are refused at ``make()``, never in ``finalize``, which also
    runs from ``pprint`` -- so the invalid tree still prints.
    """
    config = NanoChatTrainStep.Config()
    config.model.max_seq_len = SEQ
    setattr(config, field, value)
    config.copy_tree().pprint()
    with pytest.raises(ValueError, match=field):
        config.make()


def test_the_budget_clock_excludes_warmup_steps() -> None:
    """Compilation must not consume the budget it is supposed to precede."""
    step = _step(budget_warmup_steps=2)
    batch = _batch()
    step.train_step(**batch)
    step.train_step(**batch)
    assert step.elapsed_sec == 0.0
    step.train_step(**batch)
    assert step.elapsed_sec > 0.0


def test_the_default_warmup_matches_the_reference() -> None:
    """The reference leaves ELEVEN of its own steps unbilled.

    Its ``step`` starts at 0 (``train.py:539``) and increments at the bottom
    of the loop (``:598``), so the ``if step > 10`` at ``:576`` is False for
    updates one through eleven. Ours tests a counter already incremented, so
    the same eleven needs the field to say eleven -- at ten we would charge
    one update the comparison gives away, and run it a step short.
    """
    assert NanoChatTrainStep.Config().budget_warmup_steps == 11


def test_the_warmup_is_counted_in_steps_not_passes() -> None:
    """Otherwise accumulation silently shortens it by its own factor.

    The reference excludes eleven of its own steps (``train.py:576``, whose
    ``step`` increments below it). Counting passes here would exclude
    ``budget_warmup_steps / accumulate_passes`` -- 1.375 steps at the shipped
    geometry -- so the budget would pay for the compilation it skips.
    """
    step = _step(tokens_per_optimizer_step=4 * 8, budget_warmup_steps=1)
    assert step.accumulate_passes == 2
    batch = _batch()
    for _ in range(2):
        step.train_step(**batch)
    assert step.global_step == 1
    assert step.elapsed_sec == 0.0
    for _ in range(2):
        step.train_step(**batch)
    assert step.elapsed_sec > 0.0


def test_loop_side_work_is_charged_to_the_budget_past_warmup() -> None:
    """Loading is training time: the reference's clock brackets it too.

    Its ``next(train_loader)`` sits at ``train.py:550``, between the ``t0`` at
    543 and the ``t1`` at 573. Ours happens in the loop, outside the step, and
    measured at 0.160 of 1.683 s/step -- so a budget that skipped it would buy
    a tenth more steps than the comparison granted.
    """
    step = _step(budget_warmup_steps=1)
    batch = _batch()
    step.charge_budget(5.0)
    assert step.elapsed_sec == 0.0
    step.train_step(**batch)
    step.train_step(**batch)
    charged = step.elapsed_sec
    step.charge_budget(5.0)
    assert step.elapsed_sec >= charged + 5.0


def test_resuming_does_not_rerun_the_budget_warmup() -> None:
    """A resumed run must not get free, uncharged training.

    The warmup exclusion is gated on ``local_step``, so a resume that reset it
    would grant ``budget_warmup_steps`` more steps that cost no budget -- and a
    run resumed often enough would train unboundedly on a fixed budget, which
    is exactly the comparison this baseline exists to make.
    """
    step = _step(budget_warmup_steps=2)
    batch = _batch()
    for _ in range(4):
        step.train_step(**batch)
    charged = step.elapsed_sec
    assert charged > 0.0

    resumed = _step(budget_warmup_steps=2)
    resumed.load_state_dict(step.state_dict())
    resumed.train_step(**batch)
    assert resumed.elapsed_sec > charged


def test_progress_drives_the_learning_rate() -> None:
    """Every schedule reads budget progress, not step index.

    A budgeted run does not know its step count in advance, so a step-indexed
    schedule could not be written -- and one that crept in would anneal
    against a horizon that does not exist.
    """
    step = _step(train_budget_sec=100.0)
    initial = from_plain(
        cast(object, step.optimizer.param_groups[0]["initial_lr"]),
        float,
    )
    step.train_step(**_batch())
    assert from_plain(
        cast(object, step.optimizer.param_groups[0]["lr"]),
        float,
    ) == pytest.approx(initial)

    step.elapsed_sec = 75.0
    step.train_step(**_batch())
    assert (
        from_plain(cast(object, step.optimizer.param_groups[0]["lr"]), float) < initial
    )


def test_every_optimizer_members_rate_is_reported() -> None:
    """One ``lr`` would name whichever member the composite happens to list first.

    The recipe runs two algorithms at rates an order of magnitude apart -- the
    orthogonalizing member's is the one it is tuned on -- so a single number
    reports one and hides the other.
    """
    step = _step()
    metrics = step.train_step(**_batch()).get("metrics", {})
    rates = {name: value for name, value in metrics.items() if name.startswith("lr_")}
    assert set(rates) == {
        *(f"lr_{index}_fusedadamw" for index in range(4)),
        "lr_4_normuon",
    }
    assert rates["lr_4_normuon"] != rates["lr_0_fusedadamw"]


def test_weight_decay_anneals_with_the_budget() -> None:
    """Decay outliving the learning rate shrinks the final weights for nothing.

    Only the orthogonalizing member carries decay -- AdamW's is 0.0 in the
    recipe, since the tables it owns are mostly untouched by any one batch --
    so the annealing is asserted where there is something to anneal.
    """
    step = _step(train_budget_sec=100.0)
    decayed = [
        group
        for group in step.optimizer.param_groups
        if group.get("initial_weight_decay", 0.0) > 0
    ]
    assert decayed
    step.elapsed_sec = 99.0
    step.train_step(**_batch())
    for group in decayed:
        assert group["weight_decay"] < group["initial_weight_decay"]


def test_divergence_raises_rather_than_burning_the_budget() -> None:
    """A diverged language-model run does not recover.

    Left alone it would spend the whole budget proving that, and report a
    number as though it were a result.
    """
    step = _step(divergence_threshold=1e-6)
    with pytest.raises(RuntimeError, match="diverged"):
        step.train_step(**_batch())


def test_a_diverged_pass_is_caught_at_the_batch_it_belongs_to() -> None:
    """The guard reads once per UPDATE, so a mid-batch pass must still abort.

    Its loss is reduced on device and read at the boundary, so a pass that
    diverged and then recovered is still caught -- the last pass alone says
    nothing about the ones behind it.

    Read AFTER the update, where the reference reads it (train.py:565): the
    read stalls the CPU on the device, so doing it first leaves the optimizer
    un-enqueued while waiting. The run therefore stops one update later, which
    is the same guarantee -- that update ran on gradients whose loss was
    finite, and the diverged batch never reaches a second one.
    """
    step = _step(tokens_per_optimizer_step=4 * SEQ)
    step.config.divergence_threshold = 1e-6
    step.train_step(**_batch())
    assert step.global_step == 0
    with pytest.raises(RuntimeError, match="diverged"):
        step.train_step(**_batch())
    assert step.global_step == 1


def test_divergence_clears_the_pending_accumulation() -> None:
    """A caught divergence must not leave half a token batch behind.

    The guard zeroes the gradients, so the passes already accumulated are gone;
    leaving their COUNT would make the next update fire early, on a token batch
    smaller than the one the recipe is tuned against -- the invariant the
    divisibility check in ``finalize`` exists to hold.
    """
    step = _step(tokens_per_optimizer_step=4 * SEQ)
    step.train_step(**_batch())
    assert step._pending_passes == 1

    step.config.divergence_threshold = 1e-6
    with pytest.raises(RuntimeError, match="diverged"):
        step.train_step(**_batch())
    assert step._pending_passes == 0


def test_eval_returns_per_token_loss_for_the_metric() -> None:
    """The metric weights each token by its byte length, so it needs them unreduced."""
    step = _step()
    out = step.eval_loss(**_batch())
    assert out["model"].shape == (2, 8)


def test_state_round_trips_including_the_clock() -> None:
    """A resumed run must not re-anneal from the top.

    The clock drives every schedule, so restarting it would undo the decay
    already applied and train the tail at the full learning rate.
    """
    step = _step()
    step.train_step(**_batch())
    step.elapsed_sec = 42.0
    state = step.state_dict()

    restored = _step()
    restored.load_state_dict(state)
    assert restored.global_step == step.global_step
    assert restored.elapsed_sec == 42.0
    for (name, a), (_, b) in zip(
        step.model.named_parameters(),
        restored.model.named_parameters(),
        strict=True,
    ):
        assert torch.equal(a, b), name


@pytest.mark.compute_torch_compile
def test_a_compiled_run_checkpoints_in_the_form_it_reloads() -> None:
    """Compiling must not change what a checkpoint's keys are named.

    ``torch.compile`` returns a wrapper whose ``state_dict`` prefixes every key
    with ``_orig_mod``. Saving through one form and loading through the other
    fails on every parameter, which is a whole run lost at its first resume --
    and every other test here pins ``compile=None``, so nothing else sees it.
    """
    compiling = PartialConfig(torch.compile, backend="eager")
    step = _step(compile=compiling)
    step.train_step(**_batch())
    state = step.state_dict()
    assert not any(name.startswith("_orig_mod") for name in state["model"])

    restored = _step(compile=compiling)
    restored.load_state_dict(state)
    for (name, a), (_, b) in zip(
        step.model.named_parameters(),
        restored.model.named_parameters(),
        strict=True,
    ):
        assert torch.equal(a, b), name


def test_a_checkpoint_without_the_warmup_gate_is_refused() -> None:
    """A pre-fix checkpoint cannot say how much warmup it already spent.

    Resuming it would restart the exclusion and grant uncharged training, so
    the incompatibility is named rather than surfacing as a bare KeyError.
    """
    step = _step()
    state = dict(step.state_dict())
    del state["local_step"]
    with pytest.raises(ValueError, match="local_step"):
        step.load_state_dict(state)


def test_a_partial_accumulation_is_dropped_at_a_boundary() -> None:
    """Gradients must not mix across a pass over the data."""
    step = _step(tokens_per_optimizer_step=4 * SEQ)
    step.train_step(**_batch())
    step.on_epoch_end()
    assert all(p.grad is None for p in step.model.parameters())


def test_the_recipes_schedule_holds_then_decays_to_zero() -> None:
    """Flat while there is budget left, zero exactly at the end.

    Pinned against the CURVE the config injects, so a change of default shape
    fails here rather than silently retuning the recipe.
    """
    schedule = NanoChatTrainStep.Config().schedule.make()
    assert schedule(0.0) == 1.0
    assert schedule(0.25) == 1.0
    assert schedule(0.75) == pytest.approx(0.5)
    assert schedule(1.0) == 0.0


def test_the_selector_is_comparable_not_a_closure() -> None:
    """A closure's repr carries an address, so no two configs holding one are equal.

    Then every experiment would diff against its parent as changed.
    """
    assert nanochat_optimizer() == nanochat_optimizer()


def test_the_optimizer_recipe_matches_its_golden(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="nanochat_optimizer",
        config=nanochat_optimizer(),
    )


def _smoke_step(*, device: str = "cpu") -> NanoChatTrainStep:
    """Build the smoke experiment step on ``device``."""
    config = experiments.exp_smoke().step
    config.parallelism = NoParallel.Config(device=device)
    model = config.model
    assert isinstance(model, NanoChatLM.Config)
    model.channels_in = 4
    model.max_seq_len = 2
    model.vocab_size = 2
    attention = model.template.attn
    assert isinstance(attention, ValueGatedAttention.Config)
    attention.channels_head = 2
    attention.gate_channels = 4
    # Keep exp_smoke's two accumulation passes while shrinking the sequence.
    config.tokens_per_optimizer_step = 2 * config.rows_per_pass * model.max_seq_len
    torch.manual_seed(0)
    built = config.make()
    assert isinstance(built, NanoChatTrainStep)
    return built


def _smoke_batch(step: NanoChatTrainStep) -> dict[str, Tensor]:
    """One batch at the step's own geometry."""
    model = step.config.model
    torch.manual_seed(1)
    rows = torch.randint(
        0,
        model.vocab_size,
        (step.config.rows_per_pass, model.max_seq_len + 1),
    )
    return {"media": rows[:, :-1], "label": rows[:, 1:]}


class _SmokeSteps(nn.Module):
    """A module wrapper so the bfb harness can drive three training steps.

    The harness randomizes ``parameters()`` and snapshots ``state_dict()``, so
    the thing it is handed has to BE the model. Wrapping rather than passing
    the model directly lets the optimizer moments be constructed after
    randomization against those same tensors.
    """

    def __init__(self) -> None:
        super().__init__()
        self.step = _smoke_step()
        self.model = self.step.model

    @override
    def forward(self, batch: dict[str, Tensor], clock: list[float]) -> Tensor:
        """Run one step per clock reading; return the losses."""
        losses: list[Tensor] = []
        for elapsed in clock:
            self.step.elapsed_sec = elapsed
            losses.append(self.step.train_step(**batch)["loss"].reshape(1))
        return torch.cat(losses)


# Marked: an end-to-end freeze of three recipe updates at four channels; its 0.4 s
# on x86 is the op-by-op bitwise replay, not the model's size.
@pytest.mark.compute_training
def test_three_steps_bfb(regenerate_b4b: bool) -> None:
    """Freeze three optimizer steps of the recipe, end to end.

    The forward test artifacts in ``model_test`` freeze one pass. This freezes
    what that pass FEEDS: the backward, both optimizer members, the accumulated
    moment buffers, and the schedules. Minted over ``exp_smoke``, which differs
    from ``exp001`` only in size, so a change to any shared mechanism lands
    here.

    The budget clock is written before each step rather than left to run: every
    schedule reads ``elapsed_sec / train_budget_sec``, and that clock is a
    ``perf_counter`` reading (train_step.py:450, 483), so letting it run would
    freeze how fast this machine is. The readings span the whole budget because
    the trapezoid holds flat over the first half and then decays.
    """
    budget = experiments.exp_smoke().step.train_budget_sec
    clock = [fraction * budget for fraction in (0.0, 0.5, 1.0)]

    def run(module: nn.Module, batch: dict[str, Tensor]) -> Tensor:
        assert isinstance(module, _SmokeSteps)
        return module(batch, clock)

    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="three_steps",
        build_module=_SmokeSteps,
        build_input=lambda: _smoke_batch(_smoke_step()),
        seed=0,
        run=run,
    )


@pytest.mark.gpu_torch_cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_cuda_synchronize_path() -> None:
    _smoke_step(device="cuda")._synchronize()


def test_no_pending_divergence_and_gradient_clipping_paths() -> None:
    step = NanoChatTrainStep.__new__(NanoChatTrainStep)
    step.config = NanoChatTrainStep.Config()
    step._model = torch.nn.Linear(2, 3)
    step._pending_worst = None
    step._assert_not_diverged()
    step.clip = None
    assert step._clip_gradients() == {}
    step.clip = GlobalNormClip.Config(max_norm=1.0).make()
    parameter = next(step.model.parameters())
    parameter.grad = torch.ones_like(parameter)
    result = step._clip_gradients()
    assert isinstance(result["grad_norm"], Tensor)


def test_fused_ngram_binding_routes_every_table_to_rmsprop() -> None:
    trajectory = _EndpointTrajectory()
    step = trajectory._step
    assert isinstance(step.model, MemoryNanoChatLM)
    assert isinstance(step.optimizer, CompositeOptimizer)
    tables = step.model._tables()
    for table in tables:
        table.prepare_gradient_sinks(dirty_bitmaps=True)
    step._bind_ngram_gradients(step.model)
    members = step.optimizer.optimizers
    rmsprop = [member for member in members if isinstance(member, BiasCorrectedRMSProp)]
    assert rmsprop
    expected: set[Tensor] = set()
    expected_sinks: dict[Tensor, Tensor] = {}
    expected_bitmaps: dict[Tensor, Tensor] = {}
    for table in tables:
        for part, sink, bitmap in zip(
            table.tables,
            table.gradient_sinks,
            table.gradient_bitmaps,
            strict=True,
        ):
            assert isinstance(part, nn.Embedding)
            expected.add(part.weight)
            expected_sinks[part.weight] = sink
            expected_bitmaps[part.weight] = bitmap
    actual_sinks = {
        parameter: sink
        for member in rmsprop
        for parameter, sink in member.gradient_sinks.items()
    }
    actual_bitmaps = {
        parameter: bitmap
        for member in rmsprop
        for parameter, bitmap in member.gradient_bitmaps.items()
    }
    assert set(actual_sinks) == expected
    assert all(
        actual_sinks[parameter] is sink for parameter, sink in expected_sinks.items()
    )
    assert actual_bitmaps.keys() == expected_bitmaps.keys()
    assert all(
        actual_bitmaps[parameter] is bitmap
        for parameter, bitmap in expected_bitmaps.items()
    )

    for table in tables:
        table.gradient_bitmaps = []
    step._bind_ngram_gradients(step.model)
    assert all(not member.gradient_bitmaps for member in rmsprop)

    tables[0].gradient_sinks.pop()
    with pytest.raises(ValueError, match="zip\\(\\) argument"):
        step._bind_ngram_gradients(step.model)

    tables[0].prepare_gradient_sinks(dirty_bitmaps=True)
    step._bind_ngram_gradients(step.model)
    first = rmsprop[0]
    first.param_groups[0]["params"] = list[nn.Parameter]()
    with pytest.raises(
        ValueError,
        match=r"^Every fused n-gram table must route to RMSProp\.$",
    ):
        step._bind_ngram_gradients(step.model)


def test_a_fused_ngram_step_binds_its_table_sinks_at_construction() -> None:
    step = _EndpointTrajectory(fused_ngram=True)._step
    assert isinstance(step.model, MemoryNanoChatLM)
    assert isinstance(step.optimizer, CompositeOptimizer)
    expected = {
        part.weight: sink
        for table in step.model._tables()
        for part, sink in zip(table.tables, table.gradient_sinks, strict=True)
    }
    assert expected
    bound = {
        parameter: sink
        for member in step.optimizer.optimizers
        if isinstance(member, BiasCorrectedRMSProp)
        for parameter, sink in member.gradient_sinks.items()
    }
    assert bound.keys() == expected.keys()
    assert all(bound[parameter] is sink for parameter, sink in expected.items())


def _doubling_compile(function: Callable[..., Tensor]) -> Callable[..., Tensor]:
    """Stand in for a compiler whose output is visible: it doubles the loss."""

    def doubled(*args: object) -> Tensor:
        return 2 * function(*args)

    return doubled


def test_an_injected_compiler_wraps_model_and_loss_together() -> None:
    batch = _batch()
    compiled = _step(compile=PartialConfig(_doubling_compile)).train_loss(**batch)
    eager = _step().train_loss(**batch)
    torch.testing.assert_close(compiled["loss"], 2 * eager["loss"], rtol=0, atol=0)


def test_preprocess_moves_tensors_and_passes_other_values_through() -> None:
    step = _step()
    batch = _batch()
    moved = step.preprocess_batch({**batch, "valid_count": 2})
    assert moved["valid_count"] == 2
    media = moved["media"]
    assert isinstance(media, Tensor)
    assert media.device == step.device
    assert torch.equal(media, batch["media"])


@pytest.mark.parametrize(("device", "synced"), [("cuda", 1), ("cpu", 0)])
def test_a_cuda_step_waits_for_queued_device_work(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    synced: int,
) -> None:
    step = _step(parallelism=DeviceOnly.Config(device=device))
    synchronized: list[bool] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synchronized.append(True))
    step._synchronize()
    assert len(synchronized) == synced


def test_ngram_train_step_runs_one_cpu_update() -> None:
    step = _step(config=train_step.NgramTrainStep.Config())
    assert isinstance(step, train_step.NgramTrainStep)
    result = step.train_step(**_batch())
    assert result["loss"].shape == (1,)
    assert step.completed_updates == 1


def test_a_two_pass_update_charges_the_budget_and_guards_the_worst_pass() -> None:
    step = _step(tokens_per_optimizer_step=4 * SEQ)
    batch = _batch()
    batch["media"] = batch["media"][:, :2]
    batch["label"] = batch["label"][:, :2]
    first = step.train_step(**batch)
    assert step.global_step == 0
    assert not step.accumulation_complete
    assert first.get("metrics") == {}
    second = step.train_step(**batch)
    assert step.global_step == 1
    assert step.accumulation_complete
    assert second.get("metrics")
    assert step.elapsed_sec > 0
    step.config.divergence_threshold = 1e-6
    step.train_step(**batch)
    with pytest.raises(RuntimeError, match="diverged"):
        step.train_step(**batch)


def test_call_eval_and_partial_epoch_cleanup() -> None:
    step = _step(dtype_autocast=torch.bfloat16, tokens_per_optimizer_step=4 * SEQ)
    media = _batch()["media"]
    logits = step.call_eval(media=media)
    assert logits.shape == (2, SEQ, VOCAB)
    assert not step.model.training
    assert logits.is_inference()
    assert not torch.equal(logits, _step().call_eval(media=media))
    step.train_step(**_batch())
    assert not step.accumulation_complete
    assert step._pending_worst is not None
    step.on_epoch_end()
    assert step.accumulation_complete
    assert step._pending_worst is None
    assert all(parameter.grad is None for parameter in step.model.parameters())


def test_load_state_requires_budget_clock() -> None:
    step = NanoChatTrainStep.__new__(NanoChatTrainStep)
    with pytest.raises(ValueError, match="local_step"):
        step.load_state_dict({})


def test_bounded_cross_entropy_masks_ignored_targets_and_has_gradients() -> None:
    loss = train_step.BoundedTokenCrossEntropy.Config().make()
    logits = torch.tensor([[[-2.0, 1.0, 3.0], [1.0, -1.0, 2.0]]], requires_grad=True)
    labels = torch.tensor([[2, -1]])
    result = loss(logits, label=labels)["loss"]
    expected = torch.logsumexp(logits[0, 0].detach(), 0) - logits[0, 0, 2].detach()
    # The logits literal is one sequence, so the per-token loss is [1, tokens].
    torch.testing.assert_close(
        result,
        torch.stack((expected, torch.tensor(0.0))).reshape(1, 2),
    )
    result.sum().backward()
    assert logits.grad is not None
    assert torch.equal(logits.grad[0, 1], torch.zeros(3))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "train_budget_sec",
            0.0,
            "train_budget_sec must be finite and positive; got 0.0.",
        ),
        (
            "train_budget_sec",
            math.inf,
            "train_budget_sec must be finite and positive; got inf.",
        ),
        ("budget_warmup_steps", -1, "budget_warmup_steps must be at least 0; got -1."),
        (
            "momentum_warmup_steps",
            0,
            "momentum_warmup_steps must be at least 1; got 0.",
        ),
        ("rows_per_pass", 0, "rows_per_pass must be at least 1; got 0."),
        (
            "tokens_per_optimizer_step",
            0,
            "tokens_per_optimizer_step must be at least 1; got 0.",
        ),
        (
            "divergence_threshold",
            0.0,
            "divergence_threshold must be positive; got 0.0. Infinite disables it.",
        ),
        ("momentum_start", -0.1, "momentum_start must lie in [0, 1); got -0.1."),
        ("momentum_end", 1.0, "momentum_end must lie in [0, 1); got 1.0."),
    ],
)
def test_validate_rejects_the_first_invalid_value_with_its_exact_message(
    field: str,
    value: float,
    message: str,
) -> None:
    config = NanoChatTrainStep.Config()
    train_step._validate(config)
    setattr(config, field, value)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        train_step._validate(config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("train_budget_sec", 0.5),
        ("budget_warmup_steps", 0),
        ("momentum_warmup_steps", 1),
        ("momentum_start", 0.0),
        ("momentum_end", 0.0),
    ],
)
def test_validate_accepts_each_boundary_value(field: str, value: float) -> None:
    config = NanoChatTrainStep.Config()
    setattr(config, field, value)
    train_step._validate(config)


def test_validate_accepts_the_smallest_whole_pass_geometry() -> None:
    config = NanoChatTrainStep.Config()
    config.model.max_seq_len = 1
    config.rows_per_pass = 1
    config.tokens_per_optimizer_step = 1
    train_step._validate(config)


def test_validate_names_the_token_batch_that_no_whole_pass_count_reaches() -> None:
    config = NanoChatTrainStep.Config()
    config.model.max_seq_len = 100
    config.rows_per_pass = 3
    config.tokens_per_optimizer_step = 1_000
    message = (
        "tokens_per_optimizer_step=1000 is not divisible by rows_per_pass * "
        "max_seq_len=300, so no whole number of passes reaches the token batch."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        train_step._validate(config)


def _bounded_config(head: SoftCap.Config | Linear.Config) -> NanoChatTrainStep.Config:
    config = NanoChatTrainStep.Config()
    config.loss = train_step.BoundedTokenCrossEntropy.Config(logit_upper_bound=15.0)
    config.model.lm_head = head
    return config


@pytest.mark.parametrize(
    "head",
    [
        SoftCap.Config(cap=15.0),
        SoftCap.Config(cap=0.5),
        # The output amplitude bounds the logits; the inherited ``cap`` only divides.
        ScaledSoftCap.Config(cap=100.0, output_cap=15.0),
        ScaledSoftCap.Config(cap=100.0, output_cap=-15.0),
    ],
)
def test_bounded_loss_accepts_a_readout_within_its_bound(
    head: SoftCap.Config | Linear.Config,
) -> None:
    train_step._validate(_bounded_config(head))


@pytest.mark.parametrize(
    "head",
    [
        SoftCap.Config(cap=0.0),
        SoftCap.Config(cap=-1.0),
        SoftCap.Config(cap=16.0),
        ScaledSoftCap.Config(cap=1.0, output_cap=16.0),
        Linear.Config(),
    ],
)
def test_bounded_loss_rejects_a_readout_outside_its_bound(
    head: SoftCap.Config | Linear.Config,
) -> None:
    message = (
        "BoundedTokenCrossEntropy requires a symmetric readout bound no larger "
        "than logit_upper_bound. Use TokenCrossEntropy for an unbounded readout."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        train_step._validate(_bounded_config(head))


def test_an_integer_rate_is_rescaled_with_width() -> None:
    config = NanoChatTrainStep.Config()
    config.model.channels_in = 192
    member = PartialConfig(FusedAdamW, lr=1, width_scaled=True)
    config.optimizer = CompositeOptimizer.Config(optimizers=[member])
    config.adam_lr_tuned_at_channels = 768
    finalized = config.finalize().optimizer
    assert isinstance(finalized, CompositeOptimizer.Config)
    (scaled,) = finalized.optimizers
    assert isinstance(scaled, PartialConfig)
    assert from_plain(cast(object, scaled.lr), float) == 1 / (192 / 768) ** 0.5


def test_a_scaled_member_without_a_numeric_rate_is_refused() -> None:
    config = NanoChatTrainStep.Config()
    member = PartialConfig(FusedAdamW, width_scaled=True)
    config.optimizer = CompositeOptimizer.Config(optimizers=[member])
    with pytest.raises(TypeError, match="numeric lr"):
        config.finalize()


def test_train_loss_scores_without_updating() -> None:
    step = _step()
    step.model.eval()
    batch = _batch()
    label = batch["label"]
    before = [parameter.detach().clone() for parameter in step.model.parameters()]
    result = step.train_loss(**batch)
    assert result["loss"].shape == (1,)
    assert result["model"].shape == label.shape
    assert step.model.training
    assert not result["loss"].requires_grad
    assert all(parameter.grad is None for parameter in step.model.parameters())
    after = list(step.model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))


def test_bounded_cross_entropy_refuses_an_unsupported_dtype() -> None:
    config = train_step.BoundedTokenCrossEntropy.Config(dtype=torch.float64)
    with pytest.raises(ValueError, match="bfloat16, float16, or float32"):
        config.make()


def test_learning_rates_reports_a_plain_optimizer() -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 3))
    optimizer = torch.optim.SGD([parameter], lr=0.25)
    assert train_step._learning_rates(optimizer) == {"all": 0.25}


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
