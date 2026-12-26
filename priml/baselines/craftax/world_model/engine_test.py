"""Check the sampling engine against the training forward (the design's five tests).

The fourth, Gumbel-max frequencies, lives with ``gumbel_max`` in priml's
``math/probability_test.py``.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override

import dataclasses

from torch import Tensor, nn

import pytest
import torch

from priml.baselines.craftax.accelerator import cuda_calls
from priml.baselines.craftax.testing import fill_portable
from priml.baselines.craftax.world_model.attention import VarlenAttention
from priml.baselines.craftax.world_model.batch import Kind, Segment, pack_windows
from priml.baselines.craftax.world_model.engine import (
    Control,
    Decision,
    Engine,
    GraphedStep,
    Prefix,
    StartResult,
)
from priml.baselines.craftax.world_model.loss import cell_nll, scalar_nll
from priml.baselines.craftax.world_model.model import DecoderBlock, WorldModel
from priml.baselines.craftax.world_model.schema import done_id, number_id
from priml.baselines.craftax.world_model.scripts.engine_checks import (
    forced_control,
    no_done,
    segment_prefix,
)
from priml.baselines.craftax.world_model.testing import (
    FakeStream,
    ScriptedCuda,
    random_segment,
    row_state,
    small_schema,
    tiny_config,
    tiny_model,
)
from priml.model.attention.attention import Attention
from priml.model.attention.kernel import Sdpa, SdpaNaive
from priml.model.attention.rope import RoPE
from priml.model.norm import RMSNorm
from priml.model.transformer.block import TransformerBlock
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.devices import fake_accelerator
from priml.testing.golden import assert_tensor_golden


if TYPE_CHECKING:
    from collections.abc import Callable


_CWD: Final[Path] = Path(__file__).resolve().parent


@pytest.mark.parametrize("untied_output", [False, True])
def test_teacher_forced_log_probs_match_training_forward(untied_output: bool) -> None:
    schema = small_schema()
    # Two layers in each stack, so a cache or cross-attention memory shared
    # across layers diverges from the training forward.
    model = tiny_model(
        schema,
        global_layers=2,
        local_layers=2,
        untied_output=untied_output,
    )
    # Built norms scale by 1, under which a norm the engine applies in the wrong
    # place, or two swapped, changes nothing.
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name:
                parameter.uniform_(0.5, 1.5, generator=generator)
    segment = random_segment(schema, 2, seed=1, terminal=True)
    batch = pack_windows([[segment]], t_g=5, s_max=1)
    with torch.no_grad():
        logits = model.logits(batch)
    expected_action = logits.action[0].log_softmax(-1)
    expected = _local_log_probs(model, logits.local, segment=segment)
    engine = Engine(model, rows=1, t_max=16, generator=torch.Generator().manual_seed(0))
    begun = engine.start(forced_control(engine, segment, 0))
    torch.testing.assert_close(begun.job.logp[0, 2:], expected[0, 2:])
    torch.testing.assert_close(begun.job.logp[0, :2], torch.zeros(2))
    decisions = [
        engine.decide(forced_control(engine, segment, step)) for step in range(2)
    ]
    for step, decision in enumerate(decisions):
        obs = int((batch.kind[0] == Kind.OBS).nonzero()[step, 0])
        action = int(segment.actions[step])
        torch.testing.assert_close(
            decision.action_logp[0],
            expected_action[obs, action],
            rtol=0,
            atol=1e-5,
        )
        scored = 2 if step == 1 else schema.local_slots
        torch.testing.assert_close(
            decision.job.logp[0, :scored],
            expected[step + 1, :scored],
            rtol=0,
            atol=1e-4,
        )
    assert bool((decisions[1].job.logp[0, 2:] == 0).all())
    assert bool(engine.state.needs_start[0])


def test_a_decoder_with_grouped_key_heads_decodes_as_its_training_forward() -> None:
    schema = small_schema()
    config = tiny_config(schema)
    block = config.decoder.stack.block
    assert isinstance(block, DecoderBlock.Config)
    assert isinstance(block.attn, Attention.Config)
    block.attn.num_heads_kv = 2
    torch.manual_seed(0)
    model = config.make().eval()
    attn = model.decoder.stack.blocks[0].get_submodule("attn")
    assert isinstance(attn, Attention)
    assert attn.num_heads > attn.num_heads_kv == 2
    segment = random_segment(schema, 1, seed=1)
    batch = pack_windows([[segment]], t_g=3, s_max=1)
    with torch.no_grad():
        local = model.logits(batch).local
    expected = _local_log_probs(model, local, segment=segment)
    engine = Engine(model, rows=1, t_max=8, generator=torch.Generator())
    engine.start(forced_control(engine, segment, 0))
    logp = engine.decide(forced_control(engine, segment, 0)).job.logp
    torch.testing.assert_close(logp[0], expected[1], rtol=0, atol=1e-4)


def test_the_engine_matches_its_golden(regenerate_b4b: bool) -> None:
    """A tiny model's first free-running decision in two rows, frozen.

    The engine this one was ported from matched it bit for bit on a trained
    checkpoint (a check retired with its full-size fixture). The golden holds
    the port's own values from portable weights, computed in float64, so they
    hold on every host: the start and act jobs' tokens and log-probabilities,
    and the actions.
    """
    # Outside the float64 mode: ``tiny_model`` caches the weights it draws, and the
    # mode's would then reach every later test in the process.
    model = tiny_model(small_schema())
    with host_agnostic_numerics():
        fill_portable(model, seed=73)
        engine = Engine(
            model,
            rows=2,
            t_max=16,
            generator=torch.Generator().manual_seed(5),
        )
        start, decision = engine.step(engine.control())
    assert_tensor_golden(
        _CWD / "testdata" / "engine_tiny.pt",
        {
            "start/tokens": start.job.tokens,
            "start/logp": start.job.logp,
            "actions": decision.action,
            "action_logp": decision.action_logp,
            "tokens": decision.job.tokens,
            "logp": decision.job.logp,
        },
        regenerate=regenerate_b4b,
    )


def test_an_engine_runs_on_its_models_device_in_its_dtype() -> None:
    """``meta`` stands in for a GPU: combining it with a host tensor raises."""
    meta = torch.device("meta")
    model = tiny_model(small_schema(), global_layers=2).to(meta, torch.bfloat16)
    engine = Engine(model, rows=3, t_max=8, generator=torch.Generator())
    engine.reset(torch.tensor([True, False, True]))
    engine.prefill(
        torch.tensor([0, 2]),
        Prefix(
            # small_schema shows 3 cells; Prefix holds one action fewer than frames.
            cells=torch.zeros(2, 3, 3, 8, dtype=torch.uint8),
            aux=torch.zeros(2, 3, 4, dtype=torch.int16),
            actions=torch.zeros(2, 2, dtype=torch.uint8),
            starts_episode=True,
        ),
    )
    engine.start(engine.control())
    decision = engine.decide(engine.control())
    assert decision.action.device == decision.job.tokens.device == meta
    outcome = engine.outcome(decision.job.tokens)
    tokens = engine.job_tokens(
        reward=outcome.reward,
        done=outcome.done,
        cells=outcome.cells,
        aux=outcome.aux,
    )
    assert tokens.device == meta
    assert engine.state.keys.dtype == engine.state.values.dtype == torch.bfloat16


def test_rows_named_on_the_host_reset_on_the_engines_device() -> None:
    model = tiny_model(small_schema())
    with fake_accelerator("the engine"):
        engine = Engine(model.cuda(), rows=2, t_max=8, generator=torch.Generator())
        engine.reset(torch.tensor([True, False]))
        assert engine.state.needs_start.device.type == "cuda"


def test_a_control_forces_nothing_and_leaves_every_row_active() -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=2,
        t_max=8,
        generator=torch.Generator(),
    )
    control = engine.control()
    assert control.active.all()
    assert control.start_forced.shape == control.job_forced.shape == (2, 9)
    for forced in (control.start_forced, control.action_forced, control.job_forced):
        assert not forced.any()


def test_job_tokens_are_the_ids_outcome_reads_back() -> None:
    schema = small_schema()
    engine = Engine(tiny_model(schema), rows=1, t_max=8, generator=torch.Generator())
    segment = random_segment(schema, 2, seed=3)
    reward, done = torch.tensor([-1, 234]), torch.tensor([False, True])
    cells, aux = segment.cells[:2], segment.aux[:2]
    tokens = engine.job_tokens(reward=reward, done=done, cells=cells, aux=aux)
    assert tokens.shape == (2, schema.local_slots, len(schema.cell_fields))
    assert tokens[:, 0, 0].tolist() == [number_id(-1), number_id(234)]
    assert tokens[:, 1, 0].tolist() == [done_id(done=False), done_id(done=True)]
    offsets = torch.tensor([field.offset for field in schema.cell_fields])
    assert torch.equal(tokens[:, 2:5], cells.long() + offsets)
    assert torch.equal(tokens[:, 5:, 0], aux.long() + number_id(0))
    single = torch.cat([tokens[:, :2], tokens[:, 5:]], dim=1)
    assert not single[..., 1:].any()
    outcome = engine.outcome(tokens)
    assert torch.equal(outcome.reward, reward)
    assert torch.equal(outcome.done, done)
    assert torch.equal(outcome.cells, cells.long())
    assert torch.equal(outcome.aux, aux.long())


@pytest.mark.parametrize("t_max", [4, 10])
def test_a_window_too_short_or_not_whole_decisions_is_refused(t_max: int) -> None:
    with pytest.raises(ValueError, match="multiple of 4, at least 8"):
        Engine(
            tiny_model(small_schema()),
            rows=1,
            t_max=t_max,
            generator=torch.Generator(),
        )


def test_a_schema_without_the_reward_and_done_prefix_is_refused() -> None:
    model = tiny_model(small_schema())
    model.schema = dataclasses.replace(model.schema, prefix_names=(), prefix_ranges=())
    with pytest.raises(ValueError, match="reward and done prefix"):
        Engine(model, rows=1, t_max=8, generator=torch.Generator())


def test_a_cross_attention_with_grouped_key_heads_is_refused() -> None:
    model = tiny_model(small_schema())
    block = model.decoder.stack.blocks[0]
    assert isinstance(block, DecoderBlock)
    block.cross_attn = Attention.Config(
        channels_in=16,
        num_heads=4,
        num_heads_kv=2,
    ).make()
    with pytest.raises(ValueError, match="as many key heads as query heads"):
        Engine(model, rows=1, t_max=8, generator=torch.Generator())


@pytest.mark.parametrize("cross", [False, True])
def test_decoder_attention_on_another_kernel_is_refused(cross: bool) -> None:
    model = tiny_model(small_schema())
    block = model.decoder.stack.blocks[0]
    assert isinstance(block, DecoderBlock)
    attention = block.cross_attn if cross else block.attn
    assert isinstance(attention, Attention)
    attention.attn_kernel = SdpaNaive()
    with pytest.raises(ValueError, match="decoder attention as Sdpa"):
        Engine(model, rows=1, t_max=8, generator=torch.Generator())


def test_global_attention_on_another_kernel_is_refused() -> None:
    model = tiny_model(small_schema())
    block = model.transformer.blocks[0]
    assert isinstance(block, TransformerBlock)
    assert isinstance(block.attn, VarlenAttention)
    block.attn.attn_kernel = _OtherVarlen(Sdpa.Config())
    with pytest.raises(ValueError, match="global attention as Sdpa"):
        Engine(model, rows=1, t_max=8, generator=torch.Generator())


def test_a_decoder_stack_with_an_input_projection_is_refused() -> None:
    model = tiny_model(small_schema())
    model.decoder.stack.proj_in = nn.Linear(16, 16)
    with pytest.raises(ValueError, match="without an input projection"):
        Engine(model, rows=1, t_max=8, generator=torch.Generator())


@pytest.mark.parametrize("layout", ["post-norm", "split-projections", "normed-output"])
def test_a_global_block_laid_out_otherwise_is_refused(layout: str) -> None:
    model = tiny_model(small_schema())
    block = model.transformer.blocks[0]
    assert isinstance(block, TransformerBlock)
    assert isinstance(block.attn, VarlenAttention)
    if layout == "post-norm":
        block.prenorm = False
    elif layout == "split-projections":
        block.attn.split_qkv_projection = True
    else:
        block.attn.norm_out = RMSNorm.Config(channels_in=2).make()
    with pytest.raises(ValueError, match="pre-norm global blocks"):
        Engine(model, rows=1, t_max=8, generator=torch.Generator())


@pytest.mark.parametrize("layout", ["split-projections", "rotary", "normed-output"])
def test_a_decoder_self_attention_laid_out_otherwise_is_refused(layout: str) -> None:
    model = tiny_model(small_schema())
    block = model.decoder.stack.blocks[0]
    assert isinstance(block, DecoderBlock)
    assert isinstance(block.attn, Attention)
    if layout == "split-projections":
        block.attn.split_qkv_projection = True
    elif layout == "rotary":
        block.attn.rope = RoPE.Config(channels_head=4).make()
    else:
        block.attn.norm_out = RMSNorm.Config(channels_in=2).make()
    with pytest.raises(ValueError, match="decoder self-attention with a fused QKV"):
        Engine(model, rows=1, t_max=8, generator=torch.Generator())


def test_a_prefix_past_the_window_keeps_its_last_quarter() -> None:
    schema = small_schema()
    model = tiny_model(schema, global_layers=2)
    segment = random_segment(schema, 7, seed=29)
    long = Engine(model, rows=1, t_max=16, generator=torch.Generator())
    long.prefill(torch.tensor([0]), segment_prefix(segment))
    assert int(long.state.length[0]) == 8
    assert int(long.state.count[0]) == 4
    kept = Engine(model, rows=1, t_max=16, generator=torch.Generator())
    kept.prefill(
        torch.tensor([0]),
        Prefix(
            cells=segment.cells[None, 3:],
            aux=segment.aux[None, 3:],
            actions=segment.actions[None, 3:],
            starts_episode=False,
        ),
    )
    _assert_same_decision(long, kept, seed=30)


def test_a_row_run_past_its_window_never_writes_another_rows_cache() -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=2,
        t_max=8,
        generator=torch.Generator().manual_seed(27),
    )
    engine.step(no_done(engine))
    before = row_state(engine, row=1)
    control = no_done(engine)
    control.active[1] = False
    for _ in range(4):
        engine.decide(control)
    assert int(engine.state.length[0]) == 11
    after = row_state(engine, row=1)
    for name, value in before.items():
        assert torch.equal(after[name], value), name


def test_prefill_then_step_equals_step_only() -> None:
    schema = small_schema()
    model = tiny_model(schema, global_layers=2)
    segment = random_segment(schema, 3, seed=2)
    stepped = Engine(model, rows=1, t_max=16, generator=torch.Generator())
    stepped.start(forced_control(stepped, segment, 0))
    for step in range(3):
        stepped.decide(forced_control(stepped, segment, step))
    prefilled = Engine(model, rows=1, t_max=16, generator=torch.Generator())
    prefilled.prefill(torch.tensor([0]), segment_prefix(segment))
    assert torch.equal(prefilled.state.length, stepped.state.length)
    assert torch.equal(prefilled.state.cells, stepped.state.cells)
    _assert_same_decision(prefilled, stepped, seed=7)


def test_resetting_one_row_leaves_other_rows_unchanged() -> None:
    model = tiny_model(small_schema())
    plain, reset = (
        Engine(model, rows=2, t_max=32, generator=torch.Generator().manual_seed(3))
        for _ in range(2)
    )
    _assert_reset_is_row_local(
        _reset_run(plain, plain.step, reset=False),
        _reset_run(reset, reset.step, reset=True),
    )


@pytest.mark.gpu_torch_cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_graphed_reset_leaves_other_rows_unchanged() -> None:
    model = tiny_model(small_schema()).cuda()
    generator = torch.cuda.default_generators[0]
    runs: list[list[tuple[StartResult, Decision]]] = []
    for reset in (False, True):
        engine = Engine(model, rows=2, t_max=32, generator=generator)
        replay = GraphedStep(engine, cuda=cuda_calls())
        generator.manual_seed(3)
        runs.append(_reset_run(engine, replay, reset=reset))
    _assert_reset_is_row_local(*runs)


def test_a_graphed_step_on_another_generator_is_refused() -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=2,
        t_max=16,
        generator=torch.Generator(),
    )
    cuda = ScriptedCuda(generator=torch.Generator())
    cuda.engine = engine
    with pytest.raises(
        ValueError,
        match=r"^A graphed engine samples from its default CUDA generator\.$",
    ):
        GraphedStep(engine, cuda=cuda.calls())
    assert cuda.log == []


def test_a_graphed_step_captures_once_and_replays_eager_steps_into_its_buffers() -> (
    None
):
    """Two idle warmups on the side stream, then three captures there, on its device.

    The generator stands where two warmups leave it when the first capture
    begins.
    """
    model = tiny_model(small_schema())
    eager = Engine(model, rows=2, t_max=16, generator=torch.Generator())
    graphed = Engine(model, rows=2, t_max=16, generator=torch.Generator())
    cuda = ScriptedCuda(generator=graphed.generator)
    cuda.engine = graphed
    waited: list[torch.device] = []

    def current_stream(device: torch.device) -> FakeStream:
        waited.append(device)
        return cuda.current_stream(device)

    calls = dataclasses.replace(cuda.calls(), current_stream=current_stream)
    replay = GraphedStep(graphed, cuda=calls, warmup=2)
    assert set(waited) == {torch.device("cpu")}
    assert cuda.devices == [torch.device("cpu")]
    assert cuda.log == [
        "enter cpu",
        "side on cpu at 0",
        "side waits main",
        "enter side",
        "exit side",
        "main waits side",
        "capture 0 on side global",
        "capture 1 on side global",
        "capture 2 on side global",
        "exit cpu",
    ]
    twin = Engine(model, rows=2, t_max=16, generator=torch.Generator())
    idle = twin.control()
    idle.active.zero_()
    for _ in range(2):
        twin.start(idle)
        twin.decide(idle)
    assert torch.equal(cuda.generator_at_capture[0], twin.generator.get_state())
    for graph, method, buffer in zip(
        cuda.graphs,
        ("start", "skip_start", "decide"),
        (replay._start, replay._skip, replay._decision),
        strict=True,
    ):
        graph.run = partial(_rerun, getattr(graphed, method), replay._control, buffer)
    cuda.log.clear()
    outputs: list[list[tuple[StartResult, Decision]]] = []
    returned: list[tuple[StartResult, Decision]] = []
    for engine, step in ((eager, eager.step), (graphed, replay)):
        engine.generator.manual_seed(21)
        ending = no_done(engine)
        ending.job_tokens[1, 1, 0] = done_id(done=True)
        controls = [no_done(engine), no_done(engine), ending, no_done(engine)]
        # Cloned as returned: a graphed step overwrites its outputs at the next call.
        results = [(result, _clone_step(*result)) for result in map(step, controls)]
        if engine is graphed:
            returned = [result for result, _ in results]
        outputs.append([clone for _, clone in results])
    assert len(cuda.graphs) == 3
    assert [graph.captures for graph in cuda.graphs] == [1, 1, 1]
    assert cuda.log == [
        event
        for start in (0, 1, 1, 0)
        for event in ("enter cpu", f"replay {start}", "replay 2", "exit cpu")
    ]
    assert [start for start, _ in returned] == [
        replay._start,
        replay._skip,
        replay._skip,
        replay._start,
    ]
    assert all(decision is replay._decision for _, decision in returned)
    for (start_a, decision_a), (start_b, decision_b) in zip(
        outputs[0],
        outputs[1],
        strict=True,
    ):
        assert torch.equal(start_a.started, start_b.started)
        assert torch.equal(start_a.job.tokens, start_b.job.tokens)
        assert torch.equal(start_a.job.logp, start_b.job.logp)
        assert torch.equal(decision_a.action, decision_b.action)
        assert torch.equal(decision_a.job.tokens, decision_b.job.tokens)
        assert torch.equal(decision_a.job.logp, decision_b.job.logp)


def test_step_runs_the_start_job_only_when_a_row_begins_an_episode() -> None:
    engine = _RecordingEngine(
        tiny_model(small_schema()),
        rows=2,
        t_max=16,
        generator=torch.Generator().manual_seed(20),
    )
    begun = [engine.step(no_done(engine))[0] for _ in range(2)]
    engine.reset(torch.tensor([False, True]))
    idle = no_done(engine)
    idle.active[1] = False
    begun.append(engine.step(idle)[0])
    begun.append(engine.step(no_done(engine))[0])
    assert [row.tolist() for row in engine.starts] == [[True, True], [False, True]]
    assert [b.started.tolist() for b in begun] == [
        [True, True],
        [False, False],
        [False, False],
        [False, True],
    ]


@pytest.mark.gpu_torch_cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_graphed_step_replays_eager_steps() -> None:
    model = tiny_model(small_schema()).cuda()
    generator = torch.cuda.default_generators[0]
    eager = Engine(model, rows=2, t_max=16, generator=generator)
    graphed = Engine(model, rows=2, t_max=16, generator=generator)
    replay = GraphedStep(graphed, cuda=cuda_calls())
    outputs: list[list[tuple[StartResult, Decision]]] = []
    for engine, step in ((eager, eager.step), (graphed, replay)):
        generator.manual_seed(21)
        ending = no_done(engine)
        ending.job_tokens[1, 1, 0] = done_id(done=True)
        controls = [no_done(engine), no_done(engine), ending, no_done(engine)]
        outputs.append([_clone_step(*step(control)) for control in controls])
    for (start_a, decision_a), (start_b, decision_b) in zip(
        outputs[0],
        outputs[1],
        strict=True,
    ):
        assert torch.equal(start_a.started, start_b.started)
        assert torch.equal(start_a.job.tokens, start_b.job.tokens)
        torch.testing.assert_close(start_a.job.logp, start_b.job.logp)
        assert torch.equal(decision_a.action, decision_b.action)
        assert torch.equal(decision_a.job.tokens, decision_b.job.tokens)
        torch.testing.assert_close(decision_a.job.logp, decision_b.job.logp)
    assert [start.started.tolist() for start, _ in outputs[1]] == [
        [True, True],
        [False, False],
        [False, False],
        [False, True],
    ]


@pytest.mark.gpu_torch_cuda
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_graphed_step_on_a_device_not_current_replays_eager_steps() -> None:
    assert torch.cuda.current_device() == 0
    model = tiny_model(small_schema()).to("cuda:1")
    generator = torch.cuda.default_generators[model.start.device.index or 0]
    eager = Engine(model, rows=2, t_max=16, generator=generator)
    graphed = Engine(model, rows=2, t_max=16, generator=generator)
    replay = GraphedStep(graphed, cuda=cuda_calls())
    outputs: list[list[tuple[StartResult, Decision]]] = []
    for engine, step in ((eager, eager.step), (graphed, replay)):
        generator.manual_seed(28)
        outputs.append([_clone_step(*step(no_done(engine))) for _ in range(3)])
    for (start_a, decision_a), (start_b, decision_b) in zip(
        outputs[0],
        outputs[1],
        strict=True,
    ):
        assert torch.equal(start_a.job.tokens, start_b.job.tokens)
        assert torch.equal(decision_a.action, decision_b.action)
        assert torch.equal(decision_a.job.tokens, decision_b.job.tokens)


def test_fixed_seed_reproduces_identical_tokens() -> None:
    model = tiny_model(small_schema())
    first = Engine(model, rows=2, t_max=32, generator=torch.Generator().manual_seed(5))
    second = Engine(model, rows=2, t_max=32, generator=torch.Generator().manual_seed(5))
    for _ in range(3):
        start_a, decision_a = first.step(first.control())
        start_b, decision_b = second.step(second.control())
        assert torch.equal(start_a.job.tokens, start_b.job.tokens)
        assert torch.equal(decision_a.action, decision_b.action)
        assert torch.equal(decision_a.job.tokens, decision_b.job.tokens)
        assert torch.equal(decision_a.job.logp, decision_b.job.logp)


def test_long_episode_reprefills_last_quarter_from_position_zero() -> None:
    schema = small_schema()
    model = tiny_model(schema, global_layers=2)
    engine = Engine(model, rows=1, t_max=8, generator=torch.Generator().manual_seed(6))
    engine.start(engine.control())
    frames: list[tuple[Tensor, Tensor]] = []
    actions: list[Tensor] = []
    for _ in range(3):
        assert engine.ensure_room() >= 1
        frames.append((engine.state.cells[0].clone(), engine.state.aux[0].clone()))
        actions.append(engine.decide(no_done(engine)).action[0])
    assert int(engine.state.length[0]) == 7
    assert engine.ensure_room() == 2
    assert int(engine.state.length[0]) == 4
    fresh = Engine(model, rows=1, t_max=8, generator=torch.Generator())
    kept_cells = [cells for cells, _ in frames[1:]] + [engine.state.cells[0]]
    kept_aux = [aux for _, aux in frames[1:]] + [engine.state.aux[0]]
    fresh.prefill(
        torch.tensor([0]),
        Prefix(
            cells=torch.stack(kept_cells)[None],
            aux=torch.stack(kept_aux)[None],
            actions=torch.stack(actions[1:])[None],
            starts_episode=False,
        ),
    )
    _assert_same_decision(fresh, engine, seed=8)


def test_reprefill_after_a_wrapped_prefill_keeps_the_last_quarter() -> None:
    schema = small_schema()
    model = tiny_model(schema, global_layers=2)
    engine = Engine(
        model,
        rows=1,
        t_max=16,
        generator=torch.Generator().manual_seed(15),
    )
    segment = random_segment(schema, 7, seed=16, starts=False)
    engine.prefill(torch.tensor([0]), segment_prefix(segment))
    assert engine.ensure_room() == 1
    action = engine.decide(no_done(engine)).action
    assert int(engine.state.length[0]) == 16
    assert engine.ensure_room() == 4
    assert int(engine.state.length[0]) == 8
    fresh = Engine(model, rows=1, t_max=16, generator=torch.Generator())
    fresh.prefill(
        torch.tensor([0]),
        Prefix(
            cells=torch.cat([segment.cells[4:].long(), engine.state.cells])[None],
            aux=torch.cat([segment.aux[4:].long(), engine.state.aux])[None],
            actions=torch.cat([segment.actions[4:].long(), action])[None],
            starts_episode=False,
        ),
    )
    _assert_same_decision(fresh, engine, seed=17)


def test_ensure_room_reprefills_full_rows_a_few_at_a_time() -> None:
    schema = small_schema()
    model = tiny_model(schema, global_layers=2)
    segments = [random_segment(schema, 7, seed=s, starts=False) for s in (20, 21, 22)]
    calls: list[int] = []
    states: list[list[dict[str, Tensor]]] = []
    for prefill_rows in (2, 3):
        engine = _RecordingEngine(
            model,
            rows=3,
            t_max=16,
            generator=torch.Generator().manual_seed(23),
            prefill_rows=prefill_rows,
        )
        for row, segment in enumerate(segments):
            engine.prefill(torch.tensor([row]), segment_prefix(segment))
        engine.decide(no_done(engine))
        assert engine.state.length.tolist() == [16] * 3
        engine.prefills.clear()
        engine.ensure_room()
        calls += engine.prefills
        states.append([row_state(engine, row=row) for row in range(3)])
    assert calls == [2, 1, 3]
    for chunked, whole in zip(states[0], states[1], strict=True):
        for name, value in whole.items():
            torch.testing.assert_close(chunked[name], value, msg=name)


def test_full_rows_keep_their_cache_through_the_start_step() -> None:
    schema = small_schema()
    engine = Engine(
        tiny_model(schema),
        rows=2,
        t_max=8,
        generator=torch.Generator().manual_seed(12),
    )
    segments = [random_segment(schema, 3, seed=seed, starts=False) for seed in (13, 14)]
    engine.prefill(
        torch.tensor([0, 1]),
        Prefix(
            cells=torch.stack([s.cells for s in segments]),
            aux=torch.stack([s.aux for s in segments]),
            actions=torch.stack([s.actions for s in segments]),
            starts_episode=False,
        ),
    )
    assert engine.ensure_room() == 1
    engine.decide(no_done(engine))
    assert engine.state.length.tolist() == [8, 8]
    full = row_state(engine, row=0), row_state(engine, row=1)
    engine.start(engine.control())
    for row, before in enumerate(full):
        after = row_state(engine, row=row)
        for name, value in before.items():
            assert torch.equal(after[name], value), (row, name)


def test_inactive_rows_keep_their_state_when_their_job_ends() -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=2,
        t_max=16,
        generator=torch.Generator().manual_seed(9),
    )
    engine.step(no_done(engine))
    before = row_state(engine, row=1)
    control = no_done(engine)
    control.job_tokens[:, 1, 0] = done_id(done=True)
    control.active[1] = False
    engine.step(control)
    after = row_state(engine, row=1)
    for name, value in before.items():
        assert torch.equal(after[name], value), name
    assert int(engine.state.length[0]) == 5
    assert engine.start(engine.control()).started.tolist() == [True, False]


def test_start_forces_tokens_only_in_starting_rows() -> None:
    schema = small_schema()
    engine = Engine(
        tiny_model(schema),
        rows=2,
        t_max=16,
        generator=torch.Generator().manual_seed(18),
    )
    engine.step(no_done(engine))
    engine.reset(torch.tensor([True, False]))
    control = forced_control(engine, random_segment(schema, 1, seed=19), 0)
    begun = engine.start(control)
    assert begun.started.tolist() == [True, False]
    assert torch.equal(begun.job.tokens[0], control.start_tokens[0])
    assert not torch.equal(begun.job.tokens[1, 2:], control.start_tokens[1, 2:])


def test_copied_row_scores_forced_tokens_like_its_source() -> None:
    schema = small_schema()
    engine = Engine(
        tiny_model(schema),
        rows=2,
        t_max=16,
        generator=torch.Generator().manual_seed(10),
    )
    engine.step(no_done(engine))
    engine.copy_row(0, 1)
    segment = random_segment(schema, 1, seed=11)
    decision = engine.decide(forced_control(engine, segment, 0))
    torch.testing.assert_close(decision.job.logp[0], decision.job.logp[1])
    torch.testing.assert_close(decision.action_logp[0], decision.action_logp[1])


def test_set_frame_replaces_the_frame_the_next_decision_encodes() -> None:
    schema = small_schema()
    engine = Engine(
        tiny_model(schema),
        rows=2,
        t_max=16,
        generator=torch.Generator().manual_seed(24),
    )
    engine.step(no_done(engine))
    segment = random_segment(schema, 1, seed=25)
    engine.set_frame(1, cells=segment.cells[0].long(), aux=segment.aux[0].long())
    assert torch.equal(engine.state.cells[1], segment.cells[0].long())
    assert torch.equal(engine.state.aux[1], segment.aux[0].long())
    assert not torch.equal(engine.state.cells[0], engine.state.cells[1])


def test_action_logits_are_the_distribution_decide_samples_from() -> None:
    schema = small_schema()
    engine = Engine(
        tiny_model(schema, global_layers=2),
        rows=2,
        t_max=16,
        generator=torch.Generator().manual_seed(26),
    )
    engine.step(no_done(engine))
    before = [row_state(engine, row=row) for row in range(2)]
    logp = engine.action_logits().log_softmax(-1)
    for row, state in enumerate(before):
        for name, value in row_state(engine, row=row).items():
            assert torch.equal(value, state[name]), (row, name)
    control = no_done(engine)
    control.action_forced[:] = True
    control.action[:] = torch.tensor([3, 40])
    decision = engine.decide(control)
    torch.testing.assert_close(decision.action_logp, logp[[0, 1], [3, 40]])


def _rerun(
    method: Callable[[Control], object],
    control: Control,
    buffer: object,
) -> None:
    """Run ``method`` on ``control`` and copy its output into ``buffer``'s tensors."""
    _copy_into(buffer, method(control))


def _copy_into(target: object, source: object) -> None:
    """Copy every tensor of a dataclass tree ``source`` into ``target``'s."""
    if isinstance(target, Tensor):
        assert isinstance(source, Tensor)
        target.copy_(source)
        return
    assert dataclasses.is_dataclass(target)
    for f in dataclasses.fields(target):
        _copy_into(
            cast("object", getattr(target, f.name)),
            cast("object", getattr(source, f.name)),
        )


class _OtherVarlen(Sdpa):
    """A varlen kernel the engine was never held to: a subclass may change the math."""


class _RecordingEngine(Engine):
    """An engine that records the rows each prefill loads and each start's needs."""

    def __init__(
        self,
        model: WorldModel,
        *,
        rows: int,
        t_max: int,
        generator: torch.Generator,
        prefill_rows: int = 4,
    ) -> None:
        super().__init__(
            model,
            rows=rows,
            t_max=t_max,
            generator=generator,
            prefill_rows=prefill_rows,
        )
        self.prefills: list[int] = []
        """How many rows each ``prefill`` loaded, in call order."""

        self.starts: list[Tensor] = []
        """Which rows needed a start at each ``start``, in call order."""

    @override
    def prefill(self, rows: Tensor, prefix: Prefix) -> None:
        self.prefills.append(len(rows))
        super().prefill(rows, prefix)

    @override
    def start(self, control: Control) -> StartResult:
        self.starts.append(self.state.needs_start.clone())
        return super().start(control)


def _reset_run(
    engine: Engine,
    step: Callable[[Control], tuple[StartResult, Decision]],
    *,
    reset: bool,
) -> list[tuple[StartResult, Decision]]:
    """Take three free steps; with ``reset``, reset row 0 after the first."""
    steps = [_clone_step(*step(no_done(engine)))]
    if reset:
        engine.reset(torch.tensor([True, False]))
    return steps + [_clone_step(*step(no_done(engine))) for _ in range(2)]


def _assert_reset_is_row_local(
    plain: list[tuple[StartResult, Decision]],
    reset: list[tuple[StartResult, Decision]],
) -> None:
    """Require a reset of row 0 to change row 0's outputs and no others."""
    assert [start.started.tolist() for start, _ in plain] == [
        [True, True],
        [False, False],
        [False, False],
    ]
    assert bool(reset[1][0].started[0])
    # A near-uniform random model samples mostly from the shared noise, so the
    # reset shows in the log-probabilities rather than the tokens.
    assert not torch.equal(reset[1][1].job.logp[0], plain[1][1].job.logp[0])
    for (plain_start, plain_decision), (reset_start, reset_decision) in zip(
        plain,
        reset,
        strict=True,
    ):
        assert torch.equal(plain_start.started[1], reset_start.started[1])
        # A row's start job is an output only where the row began an episode.
        if bool(plain_start.started[1]):
            assert torch.equal(plain_start.job.tokens[1], reset_start.job.tokens[1])
        assert torch.equal(plain_decision.action[1], reset_decision.action[1])
        assert torch.equal(plain_decision.job.tokens[1], reset_decision.job.tokens[1])
        assert torch.equal(plain_decision.job.logp[1], reset_decision.job.logp[1])


def _clone_step(start: StartResult, decision: Decision) -> tuple[StartResult, Decision]:
    """Copy a step's outputs, which ``GraphedStep`` overwrites at its next call."""
    return (
        StartResult(
            started=start.started.clone(),
            job=dataclasses.replace(
                start.job,
                tokens=start.job.tokens.clone(),
                logp=start.job.logp.clone(),
            ),
        ),
        dataclasses.replace(
            decision,
            action=decision.action.clone(),
            job=dataclasses.replace(
                decision.job,
                tokens=decision.job.tokens.clone(),
                logp=decision.job.logp.clone(),
            ),
        ),
    )


# The jobs are the start job's, then one per decision: reward, done, and the next frame.
def _local_log_probs(model: WorldModel, local: Tensor, *, segment: Segment) -> Tensor:
    """Return the training forward's log-probability of every job's local slots."""
    frames = len(segment.cells)
    batch_targets = [(0, False, segment.cells[0], segment.aux[0])]
    for step in range(len(segment.actions)):
        following = min(step + 1, frames - 1)
        batch_targets.append(
            (
                int(segment.reward[step]),
                bool(segment.done[step]),
                segment.cells[following],
                segment.aux[following],
            ),
        )
    schema = model.schema
    reward = torch.tensor([t[0] for t in batch_targets]) + model.scalar_offset
    done = torch.tensor([t[1] for t in batch_targets]).long() + done_id(done=False)
    cells = torch.stack([t[2] for t in batch_targets]).long()
    aux = torch.stack([t[3] for t in batch_targets]).long() + model.scalar_offset
    scalars = scalar_nll(
        local[:, model.scalar_rows],
        allowed=model.scalar_allowed,
        target=torch.cat([reward[:, None], done[:, None], aux], dim=-1),
    ).nll
    board = cell_nll(
        local[:, 2 : 2 + schema.cell_slots],
        index_table=model.cell_index,
        target=cells,
    ).nll
    return -torch.cat([scalars[:, :2], board, scalars[:, 2:]], dim=-1)


def _assert_same_decision(first: Engine, second: Engine, *, seed: int) -> None:
    """Draw one free decision from each engine under one seed; require equality."""
    first.generator.manual_seed(seed)
    second.generator.manual_seed(seed)
    one = first.decide(no_done(first))
    two = second.decide(no_done(second))
    assert torch.equal(one.action, two.action)
    torch.testing.assert_close(one.action_logp, two.action_logp)
    assert torch.equal(one.job.tokens, two.job.tokens)
    torch.testing.assert_close(one.job.logp, two.job.logp)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
