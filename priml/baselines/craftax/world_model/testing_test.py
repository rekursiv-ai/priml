"""Tests for the world model's test support: its tiny models, frames and contexts."""

from __future__ import annotations

from functools import partial
from typing import cast

import dataclasses

import pytest
import torch

from priml.baselines.craftax.eager import eager, tiny_world
from priml.baselines.craftax.game.state import ATN_DIM, DEFAULT_MAX_TIMESTEPS, OBS_SIZE
from priml.baselines.craftax.world_model import testing
from priml.baselines.craftax.world_model.batch import pack_windows
from priml.baselines.craftax.world_model.engine import Engine
from priml.baselines.craftax.world_model.model import FrameEncoder
from priml.baselines.craftax.world_model.schema import (
    craftax_schema,
    done_id,
    number_id,
)
from priml.baselines.craftax.world_model.testing import (
    FakeGraph,
    FakeStream,
    ScriptedCuda,
    _seeded_tiny_model,
    context_features,
    context_reference,
    final_hidden,
    played_frames,
    random_contexts,
    random_segment,
    row_state,
    row_zero_done,
    small_schema,
    tiny_config,
    tiny_model,
    window_segment,
)


def test_small_schema_cuts_cells_and_scalars() -> None:
    schema = small_schema()
    assert schema.cell_slots == 3
    assert len(schema.scalar_names) == len(schema.scalar_ranges) == 4


def test_a_rebuilt_tiny_model_equals_the_cached_one() -> None:
    """The cache only saves time: a fresh seeded build gives the same weights."""
    schema = small_schema()
    cached = tiny_model(schema)
    _seeded_tiny_model.cache_clear()
    rebuilt = tiny_model(schema)
    assert _seeded_tiny_model.cache_info().currsize == 1
    for (name, a), (_, b) in zip(
        cached.state_dict().items(),
        rebuilt.state_dict().items(),
        strict=True,
    ):
        assert torch.equal(a, b), name


def test_tiny_models_are_equal_copies_and_restore_the_rng() -> None:
    schema = small_schema()
    first = tiny_model(schema)
    after_first = torch.rand(3)
    second = tiny_model(schema)
    assert torch.equal(torch.rand(3), after_first)
    assert first is not second
    for (name, a), (_, b) in zip(
        first.state_dict().items(),
        second.state_dict().items(),
        strict=True,
    ):
        assert torch.equal(a, b), name
    assert not first.training
    smallest = tiny_model(schema, global_layers=1, local_layers=1, untied_output=False)
    assert first.state_dict().keys() == smallest.state_dict().keys()
    untied = tiny_model(schema, untied_output=True, global_layers=2, local_layers=2)
    assert len(untied.transformer.blocks) == 2
    assert untied.output_table is not None


def test_tiny_config_defaults_to_one_block_per_stack_and_a_tied_table() -> None:
    config = tiny_config(small_schema())
    assert config.transformer.num_layers == 1
    assert isinstance(config.encoder, FrameEncoder.Config)
    assert config.encoder.stack.num_layers == config.decoder.stack.num_layers == 1
    assert config.output_table is None


def test_an_untied_output_table_starts_near_zero() -> None:
    table = tiny_config(small_schema(), untied_output=True).make().output_table
    assert table is not None
    assert float(table.weight.detach().std()) == pytest.approx(0.02, rel=0.1)


def test_random_segment_fits_the_schema_and_its_terminal_flag() -> None:
    schema = small_schema()
    open_ = random_segment(schema, 3, seed=0)
    assert open_.cells.shape[:2] == (4, 3)
    assert open_.done.tolist() == [False] * 3
    assert open_.starts_episode
    closed = random_segment(schema, 3, seed=0, starts=False, terminal=True)
    assert closed.cells.shape[0] == 3
    assert closed.done.tolist() == [False, False, True]
    assert not closed.starts_episode


def test_random_segment_draws_the_whole_range_of_every_value() -> None:
    schema = dataclasses.replace(craftax_schema(), cell_slots=2)
    segment = random_segment(schema, 3_000, seed=0)
    cells = segment.cells.flatten(0, 1)
    assert cells.amin(0).tolist() == [0] * len(schema.cell_fields)
    assert cells.amax(0).tolist() == [field.valid - 1 for field in schema.cell_fields]
    zero = number_id(0)
    ranges = [(low - zero, high - zero) for low, high in schema.scalar_ranges]
    assert segment.aux.amin(0).tolist() == [low for low, _ in ranges]
    assert segment.aux.amax(0).tolist() == [high for _, high in ranges]
    assert (int(segment.actions.min()), int(segment.actions.max())) == (0, ATN_DIM - 1)
    assert (int(segment.reward.min()), int(segment.reward.max())) == (-1, 3)


def test_random_segment_repeats_its_seed_in_the_archives_types() -> None:
    first, again = (random_segment(small_schema(), 5, seed=0) for _ in range(2))
    for name, dtype in (
        ("cells", torch.uint8),
        ("aux", torch.int16),
        ("actions", torch.uint8),
        ("reward", torch.int16),
    ):
        value, repeated = (
            cast("torch.Tensor", getattr(s, name)) for s in (first, again)
        )
        assert value.dtype == dtype, name
        assert torch.equal(value, repeated), name


def test_row_zero_done_forces_only_row_zeros_act_done() -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=2,
        t_max=8,
        generator=torch.Generator(),
    )
    control = row_zero_done(engine.control, done=True)
    assert control.job_forced[:, 1].tolist() == [True, False]
    assert int(control.job_tokens[0, 1, 0]) == done_id(done=True)


def test_row_state_copies_one_row_and_cuts_its_cache() -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=2,
        t_max=8,
        generator=torch.Generator(),
    )
    engine.state.length[1] = 3
    state = row_state(engine, row=1)
    assert state["keys"].shape[1] == 3
    assert state["values"].shape[1] == 3
    state["length"].fill_(7)
    assert int(engine.state.length[1]) == 3


def test_played_frames_record_each_decision_up_to_the_end() -> None:
    with eager(world=tiny_world):
        frames = played_frames(world_seed=3, decisions=4)
    assert frames.observations.shape == (4, OBS_SIZE)
    assert frames.masks.shape == (4, ATN_DIM)
    assert frames.cells.shape == (4, 99, 8)
    assert frames.aux.shape == (4, OBS_SIZE - 99 * 8)
    assert frames.observations.dtype == torch.float32
    assert frames.masks.dtype == torch.bool
    assert (frames.cells.dtype, frames.aux.dtype) == (torch.uint8, torch.int16)


def test_played_frames_repeat_for_a_world() -> None:
    with eager(world=tiny_world):
        first, again = (played_frames(world_seed=3, decisions=16) for _ in range(2))
    assert torch.equal(first.observations, again.observations)


def test_played_frames_stop_when_the_episode_ends() -> None:
    with eager(world=partial(tiny_world, timestep=DEFAULT_MAX_TIMESTEPS - 2)):
        frames = played_frames(world_seed=3, decisions=10)
    assert len(frames.observations) == 2


def _off_schema(state: object, cells: object, aux: object) -> int:
    """Stand in for ``token_frame_numba``, reporting a frame outside the schema."""
    del state, cells, aux
    return 1


def test_played_frames_refuse_a_frame_outside_the_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(testing, "token_frame_numba", _off_schema)
    with (
        eager(world=tiny_world),
        pytest.raises(
            ValueError,
            match=r"^World 3 shows a frame outside the schema\.$",
        ),
    ):
        played_frames(world_seed=3, decisions=2)


def test_random_contexts_split_prefix_from_steps() -> None:
    lengths = torch.tensor([[1, 2], [1, 1]])
    anchored = torch.tensor([[True, True], [False, False]])
    contexts = random_contexts(
        lengths,
        anchored,
        schema=small_schema(),
        slots=3,
        counts=torch.tensor([0, 2]),
        seed=5,
    )
    assert contexts.cells.shape[:2] == (2, 2)
    assert contexts.prefix_cells.shape[:2] == (2, 3)
    segment = random_segment(small_schema(), 5, seed=5)
    assert torch.equal(contexts.prefix_cells[0], segment.cells[:3])
    assert contexts.prefix_previous_actions[0].tolist() == [
        0,
        *segment.actions[:2].tolist(),
    ]
    assert contexts.previous_actions[0].tolist() == segment.actions[2:4].tolist()
    assert contexts.prefix_counts.tolist() == [0, 2]
    second = random_segment(small_schema(), 5, seed=6)
    assert torch.equal(contexts.prefix_cells[1], second.cells[:3])


def test_window_segment_takes_the_inclusive_range() -> None:
    cells = torch.arange(5 * 3 * 2).view(5, 3, 2)
    aux = torch.arange(5 * 4).view(5, 4)
    actions = torch.arange(5)
    segment = window_segment(cells, aux, actions, first=1, last=3, anchored=True)
    assert torch.equal(segment.cells, cells[1:4])
    assert torch.equal(segment.aux, aux[1:4])
    assert segment.actions.tolist() == [1, 2, 3]
    assert segment.reward.tolist() == [0, 0, 0]
    assert segment.reward.dtype == torch.int16
    assert segment.starts_episode


def test_final_hidden_stops_at_the_tap_and_restores_the_stack() -> None:
    model = tiny_model(small_schema(), global_layers=2)
    blocks = model.transformer.blocks
    windows = [random_segment(small_schema(), 2, seed=1)]
    with torch.no_grad():
        hidden = final_hidden(model, layers=1, windows=windows)
        full = final_hidden(model, layers=2, windows=windows)
    assert model.transformer.blocks is blocks
    assert hidden.shape == (1, 5, 36)
    assert not torch.equal(hidden, full)
    with torch.no_grad():
        logits = model.logits(pack_windows([windows], t_g=5, s_max=1))
    assert logits.action.shape[0] == 1


def test_context_features_read_each_windows_last_obs_at_the_tap() -> None:
    model = tiny_model(small_schema(), global_layers=2)
    windows = [
        random_segment(small_schema(), 2, seed=1, starts=False),
        random_segment(small_schema(), 3, seed=2, starts=True),
    ]
    with torch.no_grad():
        hidden = final_hidden(model, layers=1, windows=windows)
        got = context_features(model, layers=1, windows=windows)
    assert got.dtype == torch.float32
    assert torch.equal(got, torch.stack([hidden[0, 2 * 1], hidden[1, 1 + 2 * 2]]))


@pytest.mark.parametrize("global_layers", [1, 2])
def test_context_reference_equals_each_windows_own_features(global_layers: int) -> None:
    model = tiny_model(small_schema(), global_layers=global_layers)
    contexts = random_contexts(
        torch.tensor([[1, 2]]),
        torch.tensor([[True, True]]),
        schema=small_schema(),
        slots=2,
        counts=torch.tensor([0]),
        seed=3,
    )
    with torch.no_grad():
        got = context_reference(model, contexts, layers=1)
        cells = torch.cat([contexts.prefix_cells, contexts.cells], dim=1)[0]
        aux = torch.cat([contexts.prefix_aux, contexts.aux], dim=1)[0]
        previous = torch.cat(
            [contexts.prefix_previous_actions, contexts.previous_actions],
            dim=1,
        ).long()[0]
        taken = torch.cat([previous[1:], torch.zeros_like(previous[:1])])
        second = window_segment(cells, aux, taken, first=2, last=3, anchored=True)
        want = context_features(model, layers=1, windows=[second])
    assert got.shape == (1, 2, 36)
    # One window packed alone versus two packed together: the padded batch
    # reduces in another order, as context_test.py's replay comparisons allow.
    torch.testing.assert_close(got[0, 1], want[0], rtol=0, atol=2e-6)


def test_a_fake_graph_logs_each_replay_and_reruns_what_it_captured() -> None:
    log: list[str] = []
    graph = FakeGraph(log, 2)
    assert (graph.captures, graph.raw_cuda_graph_exec()) == (0, 0x9002)
    with pytest.raises(AssertionError, match="replayed without a captured body"):
        graph.replay()
    ran: list[int] = []
    graph.run = partial(ran.append, 7)
    graph.replay()
    assert (log, ran) == (["replay 2", "replay 2"], [7])


def test_a_fake_stream_logs_its_waits_and_refuses_to_synchronize() -> None:
    log: list[str] = []
    side, main = FakeStream(log, "side"), FakeStream(log, "main")
    side.wait_stream(main)
    assert log == ["side waits main"]
    assert (side.cuda_stream, side.priority_range()) == (0, (0, -5))
    with pytest.raises(AssertionError, match="waited on a stream"):
        side.synchronize()


def test_scripted_cuda_records_each_call_in_its_role() -> None:
    generator = torch.Generator().manual_seed(4)
    cuda = ScriptedCuda(generator=generator)
    calls = cuda.calls()
    device = torch.device("cpu")
    assert calls.default_generator(device) is generator
    assert cuda.devices == [device]
    side = calls.new_stream(device, -1)
    main = calls.current_stream(device)
    assert (side.name, main.name) == ("side", "main")
    main.wait_stream(side)
    first, second = calls.new_graph(), calls.new_graph()
    assert cuda.graphs == [first, second]
    assert (first.index, second.index) == (0, 1)
    with calls.device(device), calls.stream(side):
        pass
    assert cuda.log == [
        "side on cpu at -1",
        "main waits side",
        "enter cpu",
        "enter side",
        "exit side",
        "exit cpu",
    ]
    side.wait_stream(main)
    second.run = partial(cuda.log.append, "reran")
    second.replay()
    assert cuda.log[-3:] == ["side waits main", "replay 1", "reran"]


def test_scripted_cuda_fails_every_call_a_graphed_step_never_makes() -> None:
    calls = ScriptedCuda(generator=torch.Generator()).calls()
    unexpected = "unexpected CUDA call: "
    with pytest.raises(AssertionError, match=f"{unexpected}graph_pool_handle"):
        calls.new_pool()
    with pytest.raises(AssertionError, match=f"{unexpected}pool of graph 3"):
        calls.graph_pool(FakeGraph([], 3))
    with pytest.raises(AssertionError, match=f"{unexpected}synchronize cpu"):
        calls.synchronize(torch.device("cpu"))
    with pytest.raises(AssertionError, match=f"{unexpected}libcuda"):
        calls.driver()
    with pytest.raises(AssertionError, match=rf"{unexpected}cfunc void\(\)"):
        calls.compile_launcher("void()")


def test_a_scripted_capture_runs_its_body_and_restores_the_engines_state() -> None:
    generator = torch.Generator().manual_seed(4)
    cuda = ScriptedCuda(generator=generator)
    calls = cuda.calls()
    graph, side = calls.new_graph(), calls.new_stream(torch.device("cpu"), 0)
    with calls.graph(graph, None, side, "thread_local"):
        torch.rand(2, generator=generator)
    engine = Engine(tiny_model(small_schema()), rows=2, t_max=8, generator=generator)
    cuda.engine = engine
    length = engine.state.length.clone()
    with calls.graph(graph, None, side, "global"):
        engine.state.length.add_(3)
    assert torch.equal(engine.state.length, length)
    assert graph.captures == 2
    assert cuda.log[-2:] == [
        "capture 0 on side thread_local",
        "capture 0 on side global",
    ]
    first, second = cuda.generator_at_capture
    assert not torch.equal(first, second)
    with (
        pytest.raises(ValueError, match="Expected pool is None"),
        calls.graph(graph, object(), side, "global"),
    ):
        pass
    with (
        pytest.raises(ValueError, match="Expected stream is not None"),
        calls.graph(graph, None, None, "global"),
    ):
        pass


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
