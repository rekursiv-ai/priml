"""Test support shared by the world model's inference tests: tiny models and frames.

The engine, dream, session and script tests all decode a seeded world model a
few positions wide over a cut-down schema, feed it random but schema-valid
decisions, and force its jobs to known tokens. The codec and rules tests read
frames of the game itself. They import those pieces from here rather than from
another test module.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from functools import cache, partial
from typing import TYPE_CHECKING, NoReturn, cast

import dataclasses

from torch import Tensor, nn

import numpy as np
import torch

from priml.baselines.craftax.accelerator import CudaCalls
from priml.baselines.craftax.game.state import (
    ATN_DIM,
    OBS_SIZE,
    env_state,
    env_stats,
    new_stats,
)
from priml.baselines.craftax.game.step import Rules, observe_numba, play_numba
from priml.baselines.craftax.lib.arrays import ints
from priml.baselines.craftax.world_model.attention import VarlenAttention
from priml.baselines.craftax.world_model.batch import Segment, pack_windows
from priml.baselines.craftax.world_model.context import Contexts
from priml.baselines.craftax.world_model.model import (
    DecoderBlock,
    FrameEncoder,
    GlobalTransformer,
    WorldModel,
)
from priml.baselines.craftax.world_model.replay import (
    CELL_VALUES,
    reset_world,
    token_frame_numba,
)
from priml.baselines.craftax.world_model.schema import (
    FrameSchema,
    craftax_schema,
    done_id,
)
from priml.model.embedding import Embedding
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    import ctypes

    from priml.baselines.craftax.accelerator import LauncherCompiler
    from priml.baselines.craftax.world_model.engine import Control, Engine
    from priml.model.transformer.transformer import Transformer


def small_schema() -> FrameSchema:
    """Return the Craftax schema cut to 3 cells and 4 auxiliary slots.

    Returns:
      schema: The cut schema, with the reward and done prefix.

    """
    full = craftax_schema()
    return dataclasses.replace(
        full,
        cell_slots=3,
        scalar_names=full.scalar_names[:4],
        scalar_ranges=full.scalar_ranges[:4],
    )


def tiny_model(
    schema: FrameSchema,
    *,
    global_layers: int = 1,
    local_layers: int = 1,
    untied_output: bool = False,
) -> WorldModel:
    """Return a seeded world model of width 16 locally and 36 globally, in eval mode.

    Args:
      schema: The slot layout.
      global_layers: Blocks of the global stack.
      local_layers: Blocks of the encoder and of the decoder.
      untied_output: Score local slots against their own output table.

    Returns:
      model: A copy of the model built after ``torch.manual_seed(0)``, the RNG
        left where building it leaves it.

    """
    model, rng = _seeded_tiny_model(
        schema,
        global_layers=global_layers,
        local_layers=local_layers,
        untied_output=untied_output,
    )
    torch.set_rng_state(rng)
    return deepcopy(model)


def random_segment(
    schema: FrameSchema,
    decisions: int,
    *,
    seed: int,
    starts: bool = True,
    terminal: bool = False,
) -> Segment:
    """Return schema-valid random decisions and their frames.

    Args:
      schema: The slot layout the values must fit.
      decisions: Decisions in the segment.
      seed: Seed of every draw.
      starts: Whether decision 0 begins its episode.
      terminal: Whether the last decision ends the episode, which then has no
        frame after it.

    Returns:
      segment: A frame per decision, plus the next unless ``terminal``.

    """
    generator = torch.Generator().manual_seed(seed)
    frames = decisions + (0 if terminal else 1)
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
        actions=torch.randint(0, 43, (decisions,), generator=generator).to(torch.uint8),
        reward=torch.randint(-1, 4, (decisions,), generator=generator).to(torch.int16),
        done=done,
        starts_episode=starts,
    )


def row_zero_done(make: Callable[[], Control], *, done: bool) -> Control:
    """Return ``make()`` with row 0's act-job ``done`` forced to ``done``."""
    control = make()
    control.job_forced[0, 1] = True
    control.job_tokens[0, 1, 0] = done_id(done=done)
    return control


def row_state(engine: Engine, *, row: int) -> dict[str, Tensor]:
    """Return a copy of one row's state, with only the valid part of its cache.

    Args:
      engine: The engine.
      row: The row.

    Returns:
      state: Each state tensor's row; the caches cut at the row's length.

    """
    state = engine.state
    length = int(state.length[row])
    copy: dict[str, Tensor] = {
        field.name: cast("Tensor", getattr(state, field.name))[row].clone()
        for field in dataclasses.fields(state)
        if field.name not in {"keys", "values"}
    }
    copy["keys"] = state.keys[:, row, :length].clone()
    copy["values"] = state.values[:, row, :length].clone()
    return copy


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class PlayedFrames:
    """What the game showed before each decision of one randomly played episode.

    Attributes:
      observations: The game's observations, float32 ``[N, 843]``.
      masks: The game's action masks, bool ``[N, 43]``.
      cells: The States' token-frame cells, uint8 ``[N, 99, 8]``.
      aux: The States' token-frame aux values, int16 ``[N, 51]``.

    """

    observations: Tensor
    masks: Tensor
    cells: Tensor
    aux: Tensor


def played_frames(*, world_seed: int, decisions: int) -> PlayedFrames:
    """Play uniformly random actions in one world, up to its end or ``decisions``.

    Args:
      world_seed: The world, as ``replay.reset_world`` builds it; also seeds
        the actions.
      decisions: Decisions to play at most.

    Returns:
      frames: The observation, mask and token frame before each decision.

    """
    states, rng = reset_world(world_seed)
    stats = new_stats(1)
    state, rules = env_state(states, 0), Rules()
    actions = np.random.default_rng(world_seed).integers(ATN_DIM, size=decisions)
    observations = np.zeros((decisions, OBS_SIZE), dtype=np.float32)
    masks = np.zeros((decisions, ATN_DIM), dtype=np.uint8)
    cells = np.zeros((decisions, CELL_VALUES), dtype=np.uint8)
    aux = np.zeros((decisions, OBS_SIZE - CELL_VALUES), dtype=np.int16)
    played = 0
    for action in ints(actions):
        observe_numba(state, observations[played, :], masks[played, :], rules)
        if token_frame_numba(state, cells[played, :], aux[played, :]) != 0:
            raise ValueError(f"World {world_seed} shows a frame outside the schema.")
        played += 1
        if play_numba(state, rng, env_stats(stats, 0), action, rules)[1]:
            break
    return PlayedFrames(
        observations=torch.from_numpy(observations[:played]),
        masks=torch.from_numpy(masks[:played]).bool(),
        cells=torch.from_numpy(cells[:played]).view(played, 99, 8),
        aux=torch.from_numpy(aux[:played]),
    )


def random_contexts(
    lengths: Tensor,
    anchored: Tensor,
    *,
    schema: FrameSchema,
    slots: int,
    counts: Tensor,
    seed: int,
) -> Contexts:
    """Return random schema-valid decisions of a window, read under the given contexts.

    Each row plays one random segment (:func:`random_segment`) of ``slots + T``
    decisions: its first ``slots`` fill the prefix, the rest are the steps, and
    each decision's previous action is the one the segment took before it.

    Args:
      lengths: Decisions in each step's context ``[R, T]``.
      anchored: Whether each context begins its episode ``[R, T]``.
      schema: The slot layout the frames fit.
      slots: Prefix slots ``P``.
      counts: Each row's filled prefix slots ``[R]``.
      seed: Row ``r``'s segment's seed is ``seed + r``.

    Returns:
      contexts: The window, on the CPU.

    """
    rows, steps = lengths.shape
    segments = [
        random_segment(schema, slots + steps, seed=seed + row) for row in range(rows)
    ]
    cells = torch.stack([s.cells[: slots + steps] for s in segments])
    aux = torch.stack([s.aux[: slots + steps] for s in segments])
    taken = torch.stack([s.actions for s in segments]).long()
    previous = torch.cat([torch.zeros_like(taken[:, :1]), taken[:, :-1]], dim=1)
    return Contexts(
        cells=cells[:, slots:],
        aux=aux[:, slots:],
        previous_actions=previous[:, slots:].float(),
        lengths=lengths,
        anchored=anchored,
        prefix_cells=cells[:, :slots],
        prefix_aux=aux[:, :slots],
        prefix_previous_actions=previous[:, :slots].float(),
        prefix_counts=counts,
    )


def window_segment(
    cells: Tensor,
    aux: Tensor,
    actions: Tensor,
    *,
    first: int,
    last: int,
    anchored: bool,
) -> Segment:
    """Return decisions ``first..last`` of one history as a training segment.

    Args:
      cells: Cell values per decision ``[T, 99, 8]``.
      aux: Aux values ``[T, 51]``.
      actions: The action taken at each decision ``[T]``.
      first: The segment's first decision.
      last: Its last, whose ``obs`` is the context's current one.
      anchored: Whether ``first`` begins the episode, so a ``start`` leads.

    Returns:
      segment: The decisions, ready to pack.

    """
    decisions = last + 1 - first
    return Segment(
        cells=cells[first : last + 1],
        aux=aux[first : last + 1],
        actions=actions[first : last + 1].to(torch.uint8),
        reward=torch.zeros(decisions, dtype=torch.int16),
        done=torch.zeros(decisions, dtype=torch.bool),
        starts_episode=anchored,
    )


def final_hidden(
    model: WorldModel,
    *,
    layers: int,
    windows: Sequence[Segment],
) -> Tensor:
    """Return the training forward's final-normed hiddens, one window per segment.

    The model's own ``logits`` over the packed windows, its global stack cut to
    ``layers`` blocks for the call and the forward stopped there: the local
    decoder that follows reads nothing the tap does. Under grad mode the result
    carries the graph back to the model's own parameters.

    Args:
      model: The world model, in the precision and on the device to run.
      layers: Global blocks up to the tap; the final norm reads the last one's
        output, as the engine's does.
      windows: One segment per window.

    Returns:
      hidden: ``[W, t_g, C]`` in the model's dtype.

    """
    t_g = max(2 * len(w.actions) + 1 for w in windows)
    batch = pack_windows([[w] for w in windows], t_g=t_g, s_max=1)
    transformer = model.transformer
    blocks = transformer.blocks
    output = _Output()
    hook = transformer.register_forward_hook(output)
    transformer.blocks = nn.ModuleList(list(blocks)[:layers])
    try:
        model.logits(batch.to(model.start.device))
    except _TapReachedError:
        pass
    finally:
        transformer.blocks = blocks
        hook.remove()
    return output.value


def context_features(
    model: WorldModel,
    *,
    layers: int,
    windows: Sequence[Segment],
) -> Tensor:
    """Return the training forward's final-normed hidden at each window's last ``obs``.

    One window per context: the reference for a feature that reads exactly
    that context, whichever history produced it.

    Args:
      model: The world model, in the precision and on the device to run.
      layers: Global blocks up to the tap.
      windows: Each context as a segment (:func:`window_segment`).

    Returns:
      hidden: Float32 ``[W, C]``; under grad mode, with its graph.

    """
    hidden = final_hidden(model, layers=layers, windows=windows)
    at = torch.tensor(
        [int(w.starts_episode) + 2 * (len(w.actions) - 1) for w in windows],
        device=hidden.device,
    )
    return hidden[torch.arange(len(windows), device=hidden.device), at].float()


def context_reference(model: WorldModel, contexts: Contexts, *, layers: int) -> Tensor:
    """Return each step's feature from the training forward of its own context alone.

    Every step is its own window (:func:`context_features`): no context shares
    a pass. Under grad mode the result carries the graph back to the model's
    own parameters.

    Args:
      model: The world model.
      contexts: The window.
      layers: Global blocks up to the tap.

    Returns:
      features: Float32 ``[R, T, C]``.

    """
    rows, steps = contexts.lengths.shape
    slots = contexts.prefix_cells.shape[1]
    cells = torch.cat([contexts.prefix_cells, contexts.cells], dim=1)
    aux = torch.cat([contexts.prefix_aux, contexts.aux], dim=1)
    previous = torch.cat(
        [contexts.prefix_previous_actions, contexts.previous_actions],
        dim=1,
    ).long()
    # The action taken at each decision is the one that led to the next.
    taken = torch.cat([previous[:, 1:], torch.zeros_like(previous[:, :1])], dim=1)
    windows = [
        window_segment(
            cells[row],
            aux[row],
            taken[row],
            first=slots + step + 1 - int(contexts.lengths[row, step]),
            last=slots + step,
            anchored=bool(contexts.anchored[row, step]),
        )
        for row in range(rows)
        for step in range(steps)
    ]
    return context_features(model, layers=layers, windows=windows).view(rows, steps, -1)


def tiny_config(
    schema: FrameSchema,
    *,
    global_layers: int = 1,
    local_layers: int = 1,
    untied_output: bool = False,
) -> WorldModel.Config:
    """Return the config of :func:`tiny_model`, for tests that vary it.

    Args:
      schema: The slot layout.
      global_layers: Blocks of the global stack.
      local_layers: Blocks of the encoder and of the decoder.
      untied_output: Score local slots against their own output table.

    Returns:
      config: Width 16 locally and 36 globally.

    """
    config = WorldModel.Config(schema=schema)
    if untied_output:
        config.output_table = Embedding.Config(
            init_weight=partial(nn.init.normal_, std=0.02),
        )
    config.encoder.channels_in = 16
    config.decoder.channels_in = 16
    assert isinstance(config.encoder, FrameEncoder.Config)
    for stack in (config.encoder.stack, config.decoder.stack):
        shrink_local(stack, layers=local_layers)
    shrink_global(config.transformer, layers=global_layers)
    return config


def shrink_global(config: GlobalTransformer.Config, *, layers: int) -> None:
    """Shrink the global stack to width 36: 9 query heads x 4, 3 KV heads.

    Args:
      config: The global stack, edited in place.
      layers: Blocks it keeps.

    """
    config.channels_in = 36
    config.num_layers = layers
    block = config.block
    assert isinstance(block, TransformerBlock.Config)
    assert isinstance(block.attn, VarlenAttention.Config)
    assert isinstance(block.ffn, SwiGLU.Config)
    block.attn.channels_head = 4
    block.ffn.channels_hidden = 48


def shrink_local(stack: Transformer.Config, *, layers: int) -> None:
    """Shrink an encoder or decoder stack to ``layers`` layers with a narrow MLP.

    Args:
      stack: The encoder or decoder stack, edited in place.
      layers: Blocks it keeps.

    """
    stack.num_layers = layers
    block = stack.block
    assert isinstance(block, TransformerBlock.Config | DecoderBlock.Config)
    assert isinstance(block.ffn, SwiGLU.Config)
    block.ffn.channels_hidden = 32


class FakeGraph:
    """A CUDA graph on the CPU: counts its captures; ``replay`` calls ``run``."""

    def __init__(self, log: list[str], index: int) -> None:
        self.log = log
        self.index = index
        self.captures = 0
        self.run: Callable[[], None] = _unwired
        """What a replay reruns; the test wires it to the captured call."""

    def replay(self) -> None:
        """Log the replay and rerun what the graph captured."""
        self.log.append(f"replay {self.index}")
        self.run()

    def raw_cuda_graph_exec(self) -> int:
        """Return a handle; a graphed step never launches one through the driver."""
        return 0x9000 + self.index


class FakeStream:
    """A CUDA stream on the CPU, named for the log; its waits are logged."""

    def __init__(self, log: list[str], name: str) -> None:
        self.log = log
        self.name = name
        self.cuda_stream = 0

    def synchronize(self) -> None:
        """Fail: a graphed step never waits on its side stream."""
        raise AssertionError("GraphedStep waited on a stream")

    def wait_stream(self, stream: FakeStream) -> None:
        """Log the wait: the CPU runs in program order."""
        self.log.append(f"{self.name} waits {stream.name}")

    def priority_range(self) -> tuple[int, int]:
        """Return CUDA's default range."""
        return (0, -5)


class ScriptedCuda:
    """``torch.cuda``'s calls a graphed step makes, recorded on the CPU.

    A capture runs its body eagerly, as the CPU must, then restores
    :attr:`engine`'s state: a real capture records kernels without running
    them. A test that never compares the step's outputs leaves it unset.
    """

    def __init__(self, *, generator: torch.Generator) -> None:
        """Script the calls; ``generator`` is the device's default."""
        self.engine: Engine | None = None
        """The engine whose state each capture restores; None restores none."""
        self.generator = generator
        self.devices: list[torch.device] = []
        """Each device the default generator was asked for."""
        self.log: list[str] = []
        self.graphs: list[FakeGraph] = []
        self.generator_at_capture: list[Tensor] = []
        """The generator's state as each capture began."""

    def calls(self) -> CudaCalls[FakeStream, FakeGraph, object]:
        """Return the calls, each in its role; the rest fail if made.

        Returns:
          calls: For ``GraphedStep``'s ``cuda``.

        """
        return CudaCalls(
            device=self.device,
            default_generator=self.default_generator,
            new_stream=self.new_stream,
            new_graph=self.new_graph,
            graph=self.graph,
            new_pool=_no_pool,
            graph_pool=_no_graph_pool,
            stream=self.stream,
            current_stream=self.current_stream,
            synchronize=_no_synchronize,
            driver=partial(_no_driver),
            compile_launcher=_no_compile,
        )

    def default_generator(self, device: torch.device) -> torch.Generator:
        """Return the scripted default generator; record the device asked for."""
        self.devices.append(device)
        return self.generator

    def new_stream(self, device: torch.device, priority: int) -> FakeStream:
        """Return the side stream; log the device and priority it was made at."""
        self.log.append(f"side on {device} at {priority}")
        return FakeStream(self.log, "side")

    def current_stream(self, device: torch.device) -> FakeStream:
        """Return the device's current stream."""
        del device
        return FakeStream(self.log, "main")

    def new_graph(self) -> FakeGraph:
        """Return a fresh graph."""
        self.graphs.append(FakeGraph(self.log, len(self.graphs)))
        return self.graphs[-1]

    @contextmanager
    def device(self, device: torch.device) -> Generator[None]:
        """Log entering and leaving ``device``."""
        self.log.append(f"enter {device}")
        yield
        self.log.append(f"exit {device}")

    @contextmanager
    def stream(self, stream: FakeStream) -> Generator[None]:
        """Log entering and leaving ``stream``."""
        self.log.append(f"enter {stream.name}")
        yield
        self.log.append(f"exit {stream.name}")

    @contextmanager
    def graph(
        self,
        graph: FakeGraph,
        pool: object,
        stream: FakeStream | None,
        mode: str,
    ) -> Generator[None]:
        """Capture into ``graph`` on ``stream``, leaving the engine's state as it was.

        Args:
          graph: The graph captured into.
          pool: None: a graphed step shares no pool.
          stream: The side stream.
          mode: The capture error mode, logged.

        Yields:
          None: Once, while the body to capture runs.

        Raises:
          ValueError: A pool was given, or no stream.

        """
        if pool is not None:
            raise ValueError("Expected pool is None.")
        if stream is None:
            raise ValueError("Expected stream is not None.")
        graph.captures += 1
        self.log.append(f"capture {graph.index} on {stream.name} {mode}")
        self.generator_at_capture.append(self.generator.get_state())
        state: list[Tensor] = [] if self.engine is None else _state_tensors(self.engine)
        saved = [value.clone() for value in state]
        yield
        for value, original in zip(state, saved, strict=True):
            value.copy_(original)


def _state_tensors(engine: Engine) -> list[Tensor]:
    """Return every tensor of ``engine``'s state, as live views."""
    return [
        cast("Tensor", getattr(engine.state, f.name))
        for f in dataclasses.fields(engine.state)
    ]


def _unwired() -> None:
    """Fail a replay of a graph the test did not wire."""
    raise AssertionError("A graph replayed without a captured body.")


def _unmade(call: str) -> NoReturn:
    """Fail a ``torch.cuda`` call a graphed step never makes."""
    raise AssertionError(f"GraphedStep made an unexpected CUDA call: {call}")


def _no_pool() -> object:
    _unmade("graph_pool_handle")


def _no_graph_pool(graph: FakeGraph) -> object:
    _unmade(f"pool of graph {graph.index}")


def _no_synchronize(device: torch.device) -> None:
    _unmade(f"synchronize {device}")


def _no_driver() -> ctypes.CDLL:
    _unmade("libcuda")


def _no_compile(signature: str) -> LauncherCompiler:
    _unmade(f"cfunc {signature}")


@cache
def _seeded_tiny_model(
    schema: FrameSchema,
    *,
    global_layers: int,
    local_layers: int,
    untied_output: bool,
) -> tuple[WorldModel, Tensor]:
    """Return the tiny model built after ``torch.manual_seed(0)``, and the RNG then."""
    config = tiny_config(
        schema,
        global_layers=global_layers,
        local_layers=local_layers,
        untied_output=untied_output,
    )
    torch.manual_seed(0)
    return config.make().eval(), torch.get_rng_state()


class _TapReachedError(Exception):
    """Raised by ``_Output`` once it holds the hiddens, to end the forward there."""


class _Output:
    """A forward hook keeping its module's output, the training forward's hiddens, then stopping it."""

    def __init__(self) -> None:
        self.value = torch.empty(0)

    def __call__(
        self,
        module: nn.Module,
        inputs: tuple[object, ...],
        output: Tensor,
    ) -> None:
        """Keep ``output``, then end the forward.

        Raises:
          _TapReachedError: Always.

        """
        del module, inputs
        self.value = output
        raise _TapReachedError
