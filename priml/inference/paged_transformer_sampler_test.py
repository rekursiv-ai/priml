"""Tests for the continuous-batching sampler over a paged key-value cache."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Final, cast
from unittest.mock import Mock

import itertools

from torch import Tensor, nn
from torch._dynamo.utils import counters
from torch.fx.experimental import _config as fx_config

import pytest
import torch

from priml.inference import paged_transformer_sampler
from priml.inference.page_pool import PagePool
from priml.inference.paged_transformer_sampler import (
    PagedTransformerSampler,
    _Graphs,
    _Sequence,
    _Step,
    _step,
)
from priml.model.attention.attention import Attention
from priml.model.attention.kernel import Sdpa
from priml.model.custom_types import Compiler
from priml.model.generate import generate
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.qwen3 import Qwen3
from priml.testing.cuda_graphs import FakeGraph, cpu_cuda_graphs


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from contextlib import AbstractContextManager

    from priml.model.custom_types import TensorModule


VOCAB: Final = 37
PROMPTS: Final = ((3, 1, 4), (1, 5, 9, 2, 6), (5, 3))
MAX_NEW: Final = (4, 2, 3)


def test_greedy_tokens_match_generate_token_for_token() -> None:
    paged, dense = _models()
    sampler = _sampler(num_pages=32)
    assert _sample(sampler, paged) == _generate(dense)


def test_preempted_sequences_recompute_and_keep_their_tokens() -> None:
    """Six pages of two tokens hold every prompt, but not all three as they grow."""
    paged, dense = _models()
    sampler = _sampler(num_pages=7)
    budgets = (6, 6, 6)
    assert _sample(sampler, paged, budgets) == _generate(dense, budgets)
    assert sampler.num_preemptions > 0


def test_a_readmitted_sequence_prefills_only_the_tokens_its_pages_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At 1,024 sequences 42% of prefilled tokens recomputed evicted ones (Qwen3-0.6B)."""
    paged, dense = _models()
    prefills: list[tuple[int, int]] = []
    forward = paged_transformer_sampler._Bound.forward

    def recorded(bound: paged_transformer_sampler._Bound, step: _Step) -> Tensor:
        if step.max_seqlen_q > 1:
            keys = cast(Sequence[int], step.seqused_k.tolist())
            prefills.append((len(step.tokens), sum(keys)))
        return forward(bound, step)

    monkeypatch.setattr(paged_transformer_sampler._Bound, "forward", recorded)
    sampler = _sampler(num_pages=7)
    budgets = (6, 6, 6)
    assert _sample(sampler, paged, budgets) == _generate(dense, budgets)
    assert sampler.num_preemptions > 0
    assert any(computed < held for computed, held in prefills[2:])


def test_each_decode_launches_before_the_tokens_of_the_last_are_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The host lays out and launches step N+1 while step N runs, then reads N's tokens:
    at 1,024 sequences the GPU otherwise waited 2.2% of the run between steps.
    """
    paged, dense = _models()
    events: list[str] = []
    launch = PagedTransformerSampler._launch
    land = PagedTransformerSampler._land

    def launched(
        self: PagedTransformerSampler,
        bound: paged_transformer_sampler._Bound,
        batch: list[_Sequence],
        *,
        drawn: Tensor | None = None,
    ) -> paged_transformer_sampler._Pending:
        events.append("launch")
        return launch(self, bound, batch, drawn=drawn)

    def landed(
        self: PagedTransformerSampler,
        bound: paged_transformer_sampler._Bound,
        pending: paged_transformer_sampler._Pending,
        running: list[_Sequence],
    ) -> None:
        events.append("land")
        land(self, bound, pending, running)

    monkeypatch.setattr(PagedTransformerSampler, "_launch", launched)
    monkeypatch.setattr(PagedTransformerSampler, "_land", landed)
    budgets = (6, 6, 6)
    assert _sample(_sampler(num_pages=32), paged, budgets) == _generate(dense, budgets)
    assert "launch,launch,land,launch,land" in ",".join(events)
    assert events.count("launch") == events.count("land")


def test_a_stop_token_ends_its_sequence_and_is_kept() -> None:
    paged, dense = _models()
    expected = _generate(dense)
    stop = expected[1][0]
    sampler = _sampler(num_pages=32, eos_tokens=[stop])
    actual = _sample(sampler, paged)
    assert actual[1] == [stop]
    for got, want in zip(actual, expected, strict=True):
        cut = want.index(stop) + 1 if stop in want else len(want)
        assert got == want[:cut]


def test_a_stop_token_drawn_with_a_step_in_flight_drops_that_step_s_token() -> None:
    """The step after a stop is already queued when the stop is read; its token goes."""
    paged, dense = _models()
    budgets = (6, 6, 6)
    expected = _generate(dense, budgets)
    stop = expected[0][2]
    sampler = _sampler(num_pages=32, eos_tokens=[stop])
    actual = _sample(sampler, paged, budgets)
    assert actual[0] == expected[0][:3]
    for got, want in zip(actual, expected, strict=True):
        cut = want.index(stop) + 1 if stop in want else len(want)
        assert got == want[:cut]


def test_a_sequence_admitted_while_others_decode_prefills_in_their_decode_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four sequences decode at once; the fifth prefills beside three of them when the
    first ends, its step still in flight.

    At 1,024 sequences 618 of 625 prefills held one re-admitted sequence and ran at
    8.3 us a token against 5.3 for a full step, while every decode waited for them
    (Qwen3-0.6B, RTX 5090). vLLM schedules prefill and decode tokens as one batch.
    """
    paged, dense = _models()
    sampler = _sampler(num_pages=32)
    sampler._bind(paged)
    queries = _queries(monkeypatch)
    prompts = (*PROMPTS, (2, 7), (4, 4, 1))
    # The first ends in a decode, so the step queued behind it is in flight when the
    # fifth is admitted; a budget of 1 would end it in the prefill, with none queued.
    budgets = (2, 6, 6, 6, 6)
    outputs = sampler(
        paged,
        [torch.tensor(prompt) for prompt in prompts],
        max_new_tokens=budgets,
    )
    for prompt, budget, output in zip(prompts, budgets, outputs, strict=True):
        want = generate(
            dense,
            torch.tensor([prompt]),
            max_new_tokens=budget,
            temperature=0.0,
            max_seq_len=16,
        )[0, len(prompt) :]
        assert torch.equal(output, want)
    assert queries[0] == [3, 5, 2, 2]
    assert [1, 1, 1, 3] in queries


def test_a_prefill_beside_decodes_spends_only_the_tokens_they_leave(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 14-token prompt waits while three rows decode, 17 tokens in a 16-token step,
    and prefills beside the two left.
    """
    paged, _ = _models()
    sampler = _sampler(num_pages=32)
    sampler._bind(paged)
    queries = _queries(monkeypatch)
    prompts = ((3, 1), (1, 5), (5, 3), tuple(range(14)))
    sampler(
        paged,
        [torch.tensor(prompt) for prompt in prompts],
        max_new_tokens=[2, 3, 4, 2],
    )
    assert max(sum(query) for query in queries) <= 16
    assert [1, 1, 14] in queries


def test_a_cuda_step_records_when_its_tokens_reach_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reading the tokens waits for their copy alone, not for the step queued after."""
    recorded: list[str] = []

    class _Event:
        def record(self) -> None:
            recorded.append("record")

        def synchronize(self) -> None:
            recorded.append("synchronize")

    monkeypatch.setattr(torch.cuda, "Event", _Event)
    ready = paged_transformer_sampler._ready(torch.device("cuda", 0))
    ready.synchronize()
    assert recorded == ["record", "synchronize"]
    paged_transformer_sampler._ready(torch.device("cpu")).synchronize()
    assert recorded == ["record", "synchronize"]


def test_padding_rows_attend_no_keys_and_write_to_page_0() -> None:
    """A padding row left with a past sequence's keys would attend all of them."""
    layout = partial(_step, page_size=2, width=5, device=torch.device("cpu"))
    past = layout([[1] * 7] * 3, [[1, 2, 5, 6]] * 3, [6] * 3)
    graphs = _Graphs(buffers=past, largest=3)
    graph = _CountingGraph()
    graphs.captured[3] = (graph, torch.zeros(3, 2))
    live = layout([[5, 6, 7]], [[3, 4]], [2])
    graphs.replay(live, 1)
    assert graphs.buffers.seqused_k.tolist() == [3, 0, 0]
    assert graphs.buffers.slot_mapping.tolist() == [4 * 2 + 0, 0, 0]
    assert graphs.buffers.tokens.tolist() == [7, 1, 1]
    assert graphs.buffers.page_table[0].tolist() == [3, 4, 0, 0, 0]
    assert graph.replays == 1


def test_graphed_decode_matches_eager_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decode runs 3, 2, then 1 sequences: each step replays the smallest graph."""
    paged, _ = _models()
    eager = _sample(_sampler(num_pages=32), paged)
    cuda = cpu_cuda_graphs(monkeypatch)
    pools: list[object] = []

    def capture(
        graph: FakeGraph,
        *,
        pool: object = None,
    ) -> AbstractContextManager[None]:
        pools.append(pool)
        return cuda.graph(graph, pool=pool)

    monkeypatch.setattr(torch.cuda, "graph", capture)
    graphed = _sampler(num_pages=32, graph_batch_sizes=[2, 4, 1, 4])
    assert _sample(graphed, paged) == eager
    assert [graph.replays for graph in cuda.graphs] == [1, 1, 1]
    assert _sample(graphed, paged) == eager
    assert [graph.replays for graph in cuda.graphs] == [2, 2, 2]
    assert pools == [torch.cuda.graph_pool_handle()] * 3


def test_default_graphs_step_by_16_rows_up_to_1024_sequences() -> None:
    """Captured eagerly, a graph costs milliseconds, and a step padded from 300 rows to
    512 does 70% more decode work: every 16 rows runs 1,024 sequences 0.6% faster
    than seven sizes, for 0.4 s more setup (RTX 5090, Qwen3-0.6B).

    1,024 sequences at once, as vLLM decodes on a device of 70 GB or more, ran 1,024
    requests 15% faster than 512 on an H200 (29,500 against 25,600 tok/s), graphs to
    1,024 adding 2.5% of that for 1 s more setup; the RTX 5090, whose pool holds
    fewer, ran alike under both.
    """
    config = PagedTransformerSampler.Config()
    assert config.max_num_seqs == 1_024
    assert config.graph_batch_sizes == [1, 2, 4, 8, *range(16, 1_025, 16)]
    assert config.graph_batch_sizes[-1] == config.max_num_seqs


@pytest.mark.parametrize(
    ("graph_batch_sizes", "decodes"),
    [([], [(1, 1), (2, 2)]), ([1, 2], [(2, 2)]), ([1, 2, 4], [])],
)
def test_binding_warms_each_shape_no_graph_holds(
    monkeypatch: pytest.MonkeyPatch,
    graph_batch_sizes: list[int],
    decodes: list[tuple[int, int]],
) -> None:
    """Rows and tokens of each warm step: many prompts, one, the decodes no graph
    takes, then a prompt beside a full batch of decodes, all of it before the first
    request, writing only page 0.

    Pages of 8 tokens make the widest prefill two 9-token prompts. FA4 picks its
    kernel by the batch: from 262 sequences it compiled a second one, which cost
    1.4 s in the middle of a 1,024-sequence run (Qwen3-0.6B, RTX 5090).
    """
    paged, _ = _models()
    steps: list[tuple[int, int]] = []
    forward = paged_transformer_sampler._Bound.forward

    def recorded(bound: paged_transformer_sampler._Bound, step: _Step) -> Tensor:
        if bound.graphs is not None or not graph_batch_sizes:
            steps.append((len(step.seqused_k), len(step.tokens)))
            assert int(step.slot_mapping.max()) < 8
            assert not step.page_table.any()
        return forward(bound, step)

    cpu_cuda_graphs(monkeypatch)
    monkeypatch.setattr(paged_transformer_sampler._Bound, "forward", recorded)
    sampler = _sampler(num_pages=32, graph_batch_sizes=graph_batch_sizes, page_size=8)
    sampler._bind(paged)
    assert steps == [(2, 18), (1, 9), *decodes, (4, 3 + 9)]


def test_capturing_writes_only_the_never_used_page_0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The graphs' buffers follow the model, not torch's default device."""
    paged, _ = _models()
    cpu_cuda_graphs(monkeypatch)
    sampler = _sampler(num_pages=32, graph_batch_sizes=[1, 2])
    with torch.device("meta"):
        bound = sampler._bind(paged)
    assert bound.graphs is not None
    assert bound.graphs.buffers.tokens.device.type == "cpu"
    for cache in bound.cache.values():
        assert cache.k[0].any()
        assert not cache.k[1:].any()
        assert not cache.v[1:].any()


def test_only_draws_of_more_than_the_eager_rows_compile_and_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Binding draws 5 rows from the widest prefill (16 tokens hold five 3-token
    prompts) and 4 from a prompt beside a full batch of decodes; the run's prefill
    and first decode draw 3; draws of 2 or fewer run eagerly. The forward is the
    model's, never compiled here.
    """
    paged, dense = _models()
    draw = _RecordingCompiler()
    cpu_cuda_graphs(monkeypatch)
    sampler = _sampler(
        num_pages=32,
        draw_compiler=draw,
        graph_batch_sizes=[1, 2],
        max_eager_draw_rows=2,
    )
    assert _sample(sampler, paged) == _generate(dense)
    assert draw.compiled == 1
    assert draw.calls == [
        (0, "draw", 5),
        (0, "draw", 4),
        (0, "draw", 3),
        (0, "draw", 3),
    ]


def test_default_draws_up_to_32_rows_eagerly() -> None:
    """A compiled draw reduces each row's vocabulary in one program: 80 us at any
    row count, against eager's 50 us at 32 rows and 93 at 48 (RTX 5090, 151,936).
    """
    assert PagedTransformerSampler.Config().max_eager_draw_rows == 32


def test_sampling_compiles_without_tying_sizes_that_happen_to_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two equal sizes at warm-up are a coincidence of the buffers, not a fact: tied
    into one symbol, every later step that separates them compiles again.
    """
    paged, dense = _models()
    seen: list[bool] = []
    forward = paged_transformer_sampler._Bound.forward

    def recorded(bound: paged_transformer_sampler._Bound, step: _Step) -> Tensor:
        seen.append(fx_config.use_duck_shape)
        return forward(bound, step)

    monkeypatch.setattr(paged_transformer_sampler._Bound, "forward", recorded)
    assert _sample(_sampler(num_pages=32), paged) == _generate(dense)
    assert seen
    assert not any(seen)
    assert fx_config.use_duck_shape


@pytest.mark.compute_torch_compile
def test_binding_compiles_every_prefill_and_draw_shape_before_the_first_request() -> (
    None
):
    """A first request of one token would compile its size-1 shapes as constants,
    and the next prompt of any other length would compile everything again.
    """
    torch.compiler.reset()
    pieces = cast(Compiler, partial(torch.compile, dynamic=True, backend="eager"))
    paged, dense = _models(compiler=pieces)
    sampler = _sampler(num_pages=32, draw_compiler=pieces)
    sampler(paged, [torch.tensor([0])], max_new_tokens=1)
    compiled = counters["stats"]["unique_graphs"]
    assert _sample(sampler, paged) == _generate(dense)
    assert counters["stats"]["unique_graphs"] == compiled
    torch.compiler.reset()


def test_each_step_rotates_once_for_every_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An attention handed ``cos_sin`` rotates in 2 kernels where computing its own
    takes 6 (Qwen3-0.6B, 64 rows: 3.0 against 7.6 us a layer).
    """
    paged, dense = _models()
    assert isinstance(paged.rope, nn.Module)
    rotations = Mock(wraps=paged.rope.forward)
    monkeypatch.setattr(paged.rope, "forward", rotations)
    forward = paged_transformer_sampler._Bound.forward
    steps: list[_Step] = []

    def counted(bound: paged_transformer_sampler._Bound, step: _Step) -> Tensor:
        steps.append(step)
        return forward(bound, step)

    monkeypatch.setattr(paged_transformer_sampler._Bound, "forward", counted)
    assert _sample(_sampler(num_pages=32), paged) == _generate(dense)
    assert rotations.call_count == len(steps) > 0


def test_a_new_model_gets_its_own_pages() -> None:
    first, dense = _models()
    second, _ = _models(seed=1)
    sampler = _sampler(num_pages=32)
    _sample(sampler, second)
    assert _sample(sampler, first) == _generate(dense)


def test_drawing_samples_each_row_from_its_own_distribution() -> None:
    head = _Head()
    sampler = _sampler(num_pages=32, temperature=0.5)
    hidden = torch.tensor([[0.0, 60.0, 0.0], [60.0, 0.0, 0.0]])
    assert sampler.draw(head, hidden).tolist() == [1, 0]
    greedy = _sampler(num_pages=32, temperature=0.0)
    assert greedy.draw(head, torch.tensor([[0.0, 2.0, 1.0]])).tolist() == [1]
    assert head.seen == [2, 1]


def test_drawn_tokens_follow_the_tempered_softmax() -> None:
    """Over 4,000 draws each share sits within 4 standard errors of its probability."""
    torch.manual_seed(0)
    sampler = _sampler(num_pages=32, temperature=0.5)
    logits = torch.tensor([1.0, 0.5, 0.0])
    tokens = sampler.draw(_Head(), logits.expand(4000, 3))
    share = torch.bincount(tokens, minlength=3) / 4000
    torch.testing.assert_close(share, (logits / 0.5).softmax(-1), atol=0.03, rtol=0)


def test_the_pool_fills_the_device_memory_it_is_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pages fill ``memory_fraction`` of the device, less what the warmup peaked at."""
    kib = 1 << 10
    memory = _Memory(free=12 * kib, total=16 * kib, peak=3 * kib // 2, current=kib // 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", memory.mem_get_info)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", memory.reset_peak)
    monkeypatch.setattr(torch.cuda, "memory_stats", memory.memory_stats)
    paged, dense = _models()
    sampler = _sampler(num_pages=-1, memory_fraction=0.5)
    assert _sample(sampler, paged) == _generate(dense)
    # 8 KiB allowed, 4 KiB in use, 1 KiB of warmup peak: 3 KiB for pages, each
    # 2 layers x keys and values x 2 tokens x 2 heads x 4 channels x 4 bytes.
    assert sampler.num_pages == 3 * kib // (2 * 2 * 2 * 2 * 4 * 4)


def test_a_request_the_whole_pool_cannot_hold_is_refused() -> None:
    paged, _ = _models()
    sampler = _sampler(num_pages=4)
    with pytest.raises(ValueError, match="pages"):
        sampler(paged, [torch.arange(5)], max_new_tokens=2)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("temperature", -1.0, "temperature"),
        ("max_model_len", 64, "max_num_batched_tokens"),
        ("page_size", 0, "page_size"),
    ],
)
def test_the_config_refuses_what_cannot_run(
    field: str,
    value: float,
    message: str,
) -> None:
    config = PagedTransformerSampler.Config()
    config.max_num_batched_tokens = 32
    config.max_model_len = 16
    setattr(config, field, value)
    with pytest.raises(ValueError, match=message):
        config.make()


@pytest.mark.parametrize(
    ("lengths", "free", "running", "admitted"),
    [
        ((10, 6), 19, 0, [10, 6]),
        ((10, 7), 19, 0, [10]),
        ((6, 2), 3, 0, [6]),
        ((6,), 2, 0, []),
        ((2, 2, 2), 19, 2, [2, 2]),
    ],
)
def test_a_prefill_admits_in_order_up_to_its_tokens_pages_and_sequences(
    lengths: tuple[int, ...],
    free: int,
    running: int,
    admitted: list[int],
) -> None:
    """16 tokens a prefill, 4 sequences at once, and 2-token pages."""
    paged, _ = _models()
    sampler = _sampler(num_pages=20)
    bound = sampler._bind(paged)
    bound.pages = PagePool(free + 1, page_size=2)
    waiting = deque(
        _Sequence(tokens=[0] * length, prompt_length=length, budget=1)
        for length in lengths
    )
    active = [_Sequence(tokens=[0], prompt_length=1, budget=1) for _ in range(running)]
    batch = sampler._admit(bound, waiting, active, budget=16)
    assert [len(sequence.tokens) for sequence in batch] == admitted
    assert [len(sequence.pages) for sequence in batch] == [n // 2 for n in admitted]
    assert bound.pages.free == free - sum(n // 2 for n in admitted)


def test_a_prefill_spends_its_token_budget_only_on_tokens_it_computes() -> None:
    """10 tokens, 8 of them cached, cost 2 of the 16: a 14-token prompt still fits."""
    paged, _ = _models()
    sampler = _sampler(num_pages=20)
    bound = sampler._bind(paged)
    bound.pages = PagePool(20, page_size=2)
    cached = list(range(10))
    held = bound.pages.admit(cached, budget=16)
    assert held is not None
    bound.pages.seal(held[0], cached, sealed=0, computed=10)
    bound.pages.release(held[0])
    waiting = deque(
        _Sequence(tokens=list(tokens), prompt_length=len(tokens), budget=1)
        for tokens in (cached, range(20, 34))
    )
    batch = sampler._admit(bound, waiting, [], budget=16)
    assert [(len(s.tokens), s.computed, s.sealed) for s in batch] == [
        (10, 8, 4),
        (14, 0, 0),
    ]


def test_a_model_without_an_embedding_is_refused() -> None:
    paged, _ = _models()
    paged.proj_in = None
    with pytest.raises(TypeError, match="proj_in"):
        _sample(_sampler(num_pages=32), paged)


def test_a_budget_per_prompt_must_name_every_prompt() -> None:
    paged, _ = _models()
    with pytest.raises(ValueError, match="zip"):
        _sampler(num_pages=32)(paged, [torch.arange(3)] * 2, max_new_tokens=[2])


def test_a_request_longer_than_the_model_length_is_refused() -> None:
    paged, _ = _models()
    sampler = _sampler(num_pages=32)
    with pytest.raises(ValueError, match="max_model_len"):
        sampler(paged, [torch.arange(10)], max_new_tokens=7)


def _sample(
    sampler: PagedTransformerSampler,
    model: Qwen3,
    budgets: tuple[int, ...] = MAX_NEW,
) -> list[list[int]]:
    outputs = sampler(
        model,
        [torch.tensor(prompt) for prompt in PROMPTS],
        max_new_tokens=budgets,
    )
    return [list(cast(Sequence[int], output.tolist())) for output in outputs]


def _queries(monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
    """Record from now on the tokens each forward computes for each sequence."""
    queries: list[list[int]] = []
    forward = paged_transformer_sampler._Bound.forward

    def recorded(bound: paged_transformer_sampler._Bound, step: _Step) -> Tensor:
        bounds = cast(Sequence[int], step.cu_seqlens.tolist())
        queries.append([end - start for start, end in itertools.pairwise(bounds)])
        return forward(bound, step)

    monkeypatch.setattr(paged_transformer_sampler._Bound, "forward", recorded)
    return queries


def _generate(model: Qwen3, budgets: tuple[int, ...] = MAX_NEW) -> list[list[int]]:
    return [
        list(
            cast(
                Sequence[int],
                generate(
                    model,
                    torch.tensor([prompt]),
                    max_new_tokens=new,
                    temperature=0.0,
                    max_seq_len=16,
                )[0, len(prompt) :].tolist(),
            ),
        )
        for prompt, new in zip(PROMPTS, budgets, strict=True)
    ]


class _RecordingCompiler:
    """Compile nothing: record each call's compile index, kind and batch.

    A forward takes a step last; drawing takes hidden states.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[int, str, int]] = []
        self.compiled = 0

    def __call__[FunctionT: Callable[..., object]](
        self,
        function: FunctionT,
        /,
    ) -> FunctionT:
        index = self.compiled
        self.compiled += 1

        def recorded(*args: object) -> object:
            batch = args[-1]
            self.calls.append(
                (index, "forward", len(batch.seqused_k))
                if isinstance(batch, _Step)
                else (index, "draw", len(cast(Tensor, batch))),
            )
            return function(*args)

        return cast(FunctionT, recorded)


class _Head:
    """A model whose head returns its hidden states as logits, recording batch sizes."""

    def __init__(self) -> None:
        self.seen: list[int] = []

    @property
    def proj_in(self) -> TensorModule | None:
        return None

    @property
    def blocks(self) -> list[nn.Module]:
        return []

    def modules(self) -> Iterator[nn.Module]:
        return iter(())

    def project_to_logits(self, hidden: Tensor, /) -> Tensor:
        self.seen.append(len(hidden))
        return hidden


class _CountingGraph:
    """A captured graph that only counts its replays."""

    def __init__(self) -> None:
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1


@dataclass(frozen=True, slots=True, kw_only=True)
class _Memory:
    """CUDA's memory calls, reporting fixed byte counts."""

    free: int
    total: int
    peak: int
    current: int

    def mem_get_info(self, device: object = None) -> tuple[int, int]:
        del device
        return self.free, self.total

    def reset_peak(self, device: object = None) -> None:
        del device

    def memory_stats(self, device: object = None) -> dict[str, int]:
        del device
        return {
            "allocated_bytes.all.peak": self.peak,
            "allocated_bytes.all.current": self.current,
        }


def _sampler(
    *,
    num_pages: int,
    eos_tokens: list[int] | None = None,
    graph_batch_sizes: list[int] | None = None,
    temperature: float = 0.0,
    memory_fraction: float = 0.9,
    draw_compiler: Compiler | None = None,
    page_size: int = 2,
    max_eager_draw_rows: int = 32,
) -> PagedTransformerSampler:
    config = PagedTransformerSampler.Config()
    config.draw_compiler = draw_compiler
    config.max_eager_draw_rows = max_eager_draw_rows
    config.page_size = page_size
    config.num_pages = num_pages
    config.memory_fraction = memory_fraction
    config.max_num_seqs = 4
    config.max_num_batched_tokens = 16
    config.max_model_len = 16
    config.temperature = temperature
    config.eos_tokens = eos_tokens or []
    config.graph_batch_sizes = graph_batch_sizes or []
    return config.make()


# ``compiler`` fuses the paged one's block, attention and feed-forward pieces.
def _models(
    seed: int = 0,
    *,
    layers: int = 2,
    compiler: Compiler | None = None,
) -> tuple[Qwen3, Qwen3]:
    """Return a tiny Qwen3 with a paged kernel, and its twin with the dense default."""
    config = Qwen3.Config.from_hf(
        {
            "model_type": "qwen3",
            "hidden_size": 16,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "intermediate_size": 24,
            "vocab_size": VOCAB,
            "num_hidden_layers": layers,
        },
    )
    torch.manual_seed(seed)
    dense = config.make().eval()
    block = config.block
    assert isinstance(block, TransformerBlock.Config)
    assert isinstance(block.attn, Attention.Config)
    block.attn.attn_kernel = Sdpa.Config()
    assert isinstance(block.ffn, SwiGLU.Config)
    block.compiler = block.attn.compiler = block.ffn.compiler = compiler
    paged = config.make().eval()
    paged.load_state_dict(dense.state_dict())
    return paged, dense


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
