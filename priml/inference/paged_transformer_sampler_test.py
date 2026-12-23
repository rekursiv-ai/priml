"""Tests for the continuous-batching sampler over a paged key-value cache."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Final, cast
from unittest.mock import Mock

import itertools
import math

from torch import Tensor, nn
from torch._dynamo.utils import counters
from torch.fx.experimental import _config as fx_config

import pytest
import torch

from priml.inference import paged_transformer_sampler
from priml.inference.page_pool import PagePool
from priml.inference.paged_transformer_sampler import (
    PackedRows,
    PagedTransformerSampler,
    SampledTransformer,
    _Graphs,
    _Pending,
    _Sequence,
    _Stage,
    _Step,
    _step,
    pack_rows,
)
from priml.math.probability import mask_top_k, mask_top_p
from priml.model.attention.attention import Attention
from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.kernel import Sdpa
from priml.model.attention.paged_kvcache import PagedDeltaState, PagedKVCache
from priml.model.custom_types import Compiler
from priml.model.generate import TransformerLike, generate
from priml.model.linear import Linear
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.qwen3 import Qwen3
from priml.model.transformer.qwen3_5 import Qwen35
from priml.testing.cuda_graphs import FakeGraph, cpu_cuda_graphs
from priml.testing.devices import CudaMemory, cpu_cuda_memory
from priml.testing.qwen3_5 import hf_config


if TYPE_CHECKING:
    from collections.abc import Iterator
    from contextlib import AbstractContextManager

    from priml.model.custom_types import TensorModule


VOCAB: Final = 37
PROMPTS: Final = ((3, 1, 4), (1, 5, 9, 2, 6), (5, 3))
MAX_NEW: Final = (4, 2, 3)


def test_rows_pack_from_their_starts_with_each_last_token_marked() -> None:
    """Rows of 3 and 2 tokens, the first from position 1; a pending row's token is 0."""
    packed = pack_rows([[5, 6, 7], [8, 9]], starts=[1, 0])
    assert packed.tokens == [6, 7, 8, 9]
    assert packed.positions == [1, 2, 0, 1]
    assert packed.bounds == [0, 2, 4]
    assert packed.last == [1, 3]
    assert packed.longest == 2
    pending = pack_rows([[5, 6, 7], [8, 9]], starts=[3, 2], lengths=[4, 3])
    assert (pending.tokens, pending.positions) == ([0, 0], [3, 2])
    whole = pack_rows([[5, 6, 7], [8, 9]])
    assert (whole.positions, whole.bounds) == ([0, 1, 2, 0, 1], [0, 3, 5])
    assert pack_rows([]) == PackedRows()


def test_rows_pack_refuses_starts_lengths_and_rows_of_unequal_counts() -> None:
    with pytest.raises(ValueError, match="zip"):
        pack_rows([[5, 6], [7]], starts=[0, 0], lengths=[2, 1, 1])
    with pytest.raises(ValueError, match="zip"):
        pack_rows([[5, 6], [7]], starts=[0], lengths=[2])


def test_a_step_refuses_page_rows_of_another_count_than_its_token_rows() -> None:
    with pytest.raises(ValueError, match="zip"):
        _step(
            [[3, 1], [4]],
            [[1]],
            [0, 0],
            [1, 2],
            page_size=2,
            width=3,
            device=torch.device("cpu"),
        )


def test_a_step_shares_one_transfer_per_dtype_only_when_asked() -> None:
    rows = ([[3, 1, 4], [5]], [[1, 2], [3]], [0, 0], [1, 2])
    cpu = torch.device("cpu")
    own = _step(*rows, page_size=2, width=3, device=cpu)
    shared = _step(*rows, page_size=2, width=3, device=cpu, shared=True)
    fields = [
        (
            step.tokens,
            step.positions,
            step.slot_mapping,
            step.last,
            step.states,
            step.cu_seqlens,
            step.seqused_k,
            step.page_table,
        )
        for step in (own, shared)
    ]
    assert all(map(torch.equal, *fields))
    storages = [{t.untyped_storage().data_ptr() for t in step} for step in fields]
    assert [len(found) for found in storages] == [8, 2]
    assert {t.storage_offset() for t in fields[0]} == {0}


def test_each_record_builds_empty() -> None:
    step = _Step()
    assert step.tokens.numel() == step.head(0).last.numel() == 0
    assert step.max_seqlen_q == 0
    sequence = _Sequence()
    assert (sequence.tokens, sequence.prompt_length, sequence.budget) == ([], 0, 0)
    pending = _Pending()
    assert (pending.batch, pending.chunks, pending.drawn.numel()) == ([], [], 0)
    pending.ready.synchronize()
    graphs = _Graphs()
    assert (graphs.largest, graphs.buffers.tokens.numel()) == (0, 0)
    stage = _Stage()
    assert (stage.device.type, stage.blocks, stage.slots.mapping.numel()) == (
        "cpu",
        [],
        0,
    )


def test_each_token_reaches_the_caller_as_it_lands() -> None:
    """A caller streams each continuation; a stop token ends one early."""
    paged, dense = _models()
    expected = _generate(dense, (6, 6, 6))
    stop = expected[1][2]
    landed: list[tuple[int, int]] = []
    outputs = _sampler(num_pages=32, eos_tokens=[stop])(
        paged,
        [torch.tensor(prompt) for prompt in PROMPTS],
        max_new_tokens=6,
        on_token=lambda index, token: landed.append((index, token)),
    )
    for index, output in enumerate(outputs):
        assert [token for row, token in landed if row == index] == output.tolist()
    assert landed.count((1, stop)) == 1


def test_greedy_tokens_match_generate_token_for_token() -> None:
    paged, dense = _models()
    sampler = _sampler(num_pages=32)
    assert _sample(sampler, paged) == _generate(dense)


def test_a_hybrid_model_samples_greedy_tokens_as_generate_does() -> None:
    """Qwen3.5's delta layers keep a state slot per sequence beside paged attention."""
    paged, dense = _hybrid_models()
    assert _sample(_sampler(num_pages=32), paged) == _generate(dense)


def test_a_preempted_hybrid_sequence_recomputes_its_delta_state() -> None:
    """A delta layer's state sums every token before, so an evicted sequence keeps no
    page another can reuse and prefills whole.
    """
    paged, dense = _hybrid_models()
    sampler = _sampler(num_pages=7)
    budgets = (6, 6, 6)
    assert _sample(sampler, paged, budgets) == _generate(dense, budgets)
    assert sampler.num_preemptions > 0


def test_graphed_hybrid_decode_matches_generate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Padding rows read and write the never-used state slot 0."""
    paged, dense = _hybrid_models()
    cpu_cuda_graphs(monkeypatch)
    graphed = _sampler(num_pages=32, graph_batch_sizes=[1, 2, 4])
    assert _sample(graphed, paged) == _generate(dense)
    assert _sample(graphed, paged) == _generate(dense)


@pytest.mark.parametrize("hybrid", [False, True])
def test_a_prompt_longer_than_a_step_prefills_over_several_steps(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hybrid: bool,
) -> None:
    """Five tokens a step: the 12-token prompt prefills in chunks, beside decodes."""
    paged, dense = _hybrid_models() if hybrid else _models()
    sampler = _sampler(num_pages=32, max_num_batched_tokens=5)
    sampler._bind(paged)
    queries = _queries(monkeypatch)
    prompts = (*PROMPTS, tuple(range(12)))
    budgets = (*MAX_NEW, 3)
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
    # Prompts of 3, 5, 2 and 12 tokens. Decodes go first, then the prefills under
    # way, then the waiting, each taking what room the step's 5 tokens leave.
    assert queries == [
        [3, 2],
        [1, 3, 1],
        [1, 1, 1, 2],
        [1, 1, 3],
        [1, 4],
        [3],
        [1],
        [1],
    ]
    assert sampler.num_preemptions == 0


@pytest.mark.parametrize("hybrid", [False, True])
def test_a_prefill_under_way_resumes_after_an_eviction(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hybrid: bool,
) -> None:
    """Nine pages run short while the 12-token prompt prefills: the step that evicts
    lands what is in flight, and the next resumes every prefill under way.
    """
    paged, dense = _hybrid_models() if hybrid else _models()
    resumed: list[bool] = []
    advance = PagedTransformerSampler._advance

    def recorded(
        self: PagedTransformerSampler,
        bound: paged_transformer_sampler._Bound,
        waiting: deque[_Sequence],
        running: list[_Sequence],
        pending: paged_transformer_sampler._Pending | None,
    ) -> paged_transformer_sampler._Pending | None:
        if pending is None:
            resumed.append(any(len(s.tokens) - s.computed > 1 for s in running))
        return advance(self, bound, waiting, running, pending)

    monkeypatch.setattr(PagedTransformerSampler, "_advance", recorded)
    sampler = _sampler(num_pages=9, max_num_batched_tokens=5)
    prompts = (*PROMPTS, tuple(range(12)))
    budgets = (4, 4, 4, 4)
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
    assert sampler.num_preemptions == 2
    assert any(resumed)


def test_consecutive_blocks_on_one_device_run_as_one_stage() -> None:
    """A model too large for one device holds its layers on several, in order."""
    paged, _ = _models(layers=4)
    blocks = list(paged.blocks)
    blocks[2].to("meta")
    stages = paged_transformer_sampler._stages(paged)
    assert [(device.type, len(group)) for device, group in stages] == [
        ("cpu", 2),
        ("meta", 1),
        ("cpu", 1),
    ]
    assert [block for _, group in stages for block in group] == blocks


def test_a_step_crosses_to_each_stage_s_device_with_its_messages() -> None:
    """The second block and the head on another device: the activations follow."""
    paged, _ = _models()
    list(paged.blocks)[1].to("meta")
    assert isinstance(paged.proj_out, nn.Module)
    paged.proj_out.to("meta")
    bound = _sampler(num_pages=32)._bind(paged)
    assert [stage.device.type for stage in bound.stages] == ["cpu", "meta"]
    seen: list[set[str]] = []

    def recorded(
        module: nn.Module,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        del module
        seen.append(
            {t.device.type for t in (*args, *kwargs.values()) if isinstance(t, Tensor)},
        )

    list(paged.blocks)[1].register_forward_pre_hook(recorded, with_kwargs=True)
    step = _step(
        [[3, 1, 4]],
        [[1, 2]],
        [0],
        [1],
        page_size=2,
        width=8,
        device=bound.device,
    )
    hidden = bound.forward(step)
    assert hidden.device.type == "meta"
    assert hidden.shape == (1, 16)
    # The activations and every message the second block reads crossed with it.
    assert seen == [{"meta"}]
    first, second = bound.stages
    assert {first.slots.mapping.device.type, first.slots.states.device.type} == {"cpu"}
    assert {second.slots.mapping.device.type, second.slots.states.device.type} == {
        "meta",
    }


def test_a_message_moves_with_its_tensors() -> None:
    meta = torch.device("meta")
    first, second = paged_transformer_sampler._moved(
        (torch.ones(2), {"positions": torch.ones(3), "max_seqlen_q": 5}),
        meta,
    )
    positions = second["positions"]
    assert isinstance(positions, Tensor)
    assert first.device == positions.device == meta
    assert second["max_seqlen_q"] == 5


def test_a_split_model_replays_no_graph() -> None:
    """A CUDA graph captures one device's work."""
    paged, _ = _models()
    list(paged.blocks)[1].to("meta")
    sampler = _sampler(num_pages=32, graph_batch_sizes=[1])
    with pytest.raises(ValueError, match="graph"):
        sampler._bind(paged)


@pytest.mark.gpu_torch_cuda
# fla's NSA module warns and falls back to its own kernels when flash_attn is absent.
@pytest.mark.filterwarnings("ignore:Flash Attention is not installed:ImportWarning")
@pytest.mark.parametrize("hybrid", [False, True])
def test_a_model_split_across_two_gpus_samples_as_on_one(*, hybrid: bool) -> None:
    """Half the layers on each of two GPUs, with or without evictions, as on one."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    paged, _ = _hybrid_models() if hybrid else _models()
    paged.to("cuda:0")
    budgets = (6, 6, 6)
    whole = _sample(_sampler(num_pages=32), paged)
    preempted = _sample(_sampler(num_pages=7), paged, budgets)
    # A tempered draw runs priml's Triton kernel on the device holding the logits.
    torch.manual_seed(0)
    drawn = _sample(_sampler(num_pages=32, temperature=1.0), paged)
    blocks = list(paged.blocks)
    for block in blocks[len(blocks) // 2 :]:
        block.to("cuda:1")
    assert isinstance(paged.proj_out, nn.Module)
    paged.proj_out.to("cuda:1")
    if isinstance(paged, Qwen35):
        assert isinstance(paged.norm, nn.Module)
        paged.norm.to("cuda:1")
    assert _sample(_sampler(num_pages=32), paged) == whole
    assert _sample(_sampler(num_pages=7), paged, budgets) == preempted
    torch.manual_seed(0)
    assert _sample(_sampler(num_pages=32, temperature=1.0), paged) == drawn


def test_pages_longer_than_any_sequence_sample_as_short_ones() -> None:
    """Pages of 32 tokens under a 16-token limit: every sequence fits one page."""
    paged, dense = _models()
    assert _sample(_sampler(num_pages=4, page_size=32), paged) == _generate(dense)


def test_preempted_sequences_recompute_and_keep_their_tokens() -> None:
    """Six pages of two tokens hold every prompt, but not all three as they grow."""
    paged, dense = _models()
    sampler = _sampler(num_pages=7)
    budgets = (6, 6, 6)
    assert _sample(sampler, paged, budgets) == _generate(dense, budgets)
    assert sampler.num_preemptions > 0


def test_a_sequence_that_ends_as_an_eviction_lands_leaves_the_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Six pages: the step that runs out of them lands the one in flight, in which
    the first sequence spends its budget of 2.
    """
    paged, dense = _models()
    ended: list[int] = []
    land = PagedTransformerSampler._land

    def landed(
        self: PagedTransformerSampler,
        bound: paged_transformer_sampler._Bound,
        pending: paged_transformer_sampler._Pending,
        running: list[_Sequence],
    ) -> None:
        before = len(running)
        land(self, bound, pending, running)
        ended.append(before - len(running))

    monkeypatch.setattr(PagedTransformerSampler, "_land", landed)
    sampler = _sampler(num_pages=6)
    budgets = (2, 4, 2)
    assert _sample(sampler, paged, budgets) == _generate(dense, budgets)
    assert sampler.num_preemptions == 1
    assert sum(ended) == len(budgets)


def test_a_readmitted_sequence_prefills_only_the_tokens_its_pages_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An evicted sequence's sealed pages spare it recomputing their tokens."""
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
    """The host launches step N+1 while step N runs, then reads N's tokens."""
    paged, dense = _models()
    events: list[str] = []
    launch = PagedTransformerSampler._launch
    land = PagedTransformerSampler._land

    def launched(
        self: PagedTransformerSampler,
        bound: paged_transformer_sampler._Bound,
        batch: list[_Sequence],
        ends: list[int],
        *,
        drawn: Tensor | None = None,
    ) -> paged_transformer_sampler._Pending:
        events.append("launch")
        return launch(self, bound, batch, ends, drawn=drawn)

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


def test_a_stop_ends_every_sequence_where_it_stands() -> None:
    """A caller that gives up stops the device at the next step, not its budget."""
    paged, dense = _models()
    expected = _generate(dense, (6, 6, 6))
    asked: list[int] = []

    def stopped() -> bool:
        asked.append(1)
        return len(asked) > 3

    sampler = _sampler(num_pages=32)
    outputs = sampler(
        paged,
        [torch.tensor(prompt) for prompt in PROMPTS],
        max_new_tokens=6,
        stop=stopped,
    )
    got = [output.tolist() for output in outputs]
    assert all(
        want[: len(tokens)] == tokens
        for tokens, want in zip(got, expected, strict=True)
    )
    assert all(len(tokens) < 6 for tokens in got)
    # The sampler serves the next call from scratch.
    assert _sample(sampler, paged, (6, 6, 6)) == expected


def test_a_call_that_raises_gives_back_every_page_and_state_slot() -> None:
    """A failing callback mid-run leaves the next call the whole pool."""
    paged, dense = _models()
    sampler = _sampler(num_pages=7)

    def failed(index: int, token: int) -> None:
        raise RuntimeError(f"Token {token} of prompt {index} failed.")

    with pytest.raises(RuntimeError, match="failed"):
        sampler(
            paged,
            [torch.tensor(prompt) for prompt in PROMPTS],
            max_new_tokens=6,
            on_token=failed,
        )
    bound = sampler._bind(paged)
    assert bound.pages.free == sampler.num_pages - 1
    assert len(bound.states) == sampler.config.max_num_seqs
    budgets = (6, 6, 6)
    assert _sample(sampler, paged, budgets) == _generate(dense, budgets)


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
    """Three 2-token prompts leave a 14-token one 10 tokens of the 16-token step; the
    next step, three decodes beside it, its other 4.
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
    assert queries[:2] == [[2, 2, 2, 10], [1, 1, 1, 4]]


def test_a_cuda_step_records_when_its_tokens_reach_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reading the tokens waits for their copy alone, not for the step queued after."""
    recorded: list[str] = []

    class _Event:
        def record(self, stream: object) -> None:
            recorded.append(f"record on {stream}")

        def synchronize(self) -> None:
            recorded.append("synchronize")

    monkeypatch.setattr(torch.cuda, "Event", _Event)
    # The stream of the device that drew the tokens: a split model draws on its last.
    monkeypatch.setattr(torch.cuda, "current_stream", "stream {}".format)
    ready = paged_transformer_sampler._ready(torch.device("cuda", 1))
    ready.synchronize()
    assert recorded == ["record on stream cuda:1", "synchronize"]
    paged_transformer_sampler._ready(torch.device("cpu")).synchronize()
    assert recorded == ["record on stream cuda:1", "synchronize"]


def test_padding_rows_attend_no_keys_and_write_to_page_0() -> None:
    """A padding row left with a past sequence's keys would attend all of them."""
    layout = partial(_step, page_size=2, width=5, device=torch.device("cpu"))
    past = layout([[1] * 7] * 3, [[1, 2, 5, 6]] * 3, [6] * 3, [4, 5, 6])
    graphs = _Graphs(buffers=past, largest=3)
    graph = _CountingGraph()
    graphs.captured[3] = (graph, torch.zeros(3, 2))
    live = layout([[5, 6, 7]], [[3, 4]], [2], [2])
    graphs.replay(live, 1)
    assert graphs.buffers.seqused_k.tolist() == [3, 0, 0]
    assert graphs.buffers.slot_mapping.tolist() == [4 * 2 + 0, 0, 0]
    assert graphs.buffers.states.tolist() == [2, 0, 0]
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
    """Graph sizes step by 16 rows, keeping padded rows few, up to 1,024 sequences."""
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
    kernel by the batch, so a prompt beside a full batch of decodes needs its own.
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
        assert isinstance(cache, PagedKVCache)
        assert cache.k[0].any()
        assert not cache.k[1:].any()
        assert not cache.v[1:].any()


def test_binding_writes_only_the_never_used_state_slot_0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warming and capturing run on slot 0, which no sequence is given."""
    paged, _ = _hybrid_models()
    cpu_cuda_graphs(monkeypatch)
    bound = _sampler(num_pages=32, graph_batch_sizes=[1, 2])._bind(paged)
    states = [c for c in bound.cache.values() if isinstance(c, PagedDeltaState)]
    assert states
    for state in states:
        # A slot for each of the 4 sequences at once, and slot 0.
        assert state.conv.shape[0] == state.recurrent.shape[0] == 4 + 1
        assert state.recurrent[0].any()
        assert not state.conv[1:].any()
        assert not state.recurrent[1:].any()
    assert 0 not in bound.states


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
    # False, not None: None leaves dynamo its default, which ties equal sizes.
    assert all(value is False for value in seen)
    assert fx_config.use_duck_shape


@pytest.mark.compute_torch_compile
def test_binding_compiles_every_prefill_shape_before_the_first_request() -> None:
    """A first request of one token would compile its size-1 shapes as constants,
    and the next prompt of any other length would compile everything again.
    """
    torch.compiler.reset()
    pieces = cast(Compiler, partial(torch.compile, dynamic=True, backend="eager"))
    paged, dense = _models(compiler=pieces)
    sampler = _sampler(num_pages=32)
    sampler(paged, [torch.tensor([0])], max_new_tokens=1)
    compiled = counters["stats"]["unique_graphs"]
    assert _sample(sampler, paged) == _generate(dense)
    assert counters["stats"]["unique_graphs"] == compiled
    torch.compiler.reset()


def test_each_step_rotates_once_for_every_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each step computes ``cos_sin`` once and hands it to every attention."""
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


def test_a_tempered_draw_samples_the_head_s_logits_at_the_sampler_s_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drawn = torch.tensor([2, 0])
    draw = Mock(return_value=drawn)
    monkeypatch.setattr(paged_transformer_sampler, "gumbel_max", draw)
    hidden = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]])
    assert _sampler(num_pages=32, temperature=0.5).draw(_Head(), hidden) is drawn
    draw.assert_called_once_with(hidden, temperature=0.5)
    assert cast("tuple[object, ...]", draw.call_args.args)[0] is hidden


@pytest.mark.parametrize(("top_k", "top_p"), [(2, 1.0), (0, 0.9), (2, 0.9)])
def test_a_truncated_draw_samples_the_truncated_tempered_logits(
    monkeypatch: pytest.MonkeyPatch,
    *,
    top_k: int,
    top_p: float,
) -> None:
    """The sampler truncates the logits it divided by its temperature, in float32,
    then draws them as they are.
    """
    drawn = torch.tensor([2, 0])
    draw = Mock(return_value=drawn)
    monkeypatch.setattr(paged_transformer_sampler, "gumbel_max", draw)
    config = PagedTransformerSampler.Config()
    config.temperature = 0.5
    config.top_k = top_k
    config.top_p = top_p
    hidden = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]], dtype=torch.bfloat16)
    assert config.make().draw(_Head(), hidden) is drawn
    (logits,) = cast("tuple[Tensor]", draw.call_args.args)
    tempered = hidden.float() / 0.5
    tempered = tempered.masked_fill(~mask_top_k(tempered, top_k), -math.inf)
    expected = tempered.masked_fill(~mask_top_p(tempered, top_p), -math.inf)
    assert torch.equal(logits, expected)
    assert draw.call_args.kwargs == {"temperature": 1.0}


def test_top_k_of_one_draws_the_likeliest_token_at_any_temperature() -> None:
    torch.manual_seed(0)
    config = PagedTransformerSampler.Config()
    config.temperature = 2.0
    config.top_k = 1
    hidden = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
    assert config.make().draw(_Head(), hidden).tolist() == [2, 0, 1]


def test_the_pool_fills_the_device_memory_it_is_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pages fill ``memory_fraction`` of the device, less what the warmup peaked at."""
    kib = 1 << 10
    cpu_cuda_memory(
        monkeypatch,
        {
            torch.device("cpu"): CudaMemory(
                free=12 * kib,
                total=16 * kib,
                peak=3 * kib // 2,
                current=kib // 2,
            ),
        },
    )
    paged, dense = _models()
    sampler = _sampler(num_pages=-1, memory_fraction=0.5)
    assert _sample(sampler, paged) == _generate(dense)
    # 8 KiB allowed, 4 KiB in use, 1 KiB of warmup peak: 3 KiB for pages, each
    # 2 layers x keys and values x 2 tokens x 2 heads x 4 channels x 4 bytes.
    assert sampler.num_pages == 3 * kib // (2 * 2 * 2 * 2 * 4 * 4)


@pytest.mark.parametrize(("meta_free_kib", "fitting"), [(12, 31), (8, -1)])
def test_pages_fit_the_device_with_the_least_room_for_its_own_layers(
    monkeypatch: pytest.MonkeyPatch,
    *,
    meta_free_kib: int,
    fitting: int,
) -> None:
    """Each device's memory holds only its own layers' pages, counted floored.

    A page is 64 bytes on the host's one layer and 128 on meta's two. The host's
    8 KiB less 1 KiB of peak fits 112; meta's room fits 31 pages, or -1 once its
    use already passes the fraction.
    """
    kib = 1 << 10
    devices = cpu_cuda_memory(
        monkeypatch,
        {
            torch.device("cpu"): CudaMemory(free=16 * kib, total=16 * kib, peak=kib),
            torch.device("meta"): CudaMemory(
                free=meta_free_kib * kib,
                total=16 * kib,
                peak=64,
            ),
        },
    )
    hidden = Mock(return_value=torch.zeros(2, 3))
    monkeypatch.setattr(paged_transformer_sampler._Bound, "forward", hidden)
    # One page per layer: a page other than the first would not exist.
    pages = [
        torch.zeros(1, 2, 1, 4, device=device) for device in ("cpu", "meta", "meta")
    ]
    bound = paged_transformer_sampler._Bound(
        model=cast("SampledTransformer", _Head()),
        proj_in=Linear.Config(1, 1).make(),
        cache={((layer, 3),): PagedKVCache(k=k, v=k) for layer, k in enumerate(pages)},
        stages=[],
        device=torch.device("cpu"),
        pages=PagePool(0, page_size=2),
        states=deque(),
        readback=(torch.empty(0), torch.empty(0)),
    )
    sampler = _sampler(num_pages=-1, memory_fraction=0.5)
    assert sampler._fitting_pages(bound) == fitting
    assert devices.reset == [torch.device("cpu"), torch.device("meta")]
    hidden.assert_called_once()


def test_a_device_with_no_room_for_pages_is_refused_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No room for a page is refused, rather than allocating a negative pool."""
    kib = 1 << 10
    cpu_cuda_memory(
        monkeypatch,
        {torch.device("cpu"): CudaMemory(free=kib, total=16 * kib, peak=kib)},
    )
    paged, _ = _models()
    with pytest.raises(ValueError, match="max_num_batched_tokens=16"):
        _sampler(num_pages=-1)._bind(paged)


def test_a_request_the_whole_pool_cannot_hold_is_refused() -> None:
    paged, _ = _models()
    sampler = _sampler(num_pages=4)
    with pytest.raises(ValueError, match="pages"):
        sampler(paged, [torch.arange(5)], max_new_tokens=2)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("temperature", -1.0, "temperature"),
        ("page_size", 0, "page_size"),
        ("top_k", -1, "top_k must be nonnegative; got -1"),
        ("top_p", 0.0, r"top_p must be in \(0, 1\]; got 0\.0"),
        ("top_p", 1.5, r"top_p must be in \(0, 1\]; got 1\.5"),
        ("top_p", float("nan"), r"top_p must be in \(0, 1\]; got nan"),
        ("max_num_seqs", 33, "max_num_batched_tokens=32 is less than max_num_seqs=33"),
    ],
)
def test_the_config_refuses_what_cannot_run(
    field: str,
    value: float,
    message: str,
) -> None:
    config = PagedTransformerSampler.Config()
    config.max_num_batched_tokens = 32
    config.max_num_seqs = 4
    config.max_model_len = 16
    setattr(config, field, value)
    with pytest.raises(ValueError, match=message):
        config.make()


def test_a_page_of_one_token_runs_and_a_new_sampler_has_evicted_nothing() -> None:
    config = PagedTransformerSampler.Config()
    config.page_size = 1
    assert config.make().num_preemptions == 0


@pytest.mark.parametrize(
    ("lengths", "free", "running", "admitted"),
    [
        ((10, 6), 19, 0, [(10, 10), (6, 6)]),
        ((10, 7), 19, 0, [(10, 10), (7, 6)]),
        ((6, 2), 3, 0, [(6, 6)]),
        ((6,), 2, 0, []),
        ((2, 2, 2), 19, 2, [(2, 2), (2, 2)]),
        ((16, 2), 19, 0, [(16, 16)]),
        # One token of room left still starts the next prefill.
        ((15, 4), 19, 0, [(15, 15), (4, 1)]),
    ],
)
def test_a_prefill_admits_in_order_up_to_its_tokens_pages_and_sequences(
    lengths: tuple[int, ...],
    free: int,
    running: int,
    admitted: list[tuple[int, int]],
) -> None:
    """16 tokens a prefill, 4 sequences at once, and 2-token pages: a sequence the
    pages hold is admitted, and computes what of it the step has room for.
    """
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
    assert [(len(sequence.tokens), end) for sequence, end in batch] == admitted
    pages = [-(-length // 2) for length, _ in admitted]
    assert [len(sequence.pages) for sequence, _ in batch] == pages
    assert bound.pages.free == free - sum(pages)


def test_a_prefill_spends_its_token_budget_only_on_tokens_it_computes() -> None:
    """10 tokens, 8 of them cached, cost 2 of the 16: a 14-token prompt still fits."""
    paged, _ = _models()
    sampler = _sampler(num_pages=20)
    bound = sampler._bind(paged)
    bound.pages = PagePool(20, page_size=2)
    cached = list(range(10))
    held = bound.pages.admit(cached)
    assert held is not None
    bound.pages.seal(held[0], cached, sealed=0, computed=10)
    bound.pages.release(held[0])
    waiting = deque(
        _Sequence(tokens=list(tokens), prompt_length=len(tokens), budget=1)
        for tokens in (cached, range(20, 34))
    )
    batch = sampler._admit(bound, waiting, [], budget=16)
    assert [(len(s.tokens), s.computed, s.sealed, end) for s, end in batch] == [
        (10, 8, 4, 10),
        (14, 0, 0, 14),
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
    model: SampledTransformer,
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


def _generate(
    model: TransformerLike,
    budgets: tuple[int, ...] = MAX_NEW,
) -> list[list[int]]:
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


def _sampler(
    *,
    num_pages: int,
    eos_tokens: list[int] | None = None,
    graph_batch_sizes: list[int] | None = None,
    temperature: float = 0.0,
    memory_fraction: float = 0.9,
    page_size: int = 2,
    max_num_batched_tokens: int = 16,
) -> PagedTransformerSampler:
    config = PagedTransformerSampler.Config()
    config.page_size = page_size
    config.num_pages = num_pages
    config.memory_fraction = memory_fraction
    config.max_num_seqs = 4
    config.max_num_batched_tokens = max_num_batched_tokens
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


def _hybrid_models() -> tuple[Qwen35, Qwen35]:
    """Return a tiny Qwen3.5 whose full attention has a paged kernel, and its twin."""
    config = Qwen35.Config.from_hf({**hf_config(), "vocab_size": VOCAB})
    torch.manual_seed(0)
    dense = config.make().eval()
    assert isinstance(config.block, list)
    for block in config.block:
        assert isinstance(block, TransformerBlock.Config)
        if isinstance(block.attn, GatedAttention.Config):
            block.attn.attn_kernel = Sdpa.Config()
    paged = config.make().eval()
    paged.load_state_dict(dense.state_dict())
    return paged, dense


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
