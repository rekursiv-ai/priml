"""Tests for the continuous-batching sampler over a paged key-value cache."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Final, cast
from unittest.mock import Mock

import contextlib
import itertools
import math
import re

from torch import Tensor, nn
from torch._dynamo import config as dynamo_config
from torch._dynamo.utils import counters
from torch.fx.experimental import _config as fx_config
from torch.utils._pytree import tree_leaves

import pytest
import torch

from priml.inference import paged_transformer_sampler
from priml.inference.page_pool import PagePool
from priml.inference.paged_transformer_sampler import (
    Completion,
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
from priml.model.attention import (
    flash,
    kernel as attention_kernel,
)
from priml.model.attention.attention import Attention
from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.gated_delta_net import GatedDeltaNet
from priml.model.attention.kernel import Sdpa, SdpaPaged
from priml.model.attention.paged_kvcache import PagedDeltaState, PagedKVCache
from priml.model.custom_types import Compiler
from priml.model.generate import TransformerLike, generate
from priml.model.linear import Linear
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.qwen3 import Qwen3
from priml.model.transformer.qwen3_5 import Qwen35
from priml.testing.bfb import fill_parameters, host_agnostic_numerics
from priml.testing.cuda_graphs import FakeGraph, cpu_cuda_graphs
from priml.testing.devices import CudaMemory, cpu_cuda_memory
from priml.testing.qwen3_5 import hf_config


if TYPE_CHECKING:
    from collections.abc import Iterator
    from contextlib import AbstractContextManager

    from priml.model.attention.paged_decode_kernel import PagedDecode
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


@pytest.mark.parametrize("shared", [False, True])
def test_a_step_lays_out_the_chunks_of_the_rows_after_its_decodes(
    *,
    shared: bool,
) -> None:
    """Beside two decodes, prompts of 130 tokens, 64 and, past a cached one, 2."""
    lengths = [5, 9, 130, 64, 3]
    step = _step(
        [[7] * length for length in lengths],
        [[1]] * 5,
        [4, 8, 0, 0, 1],
        [1, 2, 3, 4, 5],
        page_size=130,
        width=1,
        device=torch.device("cpu"),
        shared=shared,
    )
    bounds, chunks = step.prompts
    assert step.decode_rows == 2
    assert bounds.tolist() == [0, 130, 194, 196]
    assert chunks.tolist() == [[0, 0], [0, 1], [0, 2], [1, 0], [2, 0]]
    assert bounds.dtype == chunks.dtype == torch.int32


def test_a_decode_has_no_prompt_chunks() -> None:
    step = _step(
        [[7, 7], [7]],
        [[1], [2]],
        [1, 0],
        [1, 2],
        page_size=2,
        width=1,
        device=torch.device("cpu"),
    )
    assert [tuple(t.shape) for t in step.prompts] == [(1,), (0, 2)]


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
    sampler.bind(paged)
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


def test_a_step_crosses_to_each_stage_s_device_with_its_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second block and the head on another device: the activations follow, and
    last the index of the rows' last tokens, which one GPU refuses from another.
    """
    paged, _ = _models()
    list(paged.blocks)[1].to("meta")
    assert isinstance(paged.proj_out, nn.Module)
    paged.proj_out.to("meta")
    sampler = _sampler(num_pages=32)
    sampler.bind(paged)
    bound = sampler._require_bound()
    assert [stage.device.type for stage in bound.stages] == ["cpu", "meta"]
    seen: list[set[str]] = []

    def recorded(
        module: nn.Module,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        del module
        seen.append(
            {
                t.device.type
                for t in tree_leaves((args, kwargs))
                if isinstance(t, Tensor)
            },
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
    moved = Mock(wraps=paged_transformer_sampler._moved)
    monkeypatch.setattr(paged_transformer_sampler, "_moved", moved)
    hidden = bound.forward(step)
    assert moved.call_args.args == (step.last, torch.device("meta"))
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
    message = (
        "A model split across devices replays no CUDA graph, which captures one "
        "device's work; set graph_batch_sizes to []."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        sampler.bind(paged)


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


@pytest.mark.parametrize("graphed", [False, True])
@pytest.mark.parametrize(
    ("budget", "stop_at"),
    [
        # The last token drawn was fed to no step.
        (5, None),
        # The step in flight when a stop token is read has fed it.
        (5, 2),
        # A stop token that ends its budget too has no step in flight.
        (3, 2),
    ],
)
def test_the_next_turn_of_a_hybrid_conversation_computes_only_what_it_adds(
    monkeypatch: pytest.MonkeyPatch,
    budget: int,
    stop_at: int | None,
    *,
    graphed: bool,
) -> None:
    """Two conversations of three turns each keep their state between turns."""
    paged, dense = _hybrid_models()
    cpu_cuda_graphs(monkeypatch)
    contexts = [[3, 1, 4], [1, 5]]
    drawn = [_continuation(dense, context, budget) for context in contexts]
    eos = list[int]() if stop_at is None else [drawn[0][stop_at]]
    sampler = _sampler(
        num_pages=40,
        eos_tokens=eos,
        graph_batch_sizes=[1, 2] if graphed else None,
        max_model_len=32,
    )
    sampler.bind(paged)
    fed = [0, 0]
    for added in (list[int](), [7, 2, 8], [6]):
        contexts = [context + added for context in contexts]
        before = sampler.num_tokens
        ids = [sampler.add_request(c, max_new_tokens=budget) for c in contexts]
        ended = {c.request_id: c for c in _drained(sampler)}
        computed = 0
        for index, (request, context) in enumerate(zip(ids, contexts, strict=True)):
            tokens = ended[request].token_ids
            want = _continuation(dense, context, budget)
            assert tokens == want[: _stop(want, eos)]
            in_flight = tokens[-1] in eos and len(tokens) < budget
            total = len(context) + len(tokens) - (not in_flight)
            computed += total - fed[index]
            fed[index] = total
            context.extend(tokens)
        assert sampler.num_tokens - before == computed
    assert sampler.num_preemptions == 0


def test_a_prompt_that_leaves_a_parked_conversation_computes_all_of_its_own() -> None:
    """Its state sums tokens this prompt lacks; nor can a prompt that ends where the
    state does continue it, since the step must return its last token's output.
    """
    paged, dense = _hybrid_models()
    sampler = _sampler(num_pages=40)
    sampler.bind(paged)
    sampler.add_request((3, 1, 4, 1), max_new_tokens=3)
    (first,) = _drained(sampler)
    whole = [3, 1, 4, 1, *first.token_ids]
    for context in ([*whole[:5], 36 - whole[5], 9], whole[:-1], whole[:3]):
        before = sampler.num_tokens
        sampler.add_request(context, max_new_tokens=1)
        (turn,) = _drained(sampler)
        assert turn.token_ids == _continuation(dense, context, 1)
        assert sampler.num_tokens - before == len(context)


def test_one_parked_state_continues_one_of_two_requests_for_it() -> None:
    paged, dense = _hybrid_models()
    sampler = _sampler(num_pages=40)
    sampler.bind(paged)
    sampler.add_request((3, 1, 4), max_new_tokens=3)
    (first,) = _drained(sampler)
    context = [3, 1, 4, *first.token_ids, 8]
    before = sampler.num_tokens
    for _ in range(2):
        sampler.add_request(context, max_new_tokens=3)
    ended = _drained(sampler)
    want = _continuation(dense, context, 3)
    assert [c.token_ids for c in ended] == [want, want]
    # The state holds all but the last token drawn.
    assert sampler.num_tokens - before == 2 * (len(context) + 2) - (len(context) - 2)
    _assert_every_state_slot_kept_once(sampler)


def test_a_turn_continues_the_longest_of_the_parked_states_it_extends() -> None:
    paged, dense = _hybrid_models()
    sampler = _sampler(num_pages=40)
    sampler.bind(paged)
    context = [3, 1, 4, 1, 5]
    for length in (5, 3, 4):
        sampler.add_request(context[:length], max_new_tokens=1)
        _drained(sampler)
    sampler.add_request([*context, 9], max_new_tokens=1)
    before = sampler.num_tokens
    (turn,) = _drained(sampler)
    assert turn.token_ids == _continuation(dense, [*context, 9], 1)
    assert sampler.num_tokens - before == 1


def test_the_oldest_parked_sequence_gives_way_before_one_running_is_evicted() -> None:
    """Of 9 pages, two parked sequences hold 2 each and count as free. A third grows
    to 7: the older parked one is dropped for it, and the newer still continues.
    """
    paged, dense = _hybrid_models()
    sampler = _sampler(num_pages=10)
    sampler.bind(paged)
    turns: list[list[int]] = []
    for prompt in ([3, 1, 4], [1, 5, 9]):
        sampler.add_request(prompt, max_new_tokens=2)
        (ended,) = _drained(sampler)
        turns.append([*prompt, *ended.token_ids])
    assert sampler.num_pages_free == 9
    assert sampler._require_bound().pages.free == 5
    sampler.add_request([2, 6], max_new_tokens=12)
    (grown,) = _drained(sampler)
    assert grown.token_ids == _continuation(dense, [2, 6], 12)
    assert sampler.num_preemptions == 0
    assert sampler.num_pages_free == 9
    computed: list[int] = []
    for context in (turns[1], turns[0]):
        before = sampler.num_tokens
        sampler.add_request(context, max_new_tokens=1)
        (turn,) = _drained(sampler)
        assert turn.token_ids == _continuation(dense, context, 1)
        computed.append(sampler.num_tokens - before)
    assert computed == [1, 5]
    _assert_every_state_slot_kept_once(sampler)


def test_a_sequence_parked_as_another_runs_short_of_pages_gives_way_at_once() -> None:
    """The second needs a page while the first's last token is still in flight and
    every page is held: reading that token parks the first, which then gives way.
    """
    paged, dense = _hybrid_models()
    sampler = _sampler(num_pages=6)
    sampler.bind(paged)
    requests = (([3, 1, 4], 2), ([1, 5, 9, 2, 6], 4))
    for prompt, new in requests:
        sampler.add_request(prompt, max_new_tokens=new)
    ended = _drained(sampler)
    assert [c.token_ids for c in ended] == [_continuation(dense, *r) for r in requests]
    assert sampler.num_preemptions == 0


@pytest.mark.parametrize("graphed", [False, True])
def test_a_parked_state_keeps_every_bit_while_other_sequences_run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    graphed: bool,
) -> None:
    """A decode updates its rows' slots where they lie: one prefills beside the other's
    decode, then both decode, padded to 4 rows by a graph. No slot but theirs moves.
    """
    paged, _ = _hybrid_models()
    cpu_cuda_graphs(monkeypatch)
    sampler = _sampler(num_pages=40, graph_batch_sizes=[4] if graphed else None)
    sampler.bind(paged)
    sampler.add_request([3, 1, 4], max_new_tokens=3)
    _drained(sampler)
    bound = sampler._require_bound()
    (parked,) = bound.parked
    pools = [
        pool
        for cache in bound.cache.values()
        if isinstance(cache, PagedDeltaState)
        for pool in (cache.conv, cache.recurrent)
    ]
    before = [pool[parked.state].clone() for pool in pools]
    assert all(state.any() for state in before)
    sampler.add_request([1, 5, 9], max_new_tokens=6)
    sampler.step()
    sampler.step()
    sampler.add_request([2, 6], max_new_tokens=4)
    _drained(sampler)
    assert bound.parked[0] is parked
    for pool, state in zip(pools, before, strict=True):
        assert torch.equal(pool[parked.state], state)


def test_a_parked_sequence_gives_its_state_slot_to_a_new_one() -> None:
    paged, dense = _hybrid_models()
    sampler = _sampler(num_pages=40, max_num_seqs=2)
    sampler.bind(paged)
    for prompt in ([3, 1, 4], [1, 5, 9], [2, 6], [5, 3, 5], [8, 9]):
        sampler.add_request(prompt, max_new_tokens=3)
        (ended,) = _drained(sampler)
        assert ended.token_ids == _continuation(dense, prompt, 3)
        _assert_every_state_slot_kept_once(sampler)


def test_a_request_no_drop_makes_room_for_drops_no_parked_sequence() -> None:
    """One runs in 6 of 9 pages beside a parked one of 2; a request for 4 waits."""
    paged, dense = _hybrid_models()
    sampler = _sampler(num_pages=10)
    sampler.bind(paged)
    sampler.add_request([3, 1, 4], max_new_tokens=2)
    (first,) = _drained(sampler)
    long = [2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2]
    sampler.add_request(long, max_new_tokens=2)
    sampler.step()
    late = [8, 4, 6, 2, 6, 4, 3]
    sampler.add_request(late, max_new_tokens=1)
    sampler.step()
    assert sampler.num_waiting == 1
    bound = sampler._require_bound()
    assert [s.request_id for s in bound.parked] == [first.request_id]
    ended = {c.request_id: c.token_ids for c in _drained(sampler)}
    assert ended == {1: _continuation(dense, long, 2), 2: _continuation(dense, late, 1)}


def test_new_weights_reach_a_turn_whose_last_was_parked_or_running() -> None:
    """One conversation is parked when the weights load, one runs across the load:
    the next turn of each samples as the new weights do from its first token.
    """
    with host_agnostic_numerics():
        old, _ = _hybrid_models()
        new, new_dense = _hybrid_models(std=0.5)
        sampler = _sampler(num_pages=40)
        sampler.bind(old)
        sampler.add_request((3, 1, 4), max_new_tokens=3)
        (parked,) = _drained(sampler)
        sampler.add_request((1, 5, 9), max_new_tokens=5)
        sampler.step()
        sampler.step()
        sampler.load_weights(new.named_parameters())
        (across,) = _drained(sampler)
        assert not sampler._require_bound().parked
        for context in ([3, 1, 4, *parked.token_ids], [1, 5, 9, *across.token_ids]):
            before = sampler.num_tokens
            sampler.add_request(context, max_new_tokens=1)
            (turn,) = _drained(sampler)
            assert sampler.num_tokens - before == len(context)
            with torch.no_grad():
                logits = new_dense(torch.tensor([context]))[0, -1]
            torch.testing.assert_close(
                turn.log_probs,
                [float(logits.log_softmax(-1)[turn.token_ids[0]])],
            )
        _assert_every_state_slot_kept_once(sampler)


def test_a_step_that_fails_leaves_no_sequence_parked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paged, _ = _hybrid_models()
    sampler = _sampler(num_pages=40)
    _sample(sampler, paged)
    assert len(sampler._require_bound().parked) == 3
    with monkeypatch.context() as patched:
        patched.setattr(
            paged_transformer_sampler._Bound,
            "forward",
            Mock(side_effect=RuntimeError("The device faulted.")),
        )
        with pytest.raises(RuntimeError, match="faulted"):
            _sample(sampler, paged)
    bound = sampler._require_bound()
    assert not bound.parked
    assert bound.pages.free == 39
    _assert_every_state_slot_kept_once(sampler)


def test_a_model_without_state_slots_parks_no_sequence() -> None:
    paged, _ = _models()
    sampler = _sampler(num_pages=32)
    _sample(sampler, paged)
    bound = sampler._require_bound()
    assert not bound.parked
    assert bound.pages.free == sampler.num_pages_free == 31


def test_zeroing_state_slots_waits_for_no_step_the_device_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocking copy of the slots' indices to a GPU waits for all queued on it."""
    paged, _ = _hybrid_models()
    sampler = _sampler(num_pages=32)
    sampler.bind(paged)
    bound = sampler._require_bound()
    [state] = [c for c in bound.cache.values() if isinstance(c, PagedDeltaState)]
    state.conv.fill_(1)
    state.recurrent.fill_(1)
    moved: list[bool] = []
    to = torch.Tensor.to

    def recorded(
        self: Tensor,
        device: torch.device,
        *,
        non_blocking: bool = False,
    ) -> Tensor:
        moved.append(non_blocking)
        return to(self, device, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "to", recorded)
    bound.reset([3, 1])
    assert moved == [True]
    for slots in (state.conv, state.recurrent):
        assert [bool(slot.any()) for slot in slots] == [True, False, True, False, True]


def test_binding_writes_only_the_never_used_state_slot_0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warming and capturing run on slot 0, which no sequence is given."""
    paged, _ = _hybrid_models()
    cpu_cuda_graphs(monkeypatch)
    sampler = _sampler(num_pages=32, graph_batch_sizes=[1, 2])
    sampler.bind(paged)
    bound = sampler._require_bound()
    states = [c for c in bound.cache.values() if isinstance(c, PagedDeltaState)]
    assert states
    for state in states:
        # A slot for each of the 4 sequences at once, and slot 0.
        assert state.conv.shape[0] == state.recurrent.shape[0] == 4 + 1
        assert state.recurrent[0].any()
        assert not state.conv[1:].any()
        assert not state.recurrent[1:].any()
    assert 0 not in bound.states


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
        *,
        in_flight: bool,
    ) -> None:
        before = len(running)
        land(self, bound, pending, running, in_flight=in_flight)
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
        *,
        in_flight: bool,
    ) -> None:
        events.append("land")
        land(self, bound, pending, running, in_flight=in_flight)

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
    bound = sampler._require_bound()
    assert bound.pages.free == sampler.num_pages - 1
    assert len(bound.states) == sampler.config.max_num_seqs
    budgets = (6, 6, 6)
    assert _sample(sampler, paged, budgets) == _generate(dense, budgets)


def test_a_model_that_fails_to_bind_leaves_the_last_one_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pool sized for one model never stays beside another's, nor outlives a failure."""
    kib = 1 << 10
    roomy = {torch.device("cpu"): CudaMemory(free=16 * kib, total=16 * kib, peak=kib)}
    cpu_cuda_memory(monkeypatch, roomy)
    first, _ = _models(0)
    second, _ = _models(1)
    sampler = _sampler(num_pages=-1, memory_fraction=0.5)
    want = _sample(sampler, first)
    pages = sampler.num_pages
    held: list[object] = []
    fitting = PagedTransformerSampler._fitting

    def recorded(
        self: PagedTransformerSampler,
        bound: paged_transformer_sampler._Bound,
    ) -> tuple[int, int]:
        held.append(self._bound)
        return fitting(self, bound)

    monkeypatch.setattr(PagedTransformerSampler, "_fitting", recorded)
    cpu_cuda_memory(
        monkeypatch,
        {torch.device("cpu"): CudaMemory(free=kib, total=16 * kib, peak=kib)},
    )
    with pytest.raises(ValueError, match="No sequence fits"):
        _sample(sampler, second)
    assert held == [None]
    cpu_cuda_memory(monkeypatch, roomy)
    assert _sample(sampler, first) == want
    assert sampler.num_pages == pages


def test_a_prompt_admitted_later_in_a_call_reuses_an_earlier_one_s_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One sequence at a time: the second shares the first's two full pages."""
    paged, dense = _models()
    sampler = _sampler(num_pages=32, max_num_seqs=1)
    sampler.bind(paged)
    queries = _queries(monkeypatch)
    prompts = ((3, 1, 4, 1, 5), (3, 1, 4, 1, 9, 2))
    outputs = sampler(paged, [torch.tensor(p) for p in prompts], max_new_tokens=2)
    for prompt, output in zip(prompts, outputs, strict=True):
        want = generate(
            dense,
            torch.tensor([prompt]),
            max_new_tokens=2,
            temperature=0.0,
            max_seq_len=16,
        )[0, len(prompt) :]
        assert torch.equal(output, want)
    # The first prefills 5 tokens; the second only those past its 4 cached ones.
    assert [query[0] for query in queries if query[0] > 1] == [5, 6 - 4]


def test_continuations_return_on_the_host_whatever_the_default_device() -> None:
    paged, _ = _models()
    want = _sample(_sampler(num_pages=32), paged)
    sampler = _sampler(num_pages=32)
    prompts = [torch.tensor(prompt) for prompt in PROMPTS]
    torch.set_default_device("meta")
    try:
        outputs = sampler(paged, prompts, max_new_tokens=MAX_NEW)
    finally:
        torch.set_default_device(None)
    assert {output.device.type for output in outputs} == {"cpu"}
    assert [output.tolist() for output in outputs] == want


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
    sampler.bind(paged)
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


def test_a_step_that_finds_the_pool_dry_retires_what_its_landing_ends() -> None:
    """Five pages run dry right after the prefill, so the next step lands it before
    launching anything; the request with one token to draw ends there.
    """
    paged, dense = _models()
    budgets = (2, 1, 3)
    assert _sample(_sampler(num_pages=5), paged, budgets) == _generate(dense, budgets)


@pytest.mark.gpu_torch_cuda
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
# fla's NSA module warns and falls back to its own kernels when flash_attn is absent.
@pytest.mark.filterwarnings("ignore:Flash Attention is not installed:ImportWarning")
@pytest.mark.parametrize(
    "hybrid",
    [False, pytest.param(True, marks=pytest.mark.gpu_triton)],
)
def test_no_step_waits_on_the_device_but_to_read_the_last_step_s_tokens(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hybrid: bool,
) -> None:
    """Each step queues the next before it reads the last, so a host sync anywhere
    else idles the device. Six prompts through four sequences and seven pages:
    admissions, prompts past one step's tokens, prefills beside decodes, graphed
    decodes, sequences ending, evictions and a pool run dry. Torch's sync debug mode raises at any wait
    but the landing's: building a gather index from a list waited ~70 ms behind a
    queued step (RTX 5090), and so did fla, reading each delta layer's row bounds.
    """
    paged = (_hybrid_models() if hybrid else _models())[0]
    paged.cuda()
    sampler = _sampler(num_pages=7, graph_batch_sizes=[1, 2, 4])
    sampler.bind(paged)
    ready = paged_transformer_sampler._ready

    def allowed(device: torch.device) -> _AllowedWait:
        return _AllowedWait(ready(device))

    monkeypatch.setattr(paged_transformer_sampler, "_ready", allowed)
    prompts = (*PROMPTS, (2, 7), (4, 4, 1), (1, 2))
    budgets = (6, 2, 6, 3, 6, 4)
    torch.cuda.set_sync_debug_mode("error")
    try:
        outputs = sampler(
            paged,
            [torch.tensor(prompt) for prompt in prompts],
            max_new_tokens=budgets,
        )
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert [len(output) for output in outputs] == list(budgets)
    assert sampler.num_preemptions > 0


def test_each_step_tells_the_kernel_how_many_rows_lead_with_one_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fifth sequence prefills beside three decodes: the kernel hears that three
    rows lead with one query each; a decode step's every row, a prompt's none.
    """
    paged, _ = _models()
    attended = _PagedAttention.installed(monkeypatch)
    prompts = (*PROMPTS, (2, 7), (4, 4, 1))
    _sampler(num_pages=32)(
        paged,
        [torch.tensor(prompt) for prompt in prompts],
        max_new_tokens=(2, 6, 6, 6, 6),
    )
    assert ([1, 1, 1, 3], 3) in attended.rows
    assert ([3, 5, 2, 2], 0) in attended.rows
    assert ([1, 1, 1, 1], 4) in attended.rows
    for queries, decode_rows in attended.rows:
        leading = next((i for i, n in enumerate(queries) if n != 1), len(queries))
        assert decode_rows == leading


def test_each_step_hands_a_delta_layer_its_prompts_bounds_and_chunks() -> None:
    """The third prompt prefills beside two decodes; a decode step has no prompts."""
    paged, _ = _hybrid_models()
    hook = Mock(return_value=None)
    layer = next(m for m in paged.modules() if isinstance(m, GatedDeltaNet))
    layer.register_forward_pre_hook(hook, with_kwargs=True)
    sampler = _sampler(num_pages=32)
    sampler.bind(paged)
    hook.reset_mock()
    for prompt in ([3, 1, 4], [1, 5]):
        sampler.add_request(prompt, max_new_tokens=6)
    sampler.step()
    sampler.add_request([2, 6], max_new_tokens=6)
    _drained(sampler)
    seen: set[tuple[int, int]] = set()
    for call in hook.call_args_list:
        # A hook is called with the module, its arguments and its messages.
        messages = cast(dict[str, object], call.args[2])
        decode_rows = cast(int, messages["decode_rows"])
        bounds, chunks = cast(tuple[Tensor, Tensor], messages["prompts"])
        cu_seqlens = cast(Tensor, messages["cu_seqlens"])
        assert torch.equal(bounds, cu_seqlens[decode_rows:] - decode_rows)
        prompts = len(bounds) - 1
        assert chunks.tolist() == [[row, 0] for row in range(prompts)]
        seen.add((decode_rows, prompts))
    assert {(0, 2), (2, 1), (3, 0)} <= seen


def test_a_prefill_beside_decodes_spends_only_the_tokens_they_leave(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three 2-token prompts leave a 14-token one 10 tokens of the 16-token step; the
    next step, three decodes beside it, its other 4.
    """
    paged, _ = _models()
    sampler = _sampler(num_pages=32)
    sampler.bind(paged)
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


def test_a_cuda_device_is_current_for_each_call_s_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The current device is each thread's own; a call from another thread sets it."""
    entered: list[torch.device] = []

    def current(device: torch.device) -> contextlib.nullcontext[None]:
        entered.append(device)
        return contextlib.nullcontext()

    monkeypatch.setattr(torch.cuda, "device", current)
    with paged_transformer_sampler._on(torch.device("cuda", 1)):
        assert not torch.is_grad_enabled()
    with paged_transformer_sampler._on(torch.device("cpu")):
        pass
    # -1 leaves the current device as it is.
    assert entered == [torch.device("cuda", 1), -1]


def test_a_step_lays_out_each_row_s_pages_padded_with_page_0() -> None:
    layout = partial(_step, page_size=2, width=4, device=torch.device("cpu"))
    step = layout(
        [[1] * 3, [2] * 8, [3]],
        [[5, 6], [7, 8, 9, 10], [11]],
        [2, 7, 0],
        [1, 2, 3],
    )
    assert step.page_table.dtype == torch.int32
    assert step.page_table.tolist() == [[5, 6, 0, 0], [7, 8, 9, 10], [11, 0, 0, 0]]
    # Five pages do not fit a row four wide, first or last; none spills into the next.
    with pytest.raises(ValueError, match="negative count"):
        layout([[1] * 9, [2] * 3], [[1, 2, 3, 4, 5], [6, 7]], [8, 2], [1, 2])
    with pytest.raises(ValueError, match="negative count"):
        layout([[2] * 3, [1] * 9], [[6, 7], [1, 2, 3, 4, 5]], [2, 8], [1, 2])


def test_a_step_packs_its_tensors_in_one_transfer_only_when_shared() -> None:
    """The first row's drawn token is still in flight; a placeholder 0 holds its place."""
    layout = partial(
        _step,
        [[4, 5], [6, 7, 8]],
        [[2, 1], [3, 9]],
        [1, 2],
        [3, 5],
        page_size=2,
        width=3,
        device=torch.device("cpu"),
        pending=1,
    )
    apart, shared = layout(), layout(shared=True)
    for step in (apart, shared):
        assert step.tokens.tolist() == [5, 0, 8]
        assert step.slot_mapping.tolist() == [2 * 2 + 1, 1 * 2 + 0, 9 * 2 + 0]
    assert _storage(apart.tokens) != _storage(apart.positions)
    assert _storage(shared.tokens) == _storage(shared.positions)
    assert _storage(shared.cu_seqlens) == _storage(shared.page_table)


def test_a_step_refuses_starts_or_pages_that_do_not_match_its_rows() -> None:
    layout = partial(_step, page_size=2, width=3, device=torch.device("cpu"))
    rows = [[4, 5], [6, 7, 8]]
    with pytest.raises(ValueError, match="argument 2 is longer than argument 1"):
        layout(rows, [[2], [3, 9]], [1], [1, 2])
    with pytest.raises(ValueError, match="argument 2 is longer than argument 1"):
        layout(rows, [[2]], [1, 2], [1, 2])


def test_packed_stages_in_pinned_memory_for_a_gpu_and_copies_without_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staged: list[bool | None] = []
    moved: list[tuple[torch.device, bool]] = []
    empty = torch.empty

    def pinned(
        size: int,
        *,
        dtype: torch.dtype,
        device: str,
        pin_memory: bool | None = None,
    ) -> Tensor:
        staged.append(pin_memory)
        return empty(size, dtype=dtype, device=device)

    def to(self: Tensor, device: torch.device, *, non_blocking: bool = False) -> Tensor:
        moved.append((device, non_blocking))
        return self

    monkeypatch.setattr(torch, "empty", pinned)
    monkeypatch.setattr(torch.Tensor, "to", to)
    gpu, cpu = torch.device("cuda", 1), torch.device("cpu")
    views = paged_transformer_sampler._packed(
        [[-1, 2], [3]],
        dtype=torch.long,
        device=gpu,
    )
    assert [view.tolist() for view in views] == [[-1, 2], [3]]
    paged_transformer_sampler._packed([[4]], dtype=torch.int32, device=cpu)
    assert staged == [True, False]
    assert moved == [(gpu, True), (cpu, True)]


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


def test_default_graphs_pad_few_rows_and_hold_every_sequence() -> None:
    """At most 7 rows of padding to 256 sequences and 15 past them, up to all 1,024."""
    config = PagedTransformerSampler.Config()
    sizes = config.graph_batch_sizes
    assert sizes == sorted(set(sizes))
    for rows in range(1, config.max_num_seqs + 1):
        padding = min(size for size in sizes if size >= rows) - rows
        assert padding < min(8 if rows <= 256 else 16, rows + 1)
    assert sizes[-1] == config.max_num_seqs == 1_024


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
    sampler.bind(paged)
    assert steps == [(2, 18), (1, 9), *decodes, (4, 3 + 9)]


def test_capturing_writes_only_the_never_used_page_0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The graphs' buffers follow the model, not torch's default device."""
    paged, _ = _models()
    cpu_cuda_graphs(monkeypatch)
    sampler = _sampler(num_pages=32, graph_batch_sizes=[1, 2])
    with torch.device("meta"):
        sampler.bind(paged)
    bound = sampler._require_bound()
    assert bound.graphs is not None
    assert bound.graphs.buffers.tokens.device.type == "cpu"
    for cache in bound.cache.values():
        assert isinstance(cache, PagedKVCache)
        assert cache.k[0].any()
        assert not cache.k[1:].any()
        assert not cache.v[1:].any()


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


def test_a_compiler_takes_the_blocks_whole_forward_for_every_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A warm-up, a graph's capture and a request's step each run what it returns, at
    limits no run meets, which leave torch's own alone.
    """
    paged, dense = _models()
    cpu_cuda_graphs(monkeypatch)
    forward = paged_transformer_sampler._Bound.forward
    ran: list[_Step] = []
    compiled: list[_Step] = []
    limits: list[tuple[int, int, bool]] = []

    def counted(bound: paged_transformer_sampler._Bound, step: _Step) -> Tensor:
        ran.append(step)
        return forward(bound, step)

    def compiler[FunctionT: Callable[..., object]](function: FunctionT, /) -> FunctionT:
        def called(bound: object, step: _Step) -> object:
            compiled.append(step)
            limits.append(_limits())
            return function(bound, step)

        return cast(FunctionT, called)

    monkeypatch.setattr(paged_transformer_sampler._Bound, "forward", counted)
    before = _limits()
    sampler = _sampler(num_pages=32, graph_batch_sizes=[1, 2], compiler=compiler)
    assert _sample(sampler, paged) == _generate(dense)
    assert len(ran) > 0
    assert list(map(id, compiled)) == list(map(id, ran))
    assert set(limits) == {(256, 4_096, True)}
    assert _limits() == before


@pytest.mark.compute_torch_compile
def test_a_whole_compiled_forward_samples_what_the_model_does() -> None:
    torch.compiler.reset()
    paged, dense = _models()
    whole = cast(Compiler, partial(torch.compile, backend="eager"))
    sampler = _sampler(num_pages=32, compiler=whole)
    assert _sample(sampler, paged) == _generate(dense)
    assert counters["stats"]["unique_graphs"] > 0
    assert not counters["graph_break"]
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
    draw = Mock(return_value=(drawn, torch.tensor([-0.5, -1.0])))
    monkeypatch.setattr(paged_transformer_sampler, "gumbel_max_log_prob", draw)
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
    draw = Mock(return_value=(drawn, torch.tensor([-0.5, -1.0])))
    monkeypatch.setattr(paged_transformer_sampler, "gumbel_max_log_prob", draw)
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
    """Pages fill ``memory_fraction`` of the device, less what the warmup peaked at.

    The allocator keeps the warmup's freed blocks reserved, so the device's used
    memory already holds its peak; charging the peak on top counted it twice and left
    1.8 GiB of an H200 unused (Qwen3-30B-A3B, job 61075).
    """
    kib = 1 << 10
    cpu_cuda_memory(
        monkeypatch,
        {
            torch.device("cpu"): CudaMemory(
                free=12 * kib,
                total=16 * kib,
                peak=3 * kib // 2,
                reserved=3 * kib // 2,
            ),
        },
    )
    paged, dense = _models()
    sampler = _sampler(num_pages=-1, memory_fraction=0.5)
    assert _sample(sampler, paged) == _generate(dense)
    # 8 KiB allowed; 4 KiB in use, of which 1.5 KiB is torch's reserve, so 2.5 KiB is
    # outside torch; the warmup peaked at 1.5 KiB: 4 KiB for pages, each
    # 2 layers x keys and values x 2 tokens x 2 heads x 4 channels x 4 bytes.
    assert sampler.num_pages == (8 * kib - 5 * kib // 2 - 3 * kib // 2) // (
        2 * 2 * 2 * 2 * 4 * 4
    )
    # A model without state slots keeps every sequence the config allows.
    assert sampler.max_num_seqs == sampler.config.max_num_seqs == 4


# A slot is 16 convolved channels x 3 inputs and a 2 x 4 x 4 state, at 4 bytes: 320. A
# page is keys and values x 2 tokens x 1 head x 8 channels, at 4 bytes: 128. Slot 0 and
# page 0 are no one's.
@pytest.mark.parametrize(
    ("room", "max_model_len", "seqs", "pages"),
    [
        # Eight pages a sequence are 1,024 bytes, so it reserves only its slot's 320.
        (320 + 128 + 3 * 640 + 639, 16, 3, 13),
        # Two pages are 256, less than its slot: it reserves them.
        (320 + 128 + 3 * 576 + 575, 4, 3, 11),
        # Room for every sequence the config allows, and the rest is pages.
        (8_192, 16, 4, 51),
        # Exactly one sequence fits: its slot and 320 bytes of its pages.
        (320 + 128 + 640, 16, 1, 3),
    ],
)
def test_state_slots_and_pages_split_the_memory_the_pool_is_allowed(
    monkeypatch: pytest.MonkeyPatch,
    room: int,
    max_model_len: int,
    seqs: int,
    pages: int,
) -> None:
    """Slots for all of ``max_num_seqs`` alone overfilled an H200 (Qwen3.8-27B, 1,024
    sequences).
    """
    _allow(monkeypatch, room)
    paged, _ = _hybrid_models()
    sampler = _sampler(num_pages=-1, memory_fraction=0.5, max_model_len=max_model_len)
    sampler.bind(paged)
    assert (sampler.max_num_seqs, sampler.num_pages) == (seqs, pages)
    assert (seqs + 1) * 320 + pages * 128 <= room < (seqs + 1) * 320 + (pages + 1) * 128
    bound = sampler._require_bound()
    [state] = [c for c in bound.cache.values() if isinstance(c, PagedDeltaState)]
    assert len(state.conv) == len(state.recurrent) == seqs + 1
    assert sorted(bound.states) == list(range(1, seqs + 1))
    assert [len(host) for pair in bound.readback for host in pair] == [seqs] * 4


def test_sequences_past_the_sized_limit_wait_for_a_state_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two slots and 9 pages for three sequences that grow to 8 pages each: one waits,
    and those that outgrow the pages are evicted and recomputed whole.
    """
    _allow(monkeypatch, 320 * 3 + 128 * 10)
    paged, dense = _hybrid_models()
    cpu_cuda_graphs(monkeypatch)
    sampler = _sampler(
        num_pages=-1,
        memory_fraction=0.5,
        graph_batch_sizes=[1, 2, 4],
        max_num_seqs=4,
    )
    sampler.bind(paged)
    queries = _queries(monkeypatch)
    budgets = (13, 11, 14)
    assert _sample(sampler, paged, budgets) == _generate(dense, budgets)
    assert (sampler.max_num_seqs, sampler.num_pages) == (2, 10)
    bound = sampler._require_bound()
    assert bound.graphs is not None
    assert sorted(bound.graphs.captured) == [1, 2]
    assert max(len(rows) for rows in queries) == 2
    assert sampler.num_preemptions > 0
    _assert_every_state_slot_kept_once(sampler)


@pytest.mark.parametrize("hybrid", [False, True])
def test_a_device_with_no_room_for_a_sequence_is_refused_by_name(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hybrid: bool,
) -> None:
    _allow(monkeypatch, 0)
    paged, _ = _hybrid_models() if hybrid else _models()
    with pytest.raises(ValueError, match="max_num_batched_tokens=16"):
        _sampler(num_pages=-1, memory_fraction=0.5).bind(paged)


@pytest.mark.parametrize(("meta_free_kib", "fitting"), [(12, 31), (8, -1)])
def test_pages_fit_the_device_with_the_least_room_for_its_own_layers(
    monkeypatch: pytest.MonkeyPatch,
    *,
    meta_free_kib: int,
    fitting: int,
) -> None:
    """Each device's memory holds only its own layers' pages, counted floored.

    A page is 64 bytes on the host's one layer and 128 on meta's two. The host's
    8 KiB less 1 KiB of peak fits 112; meta's room fits 31 pages, or none once its
    use already passes the fraction, which is refused.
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
    )
    sampler = _sampler(num_pages=-1, memory_fraction=0.5)
    if fitting < 0:
        with pytest.raises(ValueError, match="No sequence fits"):
            sampler._fitting(bound)
    else:
        assert sampler._fitting(bound) == (fitting, sampler.config.max_num_seqs)
    assert devices.reset == [torch.device("cpu"), torch.device("meta")]
    hidden.assert_called_once()


def test_two_pages_are_the_fewest_a_pool_is_bound_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Page 0 is padding's, so two pages are one for a sequence."""
    # A page: 2 layers x keys and values x 2 tokens x 2 heads x 4 channels x 4 bytes.
    _allow(monkeypatch, 2 * (2 * 2 * 2 * 2 * 4 * 4))
    paged, _ = _models()
    sampler = _sampler(num_pages=-1, memory_fraction=0.5)
    sampler.bind(paged)
    assert sampler.num_pages == 2


def test_slots_fit_a_device_that_holds_state_but_no_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The host's two delta layers sum to one slot; meta's one layer holds the pages.

    The host's room is 11 slots: one is padding's, and its sequences need no pages
    there, so 10 fit. Meta's 8 KiB less 64 bytes of peak holds the pages.
    """
    kib = 1 << 10
    # A slot: per layer, 5 channels x 2 inputs and a 2 x 3 x 4 state, at 4 bytes.
    slot = 2 * (5 * 2 + 2 * 3 * 4) * 4
    cpu_cuda_memory(
        monkeypatch,
        {
            torch.device("cpu"): CudaMemory(
                free=16 * kib,
                total=16 * kib,
                peak=8 * kib - 11 * slot,
            ),
            torch.device("meta"): CudaMemory(free=16 * kib, total=16 * kib, peak=64),
        },
    )
    hidden = Mock(return_value=torch.zeros(2, 3))
    monkeypatch.setattr(paged_transformer_sampler._Bound, "forward", hidden)
    # One slot and one page per layer: _fitting reads only the first one's size.
    keys = torch.zeros(1, 2, 3, 4, device="meta")
    states = [
        PagedDeltaState(conv=torch.zeros(1, 5, 2), recurrent=torch.zeros(1, 2, 3, 4))
        for _ in range(2)
    ]
    bound = paged_transformer_sampler._Bound(
        model=cast("SampledTransformer", _Head()),
        proj_in=Linear.Config(1, 1).make(),
        cache={
            ((0, 3),): states[0],
            ((1, 3),): states[1],
            ((2, 3),): PagedKVCache(k=keys, v=keys),
        },
        stages=[],
        device=torch.device("cpu"),
    )
    sampler = _sampler(num_pages=-1, memory_fraction=0.5, max_num_seqs=16)
    # A page: keys and values x 2 tokens x 3 heads x 4 channels x 4 bytes.
    assert sampler._fitting(bound) == ((8 * kib - 64) // (2 * 2 * 3 * 4 * 4), 10)


def test_the_pool_is_sized_beside_a_probe_of_only_the_pages_the_warmup_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The warmup's peak counts the probe pool too, so it holds padding's page and the
    one every prompt of the warmup writes, no more.
    """
    _allow(monkeypatch, 1 << 13)
    paged, _ = _models()
    sampler = _sampler(num_pages=-1, memory_fraction=0.5)
    pools = Mock(side_effect=sampler._pools)
    monkeypatch.setattr(sampler, "_pools", pools)
    sampler.bind(paged)
    sizes = [call.kwargs["num_pages"] for call in pools.call_args_list]
    assert sizes == [2, sampler.num_pages]


def test_a_model_keeping_no_keys_fits_every_sequence_at_its_longest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delta layers keep state slots and no pages, so no page costs memory."""
    _allow(monkeypatch, 1 << 13)
    hidden = Mock(return_value=torch.zeros(2, 3))
    monkeypatch.setattr(paged_transformer_sampler._Bound, "forward", hidden)
    # One slot: _fitting reads only the first one's size.
    state = PagedDeltaState(
        conv=torch.zeros(1, 5, 2),
        recurrent=torch.zeros(1, 2, 3, 4),
    )
    bound = paged_transformer_sampler._Bound(
        model=cast("SampledTransformer", _Head()),
        proj_in=Linear.Config(1, 1).make(),
        cache={((0, 3),): state},
        stages=[],
        device=torch.device("cpu"),
    )
    # The never-used first page, then 4 sequences of 16 tokens on pages of 2.
    sampler = _sampler(num_pages=-1, memory_fraction=0.5)
    assert sampler._fitting(bound) == (1 + 4 * 16 // 2, 4)


@pytest.mark.parametrize("num_pages", [0, 1, -2])
def test_a_page_count_is_minus_one_or_room_for_a_sequence(num_pages: int) -> None:
    """Page 0 is padding's, so a set count needs at least one more."""
    with pytest.raises(ValueError, match="num_pages"):
        _sampler(num_pages=num_pages)


@pytest.mark.parametrize(("device", "pinned"), [("cuda", True), ("cpu", False)])
def test_tokens_are_read_back_into_buffers_pinned_only_for_a_gpu(
    monkeypatch: pytest.MonkeyPatch,
    *,
    device: str,
    pinned: bool,
) -> None:
    """A copy to a page-locked buffer overlaps the next step."""
    empty = Mock(return_value=torch.zeros(4))
    monkeypatch.setattr(torch, "empty", empty)
    paged_transformer_sampler._readback(4, device=torch.device(device))
    assert [call.kwargs["pin_memory"] for call in empty.call_args_list] == [pinned] * 2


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
        _sampler(num_pages=-1).bind(paged)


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
        ("max_num_seqs", 0, "max_num_seqs"),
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


@pytest.mark.parametrize(
    ("prompt", "budget", "message"),
    [
        ([1], 0, "max_new_tokens must be positive; got 0"),
        ([1], -1, "max_new_tokens must be positive; got -1"),
        ([], 1, "empty prompt"),
    ],
)
def test_a_request_with_nothing_to_draw_or_to_draw_from_is_refused(
    prompt: list[int],
    budget: int,
    message: str,
) -> None:
    """A budget of 0 is never exactly spent, so it would run until a stop token; an
    empty prompt has no last token, and would draw from another request's.
    """
    paged, _ = _models()
    sampler = _sampler(num_pages=32)
    sampler.bind(paged)
    with pytest.raises(ValueError, match=message):
        sampler.add_request(prompt, max_new_tokens=budget)
    assert not sampler.unfinished


@pytest.mark.parametrize("hybrid", [False, True])
def test_weights_changed_in_place_are_sampled_once_the_sampler_is_told(
    *,
    hybrid: bool,
) -> None:
    """Pages and states outlive a call; loading nothing drops them."""
    paged, _ = _hybrid_models() if hybrid else _models()
    prompts = [torch.tensor([3, 1, 4, 1, 5, 9, 2])]
    sampler = _sampler(num_pages=32)
    before = sampler(paged, prompts, max_new_tokens=4)
    with torch.no_grad():
        for parameter in paged.parameters():
            parameter.copy_(parameter.roll(1, dims=0))
    sampler.load_weights([])
    after = sampler(paged, prompts, max_new_tokens=4)
    fresh = _sampler(num_pages=32)(paged, prompts, max_new_tokens=4)
    assert [t.tolist() for t in after] == [t.tolist() for t in fresh]
    assert [t.tolist() for t in after] != [t.tolist() for t in before]


def test_one_sequence_at_a_time_generates_each_prompt_in_turn() -> None:
    """As sagent serves a reply: a pool of one sequence."""
    paged, dense = _models()
    assert _sample(_sampler(num_pages=32, max_num_seqs=1), paged) == _generate(dense)


def test_the_least_config_that_can_run_builds() -> None:
    """Two pages, one besides padding's, and a step of one token a sequence."""
    config = PagedTransformerSampler.Config()
    config.num_pages = 2
    config.max_num_seqs = config.max_num_batched_tokens = 4
    assert config.make().num_pages == 2


def test_a_model_whose_embedding_has_no_weights_is_refused() -> None:
    model = Mock(proj_in=nn.Identity())
    with pytest.raises(TypeError, match="proj_in with embedding weights"):
        _sampler(num_pages=4).bind(cast("SampledTransformer", model))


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
    sampler.bind(paged)
    bound = sampler._require_bound()
    bound.pages = PagePool(free + 1, page_size=2)
    waiting = deque(
        _Sequence(request_id=0, tokens=[0] * length, prompt_length=length, budget=1)
        for length in lengths
    )
    active = [
        _Sequence(request_id=0, tokens=[0], prompt_length=1, budget=1)
        for _ in range(running)
    ]
    batch = sampler._admit(bound, waiting, active, budget=16)
    assert [(len(sequence.tokens), end) for sequence, end in batch] == admitted
    pages = [-(-length // 2) for length, _ in admitted]
    assert [len(sequence.pages) for sequence, _ in batch] == pages
    assert bound.pages.free == free - sum(pages)


def test_a_prefill_spends_its_token_budget_only_on_tokens_it_computes() -> None:
    """10 tokens, 8 of them cached, cost 2 of the 16: a 14-token prompt still fits."""
    paged, _ = _models()
    sampler = _sampler(num_pages=20)
    sampler.bind(paged)
    bound = sampler._require_bound()
    bound.pages = PagePool(20, page_size=2)
    cached = list(range(10))
    held = bound.pages.admit(cached)
    assert held is not None
    bound.pages.seal(held[0], cached, sealed=0, computed=10)
    bound.pages.release(held[0])
    waiting = deque(
        _Sequence(
            request_id=0,
            tokens=list(tokens),
            prompt_length=len(tokens),
            budget=1,
        )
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


def test_an_empty_continuation_still_holds_token_ids() -> None:
    """``torch.tensor([])`` is a float, which turns the ids it is joined to into floats."""
    paged, _ = _models()
    [output] = _sampler(num_pages=32)(
        paged,
        [torch.tensor([3, 1])],
        max_new_tokens=2,
        stop=lambda: True,
    )
    assert (output.dtype, output.shape) == (torch.long, (0,))


def test_a_request_longer_than_the_model_length_is_refused() -> None:
    paged, _ = _models()
    sampler = _sampler(num_pages=32)
    with pytest.raises(ValueError, match="max_model_len"):
        sampler(paged, [torch.arange(10)], max_new_tokens=7)


def test_requests_added_between_steps_end_as_a_batch_of_them_would() -> None:
    """The third request joins after two steps; each ends with its tokens, and every
    log-probability is the model's tempered log-softmax at the drawn token.
    """
    paged, dense = _models()
    sampler = _sampler(num_pages=32, temperature=0.5)
    sampler.bind(paged)
    ids = [
        sampler.add_request(p, max_new_tokens=n)
        for p, n in zip(PROMPTS[:2], MAX_NEW[:2], strict=True)
    ]
    ended = sampler.step() + sampler.step()
    ids.append(sampler.add_request(PROMPTS[2], max_new_tokens=MAX_NEW[2]))
    while sampler.unfinished:
        ended += sampler.step()
    assert sorted(c.request_id for c in ended) == ids == [0, 1, 2]
    for completion in ended:
        prompt = PROMPTS[completion.request_id]
        assert len(completion.token_ids) == MAX_NEW[completion.request_id]
        assert completion.finish_reason == "length"
        with torch.no_grad():
            logits = dense(torch.tensor([[*prompt, *completion.token_ids]]))[0]
        expected = (logits[len(prompt) - 1 : -1] / 0.5).log_softmax(-1)
        rows = torch.arange(len(completion.token_ids))
        torch.testing.assert_close(
            torch.tensor(completion.log_probs),
            expected[rows, completion.token_ids],
        )


def test_a_greedy_draw_scores_the_untempered_softmax_and_a_stop_ends_with_stop() -> (
    None
):
    paged, dense = _models()
    first = _generate(dense)[0][0]
    sampler = _sampler(num_pages=32, eos_tokens=[first])
    sampler.bind(paged)
    sampler.add_request(PROMPTS[0], max_new_tokens=MAX_NEW[0])
    (completion,) = _drained(sampler)
    assert (completion.token_ids, completion.finish_reason) == ([first], "stop")
    with torch.no_grad():
        logits = dense(torch.tensor([PROMPTS[0]]))[0, -1]
    torch.testing.assert_close(
        completion.log_probs,
        [float(logits.log_softmax(-1)[first])],
    )


def test_steps_count_their_sequences_and_tokens() -> None:
    """Three prompts of 10 tokens prefill in one step, then decode; the last of each
    sequence's tokens is drawn by a step whose result a later step lands.
    """
    paged, _ = _models()
    sampler = _sampler(num_pages=32)
    _sample(sampler, paged)
    assert sampler.num_tokens == sum(map(len, PROMPTS)) + sum(MAX_NEW) - len(PROMPTS)
    assert sampler.num_sequences == sum(MAX_NEW)
    assert sampler.num_steps == max(MAX_NEW)


def test_the_free_pages_and_the_queue_are_counted_as_requests_run_and_end() -> None:
    """Two 3-token prompts take two 2-token pages each; pages run short, so one is
    evicted and waits. A page holding only keys a later prompt may reuse counts as
    free, as vLLM's KV-cache usage counts its cached, unreferenced blocks.
    """
    paged, _ = _models()
    sampler = _sampler(num_pages=9)
    with pytest.raises(RuntimeError, match="No model is bound"):
        _ = sampler.num_pages_free
    sampler.bind(paged)
    assert (sampler.num_pages_free, sampler.num_waiting) == (9 - 1, 0)
    sampler.add_request((3, 1, 4), max_new_tokens=7)
    sampler.add_request((2, 7, 1), max_new_tokens=7)
    assert (sampler.num_pages_free, sampler.num_waiting) == (9 - 1, 2)
    sampler.step()
    assert (sampler.num_pages_free, sampler.num_waiting) == (9 - 1 - 2 * 2, 0)
    waiting: list[int] = []
    while sampler.unfinished:
        sampler.step()
        waiting.append(sampler.num_waiting)
    assert sampler.num_preemptions > 0
    assert max(waiting) == 1
    assert (sampler.num_pages_free, sampler.num_waiting) == (9 - 1, 0)


def test_new_weights_reach_later_requests_and_no_page_the_old_ones_computed() -> None:
    """A request runs across a load, its prompt's keys from the old weights. Later, a
    second request seals its first page afresh, and a third continues the first's
    whole context, as a team's next turn does: its log-probabilities must be the new
    weights', finding no page the first sealed after the load. Greedy tokens alone
    cannot tell: this model's settle into one cycle under either weights.
    """
    old, _ = _models()
    new, new_dense = _models(seed=1)
    sampler = _sampler(num_pages=32)
    sampler.bind(old)
    first = sampler.add_request((3, 1, 4), max_new_tokens=6)
    # The second step lands the prefill, which seals the first page.
    sampler.step()
    sampler.step()
    sampler.load_weights(new.named_parameters())
    ended = {c.request_id: c for c in _drained(sampler)}
    assert len(ended[first].token_ids) == 6
    sampler.add_request((3, 1, 5), max_new_tokens=1)
    _drained(sampler)
    context = (3, 1, 4, *ended[first].token_ids[:4])
    sampler.add_request(context, max_new_tokens=4)
    (turn,) = _drained(sampler)
    with torch.no_grad():
        logits = new_dense(torch.tensor([[*context, *turn.token_ids]]))[0]
    expected = logits[len(context) - 1 : -1].log_softmax(-1)
    rows = torch.arange(len(turn.token_ids))
    torch.testing.assert_close(
        torch.tensor(turn.log_probs),
        expected[rows, turn.token_ids],
    )


def test_a_sequence_evicted_after_new_weights_is_computed_again_and_shared() -> None:
    """Two run across a load; pages run short, so the newer is evicted, admitted again
    and computed whole under the new weights. Its pages are then sealed: a later
    prompt of its whole context computes only what they do not hold, and samples
    as the new weights do.
    """
    old, _ = _models()
    new, new_dense = _models(seed=1)
    sampler = _sampler(num_pages=9)
    sampler.bind(old)
    sampler.add_request((3, 1, 4), max_new_tokens=7)
    newer = sampler.add_request((2, 7, 1), max_new_tokens=7)
    sampler.step()
    sampler.load_weights(new.named_parameters())
    ended = {c.request_id: c for c in _drained(sampler)}
    assert sampler.num_preemptions > 0
    context = (2, 7, 1, *ended[newer].token_ids)
    before = sampler.num_tokens
    sampler.add_request(context, max_new_tokens=2)
    (turn,) = _drained(sampler)
    # Its prefill computes what no reused page holds, its last token always; then
    # one decode. Without the pages, all ten tokens.
    reused = 2 * ((len(context) - 1) // 2)
    assert sampler.num_tokens - before == len(context) - reused + 1
    want = generate(
        new_dense,
        torch.tensor([context]),
        max_new_tokens=2,
        temperature=0.0,
    )
    assert turn.token_ids == want[0, len(context) :].tolist()


def test_load_weights_takes_any_subset_and_refuses_unknown_names_and_shapes() -> None:
    old, _ = _models()
    new, _ = _models(seed=1)
    sampler = _sampler(num_pages=32)
    sampler.bind(old)
    named = dict(new.named_parameters())
    sampler.load_weights(
        [("blocks.0.attn.proj_qkv.weight", named["blocks.0.attn.proj_qkv.weight"])],
    )
    loaded = dict(old.named_parameters())
    assert torch.equal(
        loaded["blocks.0.attn.proj_qkv.weight"],
        named["blocks.0.attn.proj_qkv.weight"],
    )
    assert not torch.equal(
        loaded["blocks.1.attn.proj_qkv.weight"],
        named["blocks.1.attn.proj_qkv.weight"],
    )
    with pytest.raises(ValueError, match=r"no parameter \['lm_head.weight'\]"):
        sampler.load_weights([("lm_head.weight", torch.zeros(1))])
    with pytest.raises(ValueError, match=r"misshapes \['proj_in.weight'\]"):
        sampler.load_weights([("proj_in.weight", torch.zeros(2, 3))])


def test_load_weights_joins_the_pieces_of_a_parameter_in_the_order_given() -> None:
    """A checkpoint stores a fused projection apart; its rows arrive as pieces."""
    old, _ = _models()
    new, _ = _models(seed=1)
    sampler = _sampler(num_pages=32)
    sampler.bind(old)
    name = "blocks.0.ffn.up_proj.weight"
    whole = dict(new.named_parameters())[name].detach()
    sampler.load_weights([(name, whole[:7]), (name, whole[7:])])
    loaded = dict(old.named_parameters())
    assert torch.equal(loaded[name], whole)
    for pieces in ([whole[:7]], [whole[:7], whole[:7]], [whole[:7], whole[7:, 1:]]):
        with pytest.raises(ValueError, match=rf"misshapes \['{name}'\]"):
            sampler.load_weights((name, piece) for piece in pieces)
    assert torch.equal(loaded[name], whole)


def test_load_weights_takes_a_parameter_without_axes() -> None:
    """It has no rows to split."""
    paged, _ = _models()
    paged.register_parameter("scale", torch.nn.Parameter(torch.zeros(())))
    sampler = _sampler(num_pages=32)
    sampler.bind(paged)
    sampler.load_weights([("scale", torch.tensor(2.0))])
    assert paged.get_parameter("scale").item() == 2.0


def test_a_step_from_another_thread_runs_without_gradients() -> None:
    """Gradient mode is each thread's own; an online caller steps from its own."""
    paged, _ = _models()
    sampler = _sampler(num_pages=32)
    sampler.bind(paged)
    sampler.add_request(PROMPTS[0], max_new_tokens=2)
    modes: list[bool] = []

    def record(*_: object) -> None:
        modes.append(torch.is_grad_enabled())

    hook = paged.blocks[0].register_forward_hook(record)
    with ThreadPoolExecutor(max_workers=1) as worker:
        while sampler.unfinished:
            worker.submit(sampler.step).result()
    hook.remove()
    assert modes
    assert not any(modes)


def test_another_model_is_refused_while_requests_run_and_then_starts_afresh() -> None:
    """Requests hold pages of the bound model's pool; another model has its own."""
    first, _ = _models()
    second, dense = _models(seed=1)
    sampler = _sampler(num_pages=32)
    sampler.bind(first)
    sampler.add_request(PROMPTS[0], max_new_tokens=4)
    sampler.step()
    with pytest.raises(RuntimeError, match="have not ended"):
        sampler.bind(second)
    _drained(sampler)
    assert _sample(sampler, second) == _generate(dense)


def test_a_call_refuses_while_requests_added_online_run() -> None:
    paged, _ = _models()
    sampler = _sampler(num_pages=32)
    sampler.bind(paged)
    sampler.add_request(PROMPTS[0], max_new_tokens=4)
    with pytest.raises(RuntimeError, match="have not ended"):
        _sample(sampler, paged)


def test_a_call_that_fails_leaves_the_next_one_a_clean_sampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step raises midway: the next call holds every page again and samples alone."""
    paged, dense = _models()
    sampler = _sampler(num_pages=32)
    sampler.bind(paged)
    free = sampler._require_bound().pages.free
    forward = paged_transformer_sampler._Bound.forward
    calls = itertools.count()

    def faulty(bound: paged_transformer_sampler._Bound, step: _Step) -> Tensor:
        if next(calls) == 2:
            raise RuntimeError("The device faulted.")
        return forward(bound, step)

    monkeypatch.setattr(paged_transformer_sampler._Bound, "forward", faulty)
    with pytest.raises(RuntimeError, match="faulted"):
        _sample(sampler, paged)
    assert sampler._require_bound().pages.free == free
    assert not sampler.unfinished
    assert _sample(sampler, paged) == _generate(dense)


@pytest.mark.parametrize(
    "compiled",
    [False, pytest.param(True, marks=pytest.mark.compute_torch_compile)],
)
def test_a_kernel_s_decode_reaches_a_graphed_step_and_a_compiled_one(
    monkeypatch: pytest.MonkeyPatch,
    *,
    compiled: bool,
) -> None:
    """Each step runs the decode the model's kernel holds, eager with decodes captured
    in graphs, or compiled. The stand-in graphs keep no generator a compiled step can
    save.
    """
    config = SdpaPaged.Config()
    config.decode.programs_per_processor = 32
    paged, dense = _models(
        kernel=config,
        compiler=cast(Compiler, partial(torch.compile, dynamic=True))
        if compiled
        else None,
    )
    want = _generate(dense)
    if not compiled:
        cpu_cuda_graphs(monkeypatch)
    attended = _PagedAttention.installed(monkeypatch)
    sampler = _sampler(num_pages=32, graph_batch_sizes=[] if compiled else [1, 2])
    assert _sample(sampler, paged) == want
    assert {decode.config.programs_per_processor for decode in attended.decodes} == {32}


def test_an_unbound_sampler_refuses_requests_steps_and_weights() -> None:
    sampler = _sampler(num_pages=32)
    for call in (
        partial(sampler.add_request, [1], max_new_tokens=1),
        sampler.step,
        partial(sampler.load_weights, []),
    ):
        with pytest.raises(RuntimeError, match="bind"):
            call()


class _PagedAttention:
    """``flash.paged_attention``'s stand-in: attends gathered pages on the CPU."""

    def __init__(self) -> None:
        self.decodes: list[PagedDecode] = []
        self._calls: list[tuple[Tensor, int]] = []

    @property
    def rows(self) -> list[tuple[list[int], int]]:
        """Each call's queries a sequence, and its ``decode_rows``."""
        # Read after the run: a graph's capture may read nothing back.
        return [
            (list(cast(Sequence[int], bounds.diff().tolist())), decode_rows)
            for bounds, decode_rows in self._calls
        ]

    @classmethod
    def installed(cls, monkeypatch: pytest.MonkeyPatch) -> _PagedAttention:
        """Send every paged call to a new stand-in."""
        attended = cls()
        monkeypatch.setattr(attention_kernel, "_backend", Mock(return_value="flash"))
        monkeypatch.setattr(flash, "paged_attention", attended)
        return attended

    def __call__(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        cu_seqlens: Tensor,
        seqused_k: Tensor,
        page_table: Tensor,
        max_seqlen_q: int,
        window: int,
        scale: float | None,
        decode: PagedDecode,
        decode_rows: int,
    ) -> Tensor:
        del max_seqlen_q
        self._calls.append((cu_seqlens, decode_rows))
        self.decodes.append(decode)
        return attention_kernel._gathered(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            seqused_k=seqused_k,
            page_table=page_table,
            window=window,
            scale=scale,
        )


def _limits() -> tuple[int, int, bool]:
    """Return this thread's limits on a function's compiled variants."""
    return (
        dynamo_config.recompile_limit,
        dynamo_config.accumulated_recompile_limit,
        cast(bool, dynamo_config.fail_on_recompile_limit_hit),
    )


def _storage(tensor: Tensor) -> int:
    return tensor.untyped_storage().data_ptr()


def _drained(sampler: PagedTransformerSampler) -> list[Completion]:
    """Step until every request added has ended; return their completions."""
    ended: list[Completion] = []
    while sampler.unfinished:
        ended += sampler.step()
    return ended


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


def _assert_every_state_slot_kept_once(sampler: PagedTransformerSampler) -> None:
    """With no request running, each slot is free or one parked sequence's."""
    bound = sampler._require_bound()
    held = [sequence.state for sequence in bound.parked]
    assert sorted([*bound.states, *held]) == list(range(1, sampler.max_num_seqs + 1))


def _continuation(model: TransformerLike, context: list[int], new: int) -> list[int]:
    """Decode ``new`` greedy tokens after ``context`` over a dense cache."""
    tokens = generate(
        model,
        torch.tensor([context]),
        max_new_tokens=new,
        temperature=0.0,
        max_seq_len=len(context) + new,
    )
    return list(cast(Sequence[int], tokens[0, len(context) :].tolist()))


def _stop(tokens: list[int], eos: list[int]) -> int:
    """Count ``tokens`` up to the first in ``eos``, that one included."""
    return next((i + 1 for i, t in enumerate(tokens) if t in eos), len(tokens))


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


# 16 KiB allowed; 16 KiB in use less ``room``, of which the allocator reserves the
# warmup's 2 KiB peak: ``room`` is left once that peak is charged once.
def _allow(monkeypatch: pytest.MonkeyPatch, room: int) -> None:
    """Report CUDA memory that leaves ``room`` bytes, at a ``memory_fraction`` of 0.5."""
    kib = 1 << 10
    cpu_cuda_memory(
        monkeypatch,
        {
            torch.device("cpu"): CudaMemory(
                free=16 * kib + room,
                total=32 * kib,
                peak=2 * kib,
                reserved=2 * kib,
            ),
        },
    )


def _sampler(
    *,
    num_pages: int,
    eos_tokens: list[int] | None = None,
    graph_batch_sizes: list[int] | None = None,
    temperature: float = 0.0,
    memory_fraction: float = 0.9,
    page_size: int = 2,
    max_num_batched_tokens: int = 16,
    max_model_len: int = 16,
    max_num_seqs: int = 4,
    compiler: Compiler | None = None,
) -> PagedTransformerSampler:
    config = PagedTransformerSampler.Config()
    config.page_size = page_size
    config.num_pages = num_pages
    config.memory_fraction = memory_fraction
    config.max_num_seqs = max_num_seqs
    config.max_num_batched_tokens = max_num_batched_tokens
    config.max_model_len = max_model_len
    config.temperature = temperature
    config.eos_tokens = eos_tokens or []
    config.graph_batch_sizes = graph_batch_sizes or []
    config.compiler = compiler
    return config.make()


class _AllowedWait:
    """The landing's wait for a step's tokens, the one the design keeps."""

    def __init__(self, ready: paged_transformer_sampler._Ready) -> None:
        self.ready = ready

    def synchronize(self) -> None:
        torch.cuda.set_sync_debug_mode(0)
        try:
            self.ready.synchronize()
        finally:
            torch.cuda.set_sync_debug_mode("error")


# ``compiler`` fuses the paged one's block, attention and feed-forward pieces.
def _models(
    seed: int = 0,
    *,
    layers: int = 2,
    kernel: Sdpa.Config | None = None,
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
    block.attn.attn_kernel = kernel or Sdpa.Config()
    assert isinstance(block.ffn, SwiGLU.Config)
    block.compiler = block.attn.compiler = block.ffn.compiler = compiler
    paged = config.make().eval()
    paged.load_state_dict(dense.state_dict())
    return paged, dense


# Another ``std`` of the weights gives a second set of them.
def _hybrid_models(*, std: float = 1.0) -> tuple[Qwen35, Qwen35]:
    """Return a tiny Qwen3.5 whose full attention has a paged kernel, and its twin."""
    config = Qwen35.Config.from_hf({**hf_config(), "vocab_size": VOCAB})
    dense = config.make().eval()
    # Hugging Face draws weights at a standard deviation of 0.02, at which the delta
    # layer moves no logit far enough to change a token: a sampler that lost its
    # state would still match.
    fill_parameters(dense, std=std)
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
