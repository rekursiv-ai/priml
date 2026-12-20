"""Continuous batching over a paged key-value cache, for priml transformers.

``generate`` decodes one fixed batch against a dense cache: every row waits for
the longest, and the cache holds every row at full length. This sampler keeps a
queue instead. Each step either prefills the waiting sequences that fit, or
decodes one token for every running sequence. A sequence that ends returns its
pages at once and a waiting one takes them; when decode runs out of pages, the
newest running sequence is evicted and recomputed later.

The model is any ``SampledTransformer`` whose cached attentions are ``Attention``
with a paged kernel (``Sdpa``). Its weights are read in
place, so an optimizer step between calls needs nothing here; replacing a
parameter tensor needs a new sampler, since captured graphs keep the old one.
Decode steps replay a CUDA graph per size in ``graph_batch_sizes``.

References:
  https://github.com/GeeeekExplorer/nano-vllm
    nano-vllm, whose scheduling, pool sizing and graph capture this follows.

"""

from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Protocol, cast

import math

from configgle import Fig
from torch import Tensor
from torch.fx.experimental import _config as fx_config

import torch

from priml.inference.page_pool import PagePool
from priml.model.attention.paged_kvcache import (
    PagedKVCache,
    PageSlots,
    alloc_paged_layer_cache,
)
from priml.model.custom_types import (
    Compiler,
    DepthIndex,
    RotaryFactors,
    TensorModule,
    chain,
    has_weight,
    stream,
)
from priml.model.generate import TransformerLike
from priml.model.transformer.transformer import rotation


class SampledTransformer(TransformerLike, Protocol):
    """A ``TransformerLike`` whose blocks may share one rotary."""

    @property
    def rope(self) -> RotaryFactors | None:
        """The shared rotary each step computes once; None leaves it to each attention."""
        ...


class PagedTransformerSampler:
    """Sample continuations of many prompts at once over one shared page pool.

    Attributes:
      num_pages: Pages per layer in the pool, once sized.
      num_preemptions: Sequences evicted for pages and recomputed, over this
        sampler's life.

    """

    class Config(Fig["PagedTransformerSampler"]):
        """The pool, the scheduler's bounds, and how tokens are drawn."""

        page_size: int = 256
        """Tokens per page."""

        num_pages: int = -1
        """Pages per layer, the never-used first included; -1 fills
        ``memory_fraction`` of the device after the model and a warmup."""

        memory_fraction: float = 0.9
        """Share of the device's memory the pool may bring the total to."""

        max_num_seqs: int = 1_024
        """Most sequences decoding at once."""

        max_num_batched_tokens: int = 16_384
        """Most tokens one prefill step computes."""

        max_model_len: int = 4_096
        """Longest prompt plus continuation."""

        graph_batch_sizes: list[int] = field(
            default_factory=lambda: [1, 2, 4, 8, *range(16, 1_025, 16)],
        )
        """Decode batch sizes replayed from a CUDA graph; a step pads up to the
        next one, and a larger one runs without a graph. Padding rows attend no
        keys but still cost their matmuls and launches, so sizes step by 16
        rows, as nano-vllm's do. Empty graphs nothing."""

        temperature: float = 1.0
        """Softmax temperature; 0 picks the likeliest token."""

        eos_tokens: list[int] = field(default_factory=list[int])
        """Tokens that end a sequence, kept as its last; empty never ends early."""

        draw_compiler: Compiler | None = field(
            default_factory=lambda: cast(
                Compiler,
                partial(torch.compile, dynamic=True),
            ),
        )
        """Compiles draws of more than ``max_eager_draw_rows`` tokens once, for
        every count; None draws eagerly. The forward is the model's own: its
        modules' ``compiler`` slots fuse its elementwise pieces, as nano-vllm
        compiles only its layers' pieces, and its matmuls stay on cuBLAS."""

        max_eager_draw_rows: int = 32
        """Draws of at most this many tokens run eagerly: a compiled draw reduces
        each row's vocabulary in one program, slower for few rows."""

    def __init__(self, config: Config) -> None:
        if not math.isfinite(config.temperature) or config.temperature < 0:
            raise ValueError(
                f"temperature must be finite and nonnegative; got {config.temperature}.",
            )
        if config.page_size < 1:
            raise ValueError(f"page_size must be positive; got {config.page_size}.")
        # An evicted sequence prefills again whole, prompt and continuation.
        if config.max_model_len > config.max_num_batched_tokens:
            raise ValueError(
                f"max_model_len={config.max_model_len} exceeds "
                f"max_num_batched_tokens={config.max_num_batched_tokens}.",
            )
        self.config = config
        self.num_pages = config.num_pages
        self.num_preemptions = 0
        self._bound: _Bound | None = None
        self._width = -(-config.max_model_len // config.page_size)
        compiler = config.draw_compiler
        self._compiled_draw = self.draw if compiler is None else compiler(self.draw)

    def __call__(
        self,
        model: SampledTransformer,
        prompts: Sequence[Tensor],
        *,
        max_new_tokens: int | Sequence[int],
    ) -> list[Tensor]:
        """Continue each prompt until a stop token or its token budget.

        Args:
          model: The transformer to sample from; its mode is left as it is.
          prompts: ``[P_i]`` prompt token ids.
          max_new_tokens: Tokens each continuation may take, one for all or
            one per prompt.

        Returns:
          continuations: One ``[T_i]`` tensor of drawn token ids per prompt, in
            order, on the host.

        Raises:
          ValueError: A request exceeds ``max_model_len`` or the whole pool.

        """
        budgets = (
            [max_new_tokens] * len(prompts)
            if isinstance(max_new_tokens, int)
            else list(max_new_tokens)
        )
        sequences = [
            _Sequence(
                tokens=list(cast(Sequence[int], prompt.tolist())),
                prompt_length=len(prompt),
                budget=budget,
            )
            for prompt, budget in zip(prompts, budgets, strict=True)
        ]
        # Dynamo ties sizes that are equal when it first traces into one symbol; the
        # warm-up's buffers make some equal by chance, and every step that parts
        # them compiled the model's pieces again (Qwen3-0.6B: capture 4.8 s, 2.3 s
        # untied).
        with torch.no_grad(), fx_config.patch(use_duck_shape=False):
            bound = self._bind(model)
            for sequence in sequences:
                self._check(sequence)
            waiting, running = deque(sequences), list[_Sequence]()
            pending: _Pending | None = None
            while waiting or running:
                pending = self._advance(bound, waiting, running, pending)
        return [torch.tensor(seq.tokens[seq.prompt_length :]) for seq in sequences]

    def draw(self, model: TransformerLike, hidden: Tensor) -> Tensor:
        """Draw a token per ``[B, C]`` hidden state: its likeliest at temperature 0.

        Args:
          model: Its head maps hidden states to logits.
          hidden: Each sequence's last hidden state.

        Returns:
          tokens: ``[B]`` drawn token ids.

        """
        logits = model.project_to_logits(hidden)
        if self.config.temperature == 0:
            return logits.argmax(dim=-1)
        # argmax(softmax(x) / E) with E ~ Exp(1) draws from softmax(x); in logs that is
        # argmax(x - log E), with no softmax: one pass over the vocabulary instead of
        # three (64 rows of 151,936: 79 us against 118; 256 rows: 155 against 414).
        noise = torch.empty_like(logits, dtype=torch.float32).exponential_()
        return (logits.float() / self.config.temperature - noise.log()).argmax(dim=-1)

    def _draw(self, model: TransformerLike, hidden: Tensor) -> Tensor:
        """Draw eagerly for few rows, else through the draw compiler."""
        if hidden.shape[0] <= self.config.max_eager_draw_rows:
            return self.draw(model, hidden)
        return self._compiled_draw(model, hidden)

    def _bind(self, model: SampledTransformer) -> _Bound:
        """Return the pool and graphs for ``model``, building them on first sight."""
        if self._bound is not None and self._bound.model is model:
            return self._bound
        self._bound = None
        proj_in = model.proj_in
        if proj_in is None or not has_weight(proj_in):
            raise TypeError("Sampling requires a proj_in with embedding weights.")
        device = proj_in.weight.device
        slots = PageSlots(mapping=torch.zeros(0, dtype=torch.long, device=device))
        bound = _Bound(
            model=model,
            proj_in=proj_in,
            cache=alloc_paged_layer_cache(
                model,
                num_pages=2,
                page_size=self.config.page_size,
                slots=slots,
            ),
            slots=slots,
            device=device,
            pages=PagePool(0, page_size=self.config.page_size),
            readback=(
                torch.empty(
                    self.config.max_num_seqs,
                    dtype=torch.long,
                    pin_memory=device.type == "cuda",
                ),
                torch.empty(
                    self.config.max_num_seqs,
                    dtype=torch.long,
                    pin_memory=device.type == "cuda",
                ),
            ),
        )
        if self.config.num_pages < 0:
            self.num_pages = self._fitting_pages(bound)
        bound.cache = alloc_paged_layer_cache(
            model,
            num_pages=self.num_pages,
            page_size=self.config.page_size,
            slots=slots,
        )
        bound.pages = PagePool(self.num_pages, page_size=self.config.page_size)
        if self.config.graph_batch_sizes:
            bound.graphs = self._capture(bound)
        self._warm(bound)
        self._bound = bound
        return bound

    # A compiler fixes a size of 1 as a constant, so one row and many rows are two
    # compiles each, made here rather than mid-run. FA4 picks its kernel by the batch:
    # a prompt beside a full batch of decodes compiled a second one, 1.4 s in the
    # middle of a 1,024-sequence run (Qwen3-0.6B, RTX 5090). Every row reads and
    # writes the never-used page 0.
    def _warm(self, bound: _Bound) -> None:
        """Compile, against the real pool, every step shape the model's pieces see."""
        config = self.config
        length = config.page_size + 1
        rows = max(2, config.max_num_batched_tokens // length)
        # Decodes the graphs leave to the step compiler: every count without
        # graphs, else only counts past the largest graph, never one.
        graphs = bound.graphs
        if graphs is None:
            decoded = [1, 2]
        elif graphs.largest < config.max_num_seqs:
            decoded = [2]
        else:
            decoded = list[int]()
        shapes = [
            [0] * rows,
            [0],
            *([length - 1] * count for count in decoded),
            [length - 1] * (config.max_num_seqs - 1) + [0],
        ]
        for starts in shapes:
            # Token ids and page numbers alike are zeros: the steps write page 0.
            zeros = [0] * length
            step = _step(
                [zeros] * len(starts),
                [zeros[: -(-length // config.page_size)]] * len(starts),
                starts,
                page_size=config.page_size,
                width=self._width,
                device=bound.device,
            )
            self._draw(bound.model, bound.forward(step))

    # ``bound`` holds a two-page probe pool, which the warmup writes.
    # An eager step holds every intermediate a compiled one may fuse away, so its peak
    # bounds the compiled step's; and compiling against the probe pool would compile
    # again against the real one.
    def _fitting_pages(self, bound: _Bound) -> int:
        """Count the pages that fit beside the model and its widest prefill, run eagerly."""
        config = self.config
        device = bound.device
        page_bytes = sum(c.k[0].nbytes + c.v[0].nbytes for c in bound.cache.values())
        torch.cuda.reset_peak_memory_stats(device)
        self.draw(bound.model, bound.forward(_warmup(config, device=device)))
        free, total = torch.cuda.mem_get_info(device)
        stats = torch.cuda.memory_stats(device)
        budget = (
            total * config.memory_fraction
            - (total - free)
            - cast(int, stats["allocated_bytes.all.peak"])
            + cast(int, stats["allocated_bytes.all.current"])
        )
        return int(budget // page_bytes)

    def _check(self, sequence: _Sequence) -> None:
        """Refuse a request no schedule can finish."""
        length = sequence.prompt_length + sequence.budget
        if length > self.config.max_model_len:
            raise ValueError(
                f"A {sequence.prompt_length}-token prompt plus {sequence.budget} "
                f"new tokens exceeds max_model_len={self.config.max_model_len}.",
            )
        pages = -(-length // self.config.page_size)
        if pages > self.num_pages - 1:
            raise ValueError(
                f"A {length}-token request needs {pages} pages; the pool holds "
                f"{self.num_pages - 1}.",
            )

    # A sequence's leading pages that still hold its keys, from an eviction or a prompt
    # another shares, are reused, and only the rest is computed.
    def _admit(
        self,
        bound: _Bound,
        waiting: deque[_Sequence],
        running: list[_Sequence],
        *,
        budget: int,
    ) -> list[_Sequence]:
        """Give pages to the waiting sequences whose tokens fit ``budget``, in order."""
        config = self.config
        admitted: list[_Sequence] = []
        while waiting and len(running) + len(admitted) < config.max_num_seqs:
            sequence = waiting[0]
            held = bound.pages.admit(sequence.tokens, budget=budget)
            if held is None:
                break
            waiting.popleft()
            sequence.pages, sequence.computed = held
            sequence.sealed = sequence.computed // config.page_size
            admitted.append(sequence)
            budget -= len(sequence.tokens) - sequence.computed
        return admitted

    def _reserve(
        self,
        bound: _Bound,
        waiting: deque[_Sequence],
        running: list[_Sequence],
    ) -> None:
        """Give each running sequence a page for its newest token, evicting the newest."""
        index = 0
        while index < len(running):
            sequence = running[index]
            if (len(sequence.tokens) - 1) // self.config.page_size < len(
                sequence.pages,
            ):
                index += 1
            elif bound.pages.free:
                sequence.pages.append(bound.pages.take())
                index += 1
            else:
                evicted = running.pop()
                bound.pages.release(evicted.pages)
                evicted.pages = []
                waiting.appendleft(evicted)
                self.num_preemptions += 1

    # Each decode step is launched before the last one's tokens are read, so the
    # host lays out the next step while the device runs this one: at 1,024
    # sequences the device otherwise waited 2.2% of the run between steps
    # (Qwen3-0.6B, RTX 5090). vLLM schedules asynchronously and SGLang overlaps
    # its scheduler the same way.
    # A step in flight feeds the next its drawn tokens on the device. The next drops the
    # sequences ``pending`` ends by budget; one a stop token ends runs one step more,
    # whose token is dropped. Evicting for pages needs the tokens on the host, so it
    # lands ``pending`` first.
    # Admitted sequences prefill in the decode step, as vLLM batches prefill and decode
    # tokens: at 1,024 sequences 618 of 625 prefills held one re-admitted sequence, at
    # 8.3 us a token against 5.3 for a full step, and every decode waited for them.
    def _advance(
        self,
        bound: _Bound,
        waiting: deque[_Sequence],
        running: list[_Sequence],
        pending: _Pending | None,
    ) -> _Pending | None:
        """Launch running's decodes and the prefills that fit; then land ``pending``."""
        drawn = None
        if pending is None:
            self._reserve(bound, waiting, running)
            batch = list(running)
        else:
            kept = [
                index
                for index, sequence in enumerate(pending.batch)
                if not sequence.finished
                and len(sequence.tokens) + 1 - sequence.prompt_length < sequence.budget
            ]
            batch = [pending.batch[index] for index in kept]
            if not self._reserve_ahead(bound, batch):
                self._land(bound, pending, running)
                return None
            if len(kept) == len(pending.batch):
                drawn = pending.drawn
            elif kept:
                drawn = pending.drawn[torch.tensor(kept, device=bound.device)]
        admitted = self._admit(
            bound,
            waiting,
            running,
            budget=self.config.max_num_batched_tokens - len(batch),
        )
        running.extend(admitted)
        batch += admitted
        launched = self._launch(bound, batch, drawn=drawn) if batch else None
        if pending is not None:
            self._land(bound, pending, running)
        return launched

    def _reserve_ahead(self, bound: _Bound, batch: list[_Sequence]) -> bool:
        """Give each sequence a page for the token in flight; False if one has none."""
        for sequence in batch:
            if len(sequence.tokens) // self.config.page_size < len(sequence.pages):
                continue
            if not bound.pages.free:
                return False
            sequence.pages.append(bound.pages.take())
        return True

    # ``drawn`` holds the newest token of ``batch``'s leading sequences, drawn on the
    # device by a step still in flight.
    def _launch(
        self,
        bound: _Bound,
        batch: list[_Sequence],
        *,
        drawn: Tensor | None = None,
    ) -> _Pending:
        """Queue one step over ``batch`` and the copy of its drawn tokens to the host."""
        held = 0 if drawn is None else len(drawn)
        decode = all(
            len(sequence.tokens) - sequence.computed == 1 for sequence in batch[held:]
        )
        graphs = bound.graphs
        if not decode or graphs is None or len(batch) > graphs.largest:
            graphs = None
        step = _step(
            [sequence.tokens for sequence in batch],
            [sequence.pages for sequence in batch],
            [
                len(sequence.tokens) if index < held else sequence.computed
                for index, sequence in enumerate(batch)
            ],
            page_size=self.config.page_size,
            width=self._width,
            device=bound.device,
            shared=graphs is not None,
            pending=held,
        )
        if drawn is not None:
            step = replace(
                step,
                tokens=drawn
                if held == len(step.tokens)
                else torch.cat((drawn, step.tokens[held:])),
            )
        hidden = (
            bound.forward(step) if graphs is None else graphs.replay(step, len(batch))
        )
        tokens = self._draw(bound.model, hidden)
        bound.flip = not bound.flip
        host = bound.readback[bound.flip][: len(batch)]
        host.copy_(tokens, non_blocking=True)
        return _Pending(
            batch=batch,
            drawn=tokens,
            host=host,
            ready=_ready(bound.device),
        )

    def _land(self, bound: _Bound, pending: _Pending, running: list[_Sequence]) -> None:
        """Read a step's tokens, append one to each live sequence, retire the done."""
        pending.ready.synchronize()
        eos = self.config.eos_tokens
        tokens = cast(Sequence[int], pending.host.tolist())
        for sequence, token in zip(pending.batch, tokens, strict=True):
            if sequence.finished:
                continue
            sequence.computed = len(sequence.tokens)
            sequence.sealed = bound.pages.seal(
                sequence.pages,
                sequence.tokens,
                sealed=sequence.sealed,
                computed=sequence.computed,
            )
            sequence.tokens.append(token)
            if len(sequence.tokens) - sequence.prompt_length == sequence.budget or (
                token in eos
            ):
                bound.pages.release(sequence.pages)
                sequence.pages = []
                sequence.finished = True
                running.remove(sequence)

    def _capture(self, bound: _Bound) -> _Graphs:
        """Capture a decode graph per batch size, largest first, sharing one pool."""
        config = self.config
        sizes = sorted(
            {min(size, config.max_num_seqs) for size in config.graph_batch_sizes},
            reverse=True,
        )
        # The buffers start as a decode of one-token sequences on the never-used
        # page 0; the warm and captured forwards write there, not on a page a
        # sequence owns.
        zeros = [[0]] * sizes[0]
        graphs = _Graphs(
            buffers=_step(
                zeros,
                zeros,
                [0] * sizes[0],
                page_size=config.page_size,
                width=self._width,
                device=bound.device,
            ),
            largest=sizes[0],
        )
        pool = torch.cuda.graph_pool_handle()
        for size in sizes:
            step = graphs.buffers.head(size)
            bound.forward(step)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                hidden = bound.forward(step)
            graphs.captured[size] = (graph, hidden)
        return graphs


@dataclass(slots=True, kw_only=True)
class _Sequence:
    """One request: its tokens so far, its budget, and the pages it holds."""

    tokens: list[int]
    prompt_length: int
    budget: int
    pages: list[int] = field(default_factory=list)
    computed: int = 0
    """Leading tokens whose keys its pages hold."""

    sealed: int = 0
    """Leading pages the pool can reuse for another sequence with these tokens."""

    finished: bool = False
    """Ended by budget or stop token; a step already in flight drops its token."""


@dataclass(slots=True, kw_only=True)
class _Pending:
    """A step queued on the device, its drawn tokens on their way to the host."""

    batch: list[_Sequence]
    drawn: Tensor
    host: Tensor
    ready: _Ready


@dataclass(slots=True, kw_only=True)
class _Step:
    """One forward's tokens and where each reads and writes the pages."""

    tokens: Tensor
    positions: Tensor
    slot_mapping: Tensor
    cu_seqlens: Tensor
    seqused_k: Tensor
    page_table: Tensor
    max_seqlen_q: int
    last: Tensor
    """Index of each sequence's last token, whose hidden state the step returns."""

    def head(self, size: int) -> _Step:
        """Return the first ``size`` sequences of a decode step, as views.

        Args:
          size: Sequences to keep.

        Returns:
          step: The same buffers, cut to ``size`` sequences.

        """
        return replace(
            self,
            tokens=self.tokens[:size],
            positions=self.positions[:size],
            slot_mapping=self.slot_mapping[:size],
            cu_seqlens=self.cu_seqlens[: size + 1],
            seqused_k=self.seqused_k[:size],
            page_table=self.page_table[:size],
            last=self.last[:size],
        )


class _Graph(Protocol):
    def replay(self) -> None: ...


@dataclass(slots=True, kw_only=True)
class _Graphs:
    """Decode graphs by batch size, and the buffers every one of them reads."""

    buffers: _Step
    largest: int
    captured: dict[int, tuple[_Graph, Tensor]] = field(
        default_factory=dict[int, tuple[_Graph, Tensor]],
    )

    def replay(self, step: _Step, count: int) -> Tensor:
        """Copy ``count`` sequences into the smallest graph that fits; replay it.

        Args:
          step: The decode step, laid out for ``count`` sequences.
          count: Sequences in the step.

        Returns:
          hidden: ``[count, C]``, a view of the graph's output.

        """
        size = min(size for size in self.captured if size >= count)
        buffers = self.buffers
        for target, source in (
            (buffers.tokens, step.tokens),
            (buffers.positions, step.positions),
            (buffers.slot_mapping, step.slot_mapping),
            (buffers.seqused_k, step.seqused_k),
        ):
            target[:count].copy_(source)
        buffers.page_table[:count, : step.page_table.shape[1]].copy_(step.page_table)
        # Padding rows keep a past step's tokens and pages. Their key counts are
        # zeroed, or each would attend a finished sequence's keys at full cost,
        # and their writes land on the never-used page 0, not a live page.
        buffers.seqused_k[count:size].zero_()
        buffers.slot_mapping[count:size].zero_()
        graph, hidden = self.captured[size]
        graph.replay()
        return hidden[:count]


@dataclass(slots=True, kw_only=True)
class _Bound:
    """What the sampler keeps for one model: its pool, its pages and graphs."""

    model: SampledTransformer
    proj_in: TensorModule
    cache: dict[DepthIndex, PagedKVCache]
    slots: PageSlots
    device: torch.device
    pages: PagePool
    readback: tuple[Tensor, Tensor]
    """Two host buffers for drawn tokens: a step in flight copies into one while
    the host reads the last step's from the other."""

    graphs: _Graphs | None = None
    flip: bool = False

    def forward(self, step: _Step) -> Tensor:
        """Run the blocks over a step's tokens; the head runs apart, on the result.

        Graphs capture this much and no more: each captured output stays
        allocated, and vocabulary-wide logits for every graph size would hold
        gigabytes the page pool needs.

        Args:
          step: The tokens, and where each reads and writes the pages.

        Returns:
          hidden: ``[B, C]`` of each sequence's last token.

        """
        self.slots.mapping = step.slot_mapping
        x = self.proj_in(step.tokens)
        return stream(
            chain(
                self.model.blocks,
                x,
                **rotation(self.model.rope, step.positions),
                cache=self.cache,
                positions=step.positions,
                cu_seqlens=step.cu_seqlens,
                seqused_k=step.seqused_k,
                page_table=step.page_table,
                max_seqlen_q=step.max_seqlen_q,
            ),
        )[step.last]


class _Ready(Protocol):
    def synchronize(self) -> None: ...


class _Done:
    """Readiness of work a host device finished as it ran."""

    def synchronize(self) -> None:
        """Return at once."""


def _ready(device: torch.device) -> _Ready:
    """Mark where the work queued on ``device`` stands, to wait for it alone later."""
    if device.type != "cuda":
        return _Done()
    event = torch.cuda.Event()
    event.record()
    return event


def _warmup(config: PagedTransformerSampler.Config, *, device: torch.device) -> _Step:
    """Lay out the widest prefill: page-long prompts filling a step, all on page 1."""
    length = min(config.page_size, config.max_num_batched_tokens)
    rows = config.max_num_batched_tokens // length
    return _step(
        [[0] * length] * rows,
        [[1]] * rows,
        [0] * rows,
        page_size=config.page_size,
        width=1,
        device=device,
    )


# Every page-table row is ``width`` pages, padded with page 0: a compiled step would
# otherwise compile again for each new widest sequence.
# The first ``pending`` sequences each hold one more token than ``tokens``, drawn on
# the device by a step still in flight; its id here is a placeholder.
def _step(
    tokens: list[list[int]],
    pages: list[list[int]],
    starts: list[int],
    *,
    page_size: int,
    width: int,
    device: torch.device,
    shared: bool = False,
    pending: int = 0,
) -> _Step:
    """Lay out each sequence's tokens from its start on: its keys before are cached."""
    lengths = [len(row) + (index < pending) for index, row in enumerate(tokens)]
    spans = [
        range(start, length) for start, length in zip(starts, lengths, strict=True)
    ]
    bounds = [0]
    for span in spans:
        bounds.append(bounds[-1] + len(span))
    longs = [
        [
            row[p] if p < len(row) else 0
            for row, span in zip(tokens, spans, strict=True)
            for p in span
        ],
        [p for span in spans for p in span],
        [
            row[p // page_size] * page_size + p % page_size
            for row, span in zip(pages, spans, strict=True)
            for p in span
        ],
        [bound - 1 for bound in bounds[1:]],
    ]
    ints = [
        bounds,
        lengths,
        [page for row in pages for page in row + [0] * (width - len(row))],
    ]
    tokens_in, positions, slot_mapping, last, cu_seqlens, seqused_k, page_table = [
        view
        for segments, dtype in ((longs, torch.long), (ints, torch.int32))
        for group in ([segments] if shared else [[segment] for segment in segments])
        for view in _packed(group, dtype=dtype, device=device)
    ]
    return _Step(
        tokens=tokens_in,
        positions=positions,
        slot_mapping=slot_mapping,
        cu_seqlens=cu_seqlens,
        seqused_k=seqused_k,
        page_table=page_table.view(len(pages), width),
        max_seqlen_q=max(len(span) for span in spans),
        last=last,
    )


# ``torch.tensor`` of a list converts each int alone and costs 25 ns apiece; an
# ``array`` converts in C. A decode step at 64 sequences took 98 us of host time as
# seven ``torch.tensor`` copies.
def _packed(
    segments: list[list[int]],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> list[Tensor]:
    """Copy ``segments`` to ``device`` in one non-blocking transfer; return their views."""
    host = array("q" if dtype == torch.long else "i")
    offsets = list[int]()
    for segment in segments:
        offsets.append(len(host))
        host.extend(segment)
    staged = torch.empty(
        len(host),
        dtype=dtype,
        device="cpu",
        pin_memory=device.type == "cuda",
    )
    packed = staged.copy_(torch.frombuffer(host, dtype=dtype)).to(
        device,
        non_blocking=True,
    )
    return [
        packed[offset : offset + len(segment)]
        for offset, segment in zip(offsets, segments, strict=True)
    ]
