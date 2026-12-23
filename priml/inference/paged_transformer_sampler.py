"""Continuous batching over a paged key-value cache, for priml transformers.

``generate`` decodes one fixed batch against a dense cache: every row waits for
the longest, and the cache holds every row at full length. This sampler keeps a
queue instead. Each step either prefills the waiting sequences that fit, or
decodes one token for every running sequence. A sequence that ends returns its
pages at once and a waiting one takes them; when decode runs out of pages, the
newest running sequence is evicted and recomputed later.

The model is any ``SampledTransformer`` whose cached attentions keep pages with a
paged kernel (``Sdpa``) or, like Qwen3.5's delta layers, one state slot per
sequence. A model with state slots reuses no pages: a slot's state sums every
token before, so a sequence evicted or sharing a prompt prefills whole. Its
weights are read in place, so an optimizer step between calls needs nothing here;
replacing a parameter tensor needs a new sampler, since captured graphs keep the
old one. A model too large for one device may hold its layers on several, in
order, as llama.cpp and accelerate split one: each run of layers on a device is a
stage, with its own pool, and the step's tensors follow the activations across.

Decode steps replay a CUDA graph per size in ``graph_batch_sizes``, on a model
held on one device. A step computes at most ``max_num_batched_tokens``: a longer
prompt prefills a chunk a step, as vLLM's do.

References:
  https://github.com/GeeeekExplorer/nano-vllm
    nano-vllm, whose scheduling, pool sizing and graph capture this follows.

"""

from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Protocol, cast

import math

from configgle import Fig
from torch import Tensor, nn
from torch.fx.experimental import _config as fx_config

import torch

from priml.inference.page_pool import PagePool
from priml.math.probability import gumbel_max, mask_top_k, mask_top_p
from priml.model.attention.paged_kvcache import (
    PagedDeltaState,
    PagedKVCache,
    PageSlots,
    alloc_paged_layer_cache,
)
from priml.model.custom_types import (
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
        """The rotary each step computes once; None leaves it to each attention."""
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
        """Most tokens one step computes; a longer prompt prefills over several."""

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

        top_k: int = 0
        """Draw among only the ``top_k`` likeliest tokens; 0 draws among all."""

        top_p: float = 1.0
        """Draw among only the likeliest tokens whose tempered softmax mass reaches
        ``top_p``, in ``(0, 1]``; 1 draws among all."""

        eos_tokens: list[int] = field(default_factory=list[int])
        """Tokens that end a sequence, kept as its last; empty never ends early."""

    def __init__(self, config: Config) -> None:
        if not math.isfinite(config.temperature) or config.temperature < 0:
            raise ValueError(
                f"temperature must be finite and nonnegative; got {config.temperature}.",
            )
        if config.page_size < 1:
            raise ValueError(f"page_size must be positive; got {config.page_size}.")
        if config.top_k < 0:
            raise ValueError(f"top_k must be nonnegative; got {config.top_k}.")
        if math.isnan(config.top_p) or config.top_p <= 0 or config.top_p > 1:
            raise ValueError(f"top_p must be in (0, 1]; got {config.top_p}.")
        # Every other running sequence decodes a token; the one prefill needs one too.
        if config.max_num_batched_tokens < config.max_num_seqs:
            raise ValueError(
                f"max_num_batched_tokens={config.max_num_batched_tokens} is less than "
                f"max_num_seqs={config.max_num_seqs}.",
            )
        self.config = config
        self.num_pages = config.num_pages
        self.num_preemptions = 0
        self._bound: _Bound | None = None
        self._width = -(-config.max_model_len // config.page_size)

    def __call__(
        self,
        model: SampledTransformer,
        prompts: Sequence[Tensor],
        *,
        max_new_tokens: int | Sequence[int],
        stop: Callable[[], bool] = bool,
        on_token: Callable[[int, int], object] = max,
    ) -> list[Tensor]:
        """Continue each prompt until a stop token or its token budget.

        Args:
          model: The transformer to sample from; its mode is left as it is.
          prompts: ``[P_i]`` prompt token ids.
          max_new_tokens: Tokens each continuation may take, one for all or
            one per prompt.
          stop: Asked before each step; once true, every continuation ends
            where it stands, as when a caller gives up.
          on_token: Called with a prompt's index and each token drawn for it, as
            the token lands; its result is ignored.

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
                on_token=partial(on_token, index),
            )
            for index, (prompt, budget) in enumerate(zip(prompts, budgets, strict=True))
        ]
        # Dynamo ties sizes that are equal when it first traces into one symbol; the
        # warm-up's buffers make some equal by chance, and every step that parts
        # them would compile the model's pieces again.
        with torch.no_grad(), fx_config.patch(use_duck_shape=False):
            bound = self._bind(model)
            for sequence in sequences:
                self._check(sequence)
            waiting, running = deque(sequences), list[_Sequence]()
            pending: _Pending | None = None
            # Stopped or failed: the step in flight copies into a buffer the next
            # call reuses, and the pool outlives this call.
            try:
                while (waiting or running) and not stop():
                    pending = self._advance(bound, waiting, running, pending)
            finally:
                if pending is not None:
                    pending.ready.synchronize()
                for sequence in running:
                    bound.release(sequence)
        return [torch.tensor(seq.tokens[seq.prompt_length :]) for seq in sequences]

    def draw(self, model: TransformerLike, hidden: Tensor) -> Tensor:
        """Draw a token per ``[B, C]`` hidden state: its likeliest at temperature 0.

        Args:
          model: Its head maps hidden states to logits.
          hidden: Each sequence's last hidden state.

        Returns:
          tokens: ``[B]`` drawn token ids.

        """
        with _launching_on(hidden.device):
            return self._drawn(model.project_to_logits(hidden))

    def _drawn(self, logits: Tensor) -> Tensor:
        """Draw a token per row of ``[B, V]`` logits."""
        config = self.config
        if config.temperature == 0:
            return logits.argmax(dim=-1)  # pragma: no mutate -- Logits are [B, V].
        if config.top_k == 0 and config.top_p == 1:
            return gumbel_max(logits, temperature=config.temperature)
        # Temper in float32 before masking: top-p reads the tempered softmax, and a
        # bfloat16 quotient ties neighbouring logits. Top-k masks first, as in vLLM.
        tempered = logits.float() / config.temperature
        tempered = tempered.masked_fill(~mask_top_k(tempered, config.top_k), -math.inf)
        tempered = tempered.masked_fill(~mask_top_p(tempered, config.top_p), -math.inf)
        return gumbel_max(tempered, temperature=1.0)

    def _bind(self, model: SampledTransformer) -> _Bound:
        """Return the pool and graphs for ``model``, building them on first sight."""
        if self._bound is not None and self._bound.model is model:
            return self._bound
        self._bound = None
        proj_in = model.proj_in
        if proj_in is None or not has_weight(proj_in):
            raise TypeError("Sampling requires a proj_in with embedding weights.")
        device = proj_in.weight.device
        stages = [
            _Stage(
                device=stage_device,
                blocks=blocks,
                slots=PageSlots(
                    mapping=torch.zeros(0, dtype=torch.long, device=stage_device),
                ),
            )
            for stage_device, blocks in _stages(model)
        ]
        if len(stages) > 1 and self.config.graph_batch_sizes:
            raise ValueError(
                "A model split across devices replays no CUDA graph, which captures "
                "one device's work; set graph_batch_sizes to [].",
            )
        bound = _Bound(
            model=model,
            proj_in=proj_in,
            cache=self._pools(stages, num_pages=2),
            stages=stages,
            device=device,
            pages=PagePool(0, page_size=self.config.page_size),
            states=deque(range(1, self.config.max_num_seqs + 1)),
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
            # Page 0 is padding's; a sequence needs another.
            if self.num_pages < 2:
                raise ValueError(
                    f"No page fits in memory_fraction={self.config.memory_fraction} of "
                    f"the device beside the model and a max_num_batched_tokens="
                    f"{self.config.max_num_batched_tokens} step; lower the step or "
                    "raise the fraction.",
                )
        bound.cache = self._pools(stages, num_pages=self.num_pages)
        bound.pages = PagePool(self.num_pages, page_size=self.config.page_size)
        if self.config.graph_batch_sizes:
            bound.graphs = self._capture(bound)
        self._warm(bound)
        self._bound = bound
        return bound

    def _pools(
        self,
        stages: list[_Stage],
        *,
        num_pages: int,
    ) -> dict[DepthIndex, PagedKVCache | PagedDeltaState]:
        """Allocate each stage's pages and state slots on its device."""
        return {
            key: cache
            for stage in stages
            for key, cache in alloc_paged_layer_cache(
                nn.ModuleList(stage.blocks),
                num_pages=num_pages,
                page_size=self.config.page_size,
                slots=stage.slots,
                num_states=self.config.max_num_seqs + 1,
            ).items()
        }

    # A compiler fixes a size of 1 as a constant, so one row and many rows are two
    # compiles each, made here rather than mid-run. FA4 picks its kernel by the batch,
    # so a prompt beside a full batch of decodes needs its own. Every row reads and
    # writes the never-used page 0. A row spans two pages unless no sequence can: a
    # page-table row holds only the pages ``max_model_len`` needs.
    def _warm(self, bound: _Bound) -> None:
        """Compile, against the real pool, every step shape the model's pieces see."""
        config = self.config
        length = min(config.page_size + 1, config.max_model_len)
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
                [0] * len(starts),
                page_size=config.page_size,
                width=self._width,
                device=bound.device,
            )
            self.draw(bound.model, bound.forward(step))

    # ``bound`` holds a two-page probe pool, which the warmup writes.
    # An eager step holds every intermediate a compiled one may fuse away, so its peak
    # bounds the compiled step's; and compiling against the probe pool would compile
    # again against the real one.
    def _fitting_pages(self, bound: _Bound) -> int:
        """Count the pages that fit on the tightest device beside an eager prefill."""
        config = self.config
        page_bytes: dict[torch.device, int] = {}
        for cache in bound.cache.values():
            if isinstance(cache, PagedKVCache):
                page_bytes[cache.k.device] = (
                    page_bytes.get(cache.k.device, 0)
                    + cache.k[0].nbytes
                    + cache.v[0].nbytes
                )
        for device in page_bytes:
            torch.cuda.reset_peak_memory_stats(device)
        self.draw(bound.model, bound.forward(_warmup(config, device=bound.device)))
        fitting: list[int] = []
        for device, size in page_bytes.items():
            free, total = torch.cuda.mem_get_info(device)
            stats = torch.cuda.memory_stats(device)
            budget = (
                total * config.memory_fraction
                - (total - free)
                - cast(int, stats["allocated_bytes.all.peak"])
                + cast(int, stats["allocated_bytes.all.current"])
            )
            fitting.append(int(budget // size))
        return min(fitting)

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

    def _admit(
        self,
        bound: _Bound,
        waiting: deque[_Sequence],
        running: list[_Sequence],
        *,
        budget: int,
    ) -> list[tuple[_Sequence, int]]:
        """Admit the waiting sequences the pool holds; return each with its end."""
        config = self.config
        admitted: list[tuple[_Sequence, int]] = []
        while (
            waiting
            and budget > 0
            and len(running) + len(admitted) < config.max_num_seqs
        ):
            sequence = waiting[0]
            held = bound.pages.admit(sequence.tokens)
            if held is None:
                break
            waiting.popleft()
            sequence.pages, sequence.computed = held
            sequence.sealed = sequence.computed // config.page_size
            sequence.state = bound.states.popleft()
            end = min(len(sequence.tokens), sequence.computed + budget)
            admitted.append((sequence, end))
            budget -= end - sequence.computed
        if admitted and bound.stateful:
            bound.reset([sequence.state for sequence, _ in admitted])
        return admitted

    def _reserve(
        self,
        bound: _Bound,
        waiting: deque[_Sequence],
        running: list[_Sequence],
    ) -> None:
        """Give each running sequence a page for its newest token; evict the newest."""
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
                bound.release(evicted)
                waiting.appendleft(evicted)
                self.num_preemptions += 1

    # Each decode step is launched before the last one's tokens are read, so the
    # host lays out the next step while the device runs this one, as vLLM and SGLang
    # schedule. A step in flight feeds the next its drawn tokens on the device. The
    # next drops the sequences ``pending`` ends by budget; one a stop token ends runs
    # one step more, whose token is dropped. Evicting for pages needs the tokens on
    # the host, so it lands ``pending`` first. Admitted sequences prefill in the
    # decode step, as vLLM batches prefill and decode tokens.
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
            # Nothing in flight: a decode is a prefill of its one token. The one
            # prefill under way was admitted last, so it runs last.
            batch = list[_Sequence]()
            prefilling = list(running)
        else:
            kept = [
                index
                for index, sequence in enumerate(pending.batch)
                if not sequence.finished
                and sequence not in pending.chunks
                and len(sequence.tokens) + 1 - sequence.prompt_length < sequence.budget
            ]
            batch = [pending.batch[index] for index in kept]
            prefilling = pending.chunks
            if not self._reserve_ahead(bound, batch):
                self._land(bound, pending, running)
                return None
            if len(kept) == len(pending.batch):
                drawn = pending.drawn
            elif kept:
                drawn = pending.drawn[kept]
        ends = [len(sequence.tokens) for sequence in batch]
        budget = self.config.max_num_batched_tokens - len(batch)
        # A chunk ends only where a step runs out of room, so at most one sequence
        # is part way through its prefill.
        for sequence in prefilling:
            ends.append(min(len(sequence.tokens), sequence.computed + budget))
            budget -= ends[-1] - sequence.computed
            batch.append(sequence)
        admitted = self._admit(bound, waiting, running, budget=budget)
        running.extend(sequence for sequence, _ in admitted)
        batch += [sequence for sequence, _ in admitted]
        ends += [end for _, end in admitted]
        launched = self._launch(bound, batch, ends, drawn=drawn) if batch else None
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
    # device by a step still in flight. A row ending before its last token is a
    # chunk of a prefill: its draw is dropped, and the next step continues it.
    def _launch(
        self,
        bound: _Bound,
        batch: list[_Sequence],
        ends: list[int],
        *,
        drawn: Tensor | None = None,
    ) -> _Pending:
        """Queue a step of ``batch`` to ``ends``, and copy its tokens to the host."""
        held = 0 if drawn is None else len(drawn)
        decode = all(
            end - sequence.computed == 1
            for sequence, end in zip(batch[held:], ends[held:], strict=True)
        )
        graphs = bound.graphs
        if not decode or graphs is None or len(batch) > graphs.largest:
            graphs = None
        step = _step(
            [
                sequence.tokens if index < held else sequence.tokens[:end]
                for index, (sequence, end) in enumerate(zip(batch, ends, strict=True))
            ],
            [sequence.pages for sequence in batch],
            [
                len(sequence.tokens) if index < held else sequence.computed
                for index, sequence in enumerate(batch)
            ],
            [sequence.state for sequence in batch],
            page_size=self.config.page_size,
            width=self._width,
            device=bound.device,
            shared=graphs is not None,
            pending=held,
        )
        if drawn is not None:
            drawn = drawn.to(bound.device, non_blocking=True)
            step = replace(
                step,
                tokens=drawn
                if held == len(step.tokens)
                else torch.cat((drawn, step.tokens[held:])),
            )
        hidden = (
            bound.forward(step) if graphs is None else graphs.replay(step, len(batch))
        )
        chunks: list[_Sequence] = []
        for sequence, end in zip(batch, ends, strict=True):
            if end < len(sequence.tokens):
                sequence.computed = end
                chunks.append(sequence)
        tokens = self.draw(bound.model, hidden)
        bound.flip = not bound.flip
        host = bound.readback[bound.flip][: len(batch)]
        host.copy_(tokens, non_blocking=True)
        return _Pending(
            batch=batch,
            chunks=chunks,
            drawn=tokens,
            host=host,
            ready=_ready(tokens.device),
        )

    def _land(self, bound: _Bound, pending: _Pending, running: list[_Sequence]) -> None:
        """Read a step's tokens, append one to each live sequence, retire the done."""
        pending.ready.synchronize()
        eos = self.config.eos_tokens
        tokens = cast(Sequence[int], pending.host.tolist())
        for sequence, token in zip(pending.batch, tokens, strict=True):
            if sequence.finished or sequence in pending.chunks:
                continue
            sequence.computed = len(sequence.tokens)
            if not bound.stateful:
                sequence.sealed = bound.pages.seal(
                    sequence.pages,
                    sequence.tokens,
                    sealed=sequence.sealed,
                    computed=sequence.computed,
                )
            sequence.tokens.append(token)
            sequence.on_token(token)
            if len(sequence.tokens) - sequence.prompt_length == sequence.budget or (
                token in eos
            ):
                bound.release(sequence)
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


@dataclass(slots=True, kw_only=True, frozen=True)
class PackedRows:
    """Token rows laid end to end for one forward, each attending only itself."""

    tokens: list[int] = field(default_factory=list[int])
    positions: list[int] = field(default_factory=list[int])
    bounds: list[int] = field(default_factory=lambda: [0])
    """Where each row starts in ``tokens``, then where the last ends."""

    last: list[int] = field(default_factory=list[int])
    """Each row's last token in ``tokens``."""

    longest: int = 0


def pack_rows(
    rows: Sequence[Sequence[int]],
    *,
    starts: Sequence[int] = (),
    lengths: Sequence[int] = (),
) -> PackedRows:
    """Lay out each row from its start to its length; a token past a row's end is 0.

    Args:
      rows: Token ids per row.
      starts: Each row's first position; empty starts every row at 0.
      lengths: Each row's end; empty ends every row at its last token.

    Returns:
      packed: The rows' tokens, positions and boundaries.

    """
    spans = [
        range(start, length)
        for start, length in zip(
            starts or [0] * len(rows),
            lengths or [len(row) for row in rows],
            strict=True,
        )
    ]
    bounds = [0]
    for span in spans:
        bounds.append(bounds[-1] + len(span))
    return PackedRows(
        tokens=[
            row[p] if p < len(row) else 0
            for row, span in zip(rows, spans, strict=True)
            for p in span
        ],
        positions=[p for span in spans for p in span],
        bounds=bounds,
        last=[bound - 1 for bound in bounds[1:]],
        longest=max((len(span) for span in spans), default=0),
    )


# A request is itself: two of equal tokens and pages are still two.
@dataclass(slots=True, kw_only=True, eq=False)
class _Sequence:
    """One request: its tokens so far, its budget, and the pages it holds."""

    tokens: list[int] = field(default_factory=list[int])
    prompt_length: int = 0
    budget: int = 0
    pages: list[int] = field(default_factory=list[int])
    computed: int = 0
    """Leading tokens whose keys its pages hold."""

    sealed: int = 0
    """Leading pages the pool can reuse for another sequence with these tokens."""

    state: int = 0
    """Its state slot in every layer that keeps one; 0 while it holds none."""

    finished: bool = False
    """Ended by budget or stop token; a step already in flight drops its token."""

    on_token: Callable[[int], object] = int
    """Told each token drawn for it, as the token lands."""


class _Ready(Protocol):
    def synchronize(self) -> None: ...


class _Done:
    """Readiness of work a host device finished as it ran."""

    def synchronize(self) -> None:
        """Return at once."""


@dataclass(slots=True, kw_only=True, frozen=True)
class _Pending:
    """A step queued on the device, its drawn tokens on their way to the host."""

    batch: list[_Sequence] = field(default_factory=list[_Sequence])
    chunks: list[_Sequence] = field(default_factory=list[_Sequence])
    """The rows that computed a chunk of their prefill, short of their last token."""

    drawn: Tensor = field(default_factory=torch.LongTensor)
    host: Tensor = field(default_factory=torch.LongTensor)
    ready: _Ready = field(default_factory=_Done)


@dataclass(slots=True, kw_only=True, frozen=True)
class _Step:
    """One forward's tokens and where each reads and writes the pages."""

    tokens: Tensor = field(default_factory=torch.LongTensor)
    positions: Tensor = field(default_factory=torch.LongTensor)
    slot_mapping: Tensor = field(default_factory=torch.LongTensor)
    cu_seqlens: Tensor = field(default_factory=torch.LongTensor)
    seqused_k: Tensor = field(default_factory=torch.LongTensor)
    page_table: Tensor = field(default_factory=torch.LongTensor)
    states: Tensor = field(default_factory=torch.LongTensor)
    """Each sequence's state slot."""

    max_seqlen_q: int = 0
    last: Tensor = field(default_factory=torch.LongTensor)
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
            states=self.states[:size],
            last=self.last[:size],
        )


class _Graph(Protocol):
    def replay(self) -> None: ...


@dataclass(slots=True, kw_only=True, frozen=True)
class _Graphs:
    """Decode graphs by batch size, and the buffers every one of them reads."""

    buffers: _Step = field(default_factory=_Step)
    largest: int = 0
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
            (buffers.states, step.states),
        ):
            target[:count].copy_(source)
        buffers.page_table[:count, : step.page_table.shape[1]].copy_(step.page_table)
        # Padding rows keep a past step's tokens and pages. Their key counts are
        # zeroed, or each would attend a finished sequence's keys at full cost,
        # and their writes land on the never-used page 0 and state slot 0, not
        # a live sequence's.
        buffers.seqused_k[count:size].zero_()
        buffers.slot_mapping[count:size].zero_()
        buffers.states[count:size].zero_()
        graph, hidden = self.captured[size]
        graph.replay()
        return hidden[:count]


@dataclass(slots=True, kw_only=True)
class _Bound:
    """What the sampler keeps for one model: its pool, its pages and graphs."""

    model: SampledTransformer
    proj_in: TensorModule
    cache: dict[DepthIndex, PagedKVCache | PagedDeltaState]
    stages: list[_Stage]
    device: torch.device
    """Where the embedding is, and each step laid out."""

    pages: PagePool
    states: deque[int]
    """State slots no sequence holds."""

    readback: tuple[Tensor, Tensor]
    """Two host buffers for drawn tokens: a step in flight copies into one while
    the host reads the last step's from the other."""

    graphs: _Graphs | None = None
    flip: bool = False

    @property
    def stateful(self) -> bool:
        """Whether a layer keeps a state slot per sequence, so no page is reused."""
        return any(isinstance(c, PagedDeltaState) for c in self.cache.values())

    def reset(self, states: list[int]) -> None:
        """Zero the slots ``states`` in every layer that keeps one."""
        rows = torch.tensor(states)
        for cache in self.cache.values():
            if isinstance(cache, PagedDeltaState):
                cache.reset(rows.to(cache.conv.device))

    def release(self, sequence: _Sequence) -> None:
        """Let go of the pages and state slot ``sequence`` holds."""
        self.pages.release(sequence.pages)
        sequence.pages = []
        self.states.append(sequence.state)
        sequence.state = 0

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
        x = self.proj_in(step.tokens)
        bus: Mapping[str, object] = {
            **rotation(self.model.rope, step.positions),
            "cache": self.cache,
            "positions": step.positions,
            "cu_seqlens": step.cu_seqlens,
            "seqused_k": step.seqused_k,
            "page_table": step.page_table,
            "max_seqlen_q": step.max_seqlen_q,
        }
        for stage in self.stages:
            x, bus = _moved((x, bus), stage.device)
            stage.slots.mapping, stage.slots.states = _moved(
                (step.slot_mapping, step.states),
                stage.device,
            )
            with _launching_on(stage.device):
                x, bus = chain(stage.blocks, x, **bus)
        return stream((x, bus))[_moved(step.last, x.device)]


@dataclass(slots=True, kw_only=True, frozen=True)
class _Stage:
    """Consecutive blocks on one device, and where their forward writes."""

    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    blocks: list[nn.Module] = field(default_factory=list[nn.Module])
    slots: PageSlots = field(default_factory=PageSlots)


def _stages(model: SampledTransformer) -> list[tuple[torch.device, list[nn.Module]]]:
    """Group the model's blocks into runs on one device, in order."""
    stages: list[tuple[torch.device, list[nn.Module]]] = []
    for block in model.blocks:
        device = next(block.parameters()).device
        if stages and stages[-1][0] == device:
            stages[-1][1].append(block)
        else:
            stages.append((device, [block]))
    return stages


# Triton launches on the current CUDA device, not its tensors'; -1 keeps the current.
def _launching_on(device: torch.device) -> torch.cuda.device:
    """Make ``device`` the current CUDA device while its work launches."""
    return torch.cuda.device(device if device.type == "cuda" else -1)


# Each copy is queued, not waited for: the host lays out the next step meanwhile.
def _moved[T](value: T, device: torch.device) -> T:
    """Return ``value``, a tensor or a tuple or mapping of them, on ``device``."""
    if isinstance(value, Tensor):
        return cast(T, value.to(device, non_blocking=True))
    if isinstance(value, tuple):
        return cast(
            T,
            tuple(_moved(item, device) for item in cast("tuple[object, ...]", value)),
        )
    if isinstance(value, Mapping):
        return cast(
            T,
            {
                name: _moved(item, device)
                for name, item in cast("Mapping[str, object]", value).items()
            },
        )
    return value


def _ready(device: torch.device) -> _Ready:
    """Mark where the work queued on ``device`` stands, to wait for it alone later."""
    if device.type != "cuda":
        return _Done()
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return event


def _warmup(config: PagedTransformerSampler.Config, *, device: torch.device) -> _Step:
    """Lay out the widest prefill: page-long prompts filling a step, all on page 1."""
    length = min(config.page_size, config.max_num_batched_tokens)
    rows = config.max_num_batched_tokens // length
    return _step(
        [[0] * length] * rows,
        [[1]] * rows,
        [0] * rows,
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
    states: list[int],
    *,
    page_size: int,
    width: int,
    device: torch.device,
    shared: bool = False,
    pending: int = 0,
) -> _Step:
    """Lay out each sequence's tokens from its start on: its keys before are cached."""
    lengths = [len(row) + (index < pending) for index, row in enumerate(tokens)]
    packed = pack_rows(tokens, starts=starts, lengths=lengths)
    longs = [
        packed.tokens,
        packed.positions,
        [
            row[p // page_size] * page_size + p % page_size
            for row, start, length in zip(pages, starts, lengths, strict=True)
            for p in range(start, length)
        ],
        packed.last,
        states,
    ]
    ints = [
        packed.bounds,
        lengths,
        [page for row in pages for page in row + [0] * (width - len(row))],
    ]
    (
        tokens_in,
        positions,
        slot_mapping,
        last,
        state_slots,
        cu_seqlens,
        seqused_k,
        page_table,
    ) = [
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
        states=state_slots,
        max_seqlen_q=packed.longest,
        last=last,
    )


# ``torch.tensor`` of a list converts each int alone; an ``array`` converts in C.
def _packed(
    segments: list[list[int]],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> list[Tensor]:
    """Copy ``segments`` to ``device`` in one non-blocking transfer; return views."""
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
