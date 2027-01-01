"""Continuous batching over a paged key-value cache, for priml transformers.

``generate`` decodes one fixed batch against a dense cache: every row waits for
the longest, and the cache holds every row at full length. This sampler keeps a
queue instead. Each step decodes one token for every running sequence and
prefills the waiting ones that fit beside them. A sequence that ends returns its
pages at once and a waiting one takes them; when decode runs out of pages, the
newest running sequence is evicted and recomputed later.

The model is any ``SampledTransformer`` whose cached attentions keep pages with a
paged kernel (``Sdpa``) or, like Qwen3.5's delta layers, one state slot per
sequence. Its weights are read in place, but pages and states computed from them
outlive a call: after an optimizer step, ``load_weights([])`` drops those before the
next one. Replacing a parameter tensor needs a new sampler, since captured graphs
keep the old one. A model too large for one device may hold its layers on
several, in order, as llama.cpp and accelerate split one: each run of layers on a
device is a stage, with its own pool, and the step's tensors follow the
activations across.

Decode steps replay a CUDA graph per size in ``graph_batch_sizes``, on a model
held on one device. A step computes at most ``max_num_batched_tokens``: a longer
prompt prefills a chunk a step, as vLLM's do.

A slot's state sums every token before it, so it serves only a prompt that begins
with exactly those tokens. A model with state slots therefore shares no pages.
Instead a sequence that ends is parked with its slot and pages: a conversation's
next turn, whose prompt repeats the last one's and every token drawn, takes them
over and computes only what it adds. Parked sequences give way, oldest first, to
any that needs their room. Far more conversations at once than fit leave few
parked until their next turn: in a simulation of 128 groups of agents talking through
Qwen3.8-27B on one H200, 5% of turns resumed, and 92% once their caller capped the
groups by the pages free.

Two defaults are vLLM's, and measured on an H200. Pages hold 64 tokens: at 1,024
sequences 256-token pages left 17% of Qwen3-8B's pool empty, and it evicted 150-180
sequences a run to prefill them again, 10% slower than 64-token pages, which evicted
none. Graph sizes step by 8 rows to 256, then by 16, since padding rows attend no keys
but still cost their matmuls and launches: against 16 throughout, Qwen3-0.6B generated
0.3-0.8% more tokens a second at 8-256 sequences and Qwen3-30B-A3B 1.4-3.0% more at 64
and 256.

``__call__`` samples a batch to its end. Online, a caller binds a model, adds
requests whenever it likes and steps; each step returns the requests that ended,
with each drawn token's log-probability. ``load_weights`` copies new weights in
between steps: requests running keep the keys they hold, and no later request
reuses a page the old weights computed.

References:
  https://github.com/GeeeekExplorer/nano-vllm
    nano-vllm, whose scheduling, pool sizing and graph capture this follows.

"""

from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Literal, Protocol, cast

import itertools
import math

from configgle import Fig
from torch import Tensor, nn
from torch.fx.experimental import _config as fx_config

import torch

from priml.inference.page_pool import PagePool
from priml.math.probability import gumbel_max_log_prob, mask_top_k, mask_top_p
from priml.model.attention.gated_delta_net import FLA_CHUNK
from priml.model.attention.paged_kvcache import (
    PagedDeltaState,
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


if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Iterator

    from torch._dynamo.config import patch as dynamo_patch
else:
    from wrapt import lazy_import

    # Importing torch._dynamo takes ~750ms, which a Config reader never needs.
    dynamo_patch = lazy_import("torch._dynamo.config", "patch")


class SampledTransformer(TransformerLike, Protocol):
    """A ``TransformerLike`` whose blocks may share one rotary."""

    @property
    def rope(self) -> RotaryFactors | None:
        """The rotary each step computes once; None leaves it to each attention."""
        ...

    def named_parameters(self) -> Iterator[tuple[str, nn.Parameter]]:
        """Yield each weight ``load_weights`` may write, a shared one once."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class Completion:
    """One ended request's continuation."""

    request_id: int
    """What ``add_request`` returned for it."""

    token_ids: list[int]
    """The drawn tokens; a stop token, when one ended it, is the last."""

    log_probs: list[float]
    """Each drawn token's log-probability under the distribution it was drawn from:
    tempered, and renormalized over ``top_k`` and ``top_p``; at temperature 0, the
    untempered softmax's."""

    finish_reason: Literal["stop", "length"]
    """``"stop"`` for a stop token, else ``"length"``."""


class PagedTransformerSampler:
    """Sample continuations of many prompts at once over one shared page pool.

    Attributes:
      num_pages: Pages per layer in the pool, once sized.
      max_num_seqs: Most sequences decoding at once: the config's, or as many
        as the device holds the state slots of, once sized.
      num_preemptions: Sequences evicted for pages and recomputed, over this
        sampler's life.
      num_steps: Steps launched, over this sampler's life.
      num_sequences: Sequences those steps ran, each counted once a step.
      num_tokens: Tokens those steps computed, prompts' and drawn ones'.

    """

    class Config(Fig["PagedTransformerSampler"]):
        """The pool, the scheduler's bounds, and how tokens are drawn."""

        page_size: int = 64
        """Tokens per page; a sequence's last page is half empty on average."""

        num_pages: int = -1
        """Pages per layer, the never-used first included; -1 fills
        ``memory_fraction`` of the device after the model and a warmup, beside
        a state slot per sequence if the model keeps them."""

        memory_fraction: float = 0.9
        """Share of the device's memory the pool may bring the total to."""

        max_num_seqs: int = 1_024
        """Most sequences decoding at once. A model with state slots runs fewer
        when ``num_pages`` is -1 and this many would crowd out the pages."""

        max_num_batched_tokens: int = 16_384
        """Most tokens one step computes; a longer prompt prefills over several."""

        max_model_len: int = 4_096
        """Longest prompt plus continuation."""

        graph_batch_sizes: list[int] = field(
            default_factory=lambda: [
                *(1, 2, 4),
                *range(8, 256, 8),
                *range(256, 1_025, 16),
            ],
        )
        """Decode batch sizes replayed from a CUDA graph; a step pads up to the
        next one, and a larger one runs without a graph. Empty graphs nothing."""

        compiler: Compiler | None = None
        """Compiles the blocks' whole forward, one function for prefills and decodes,
        which the graphs then capture; None runs the model as it is. Not for a model
        whose parts compile themselves.

        On an H200, Muse Glimmer 1.5 30B decoded 4% faster whole than in its layers'
        pieces and started 46 s later, 114 s on a machine's first run; Qwen3-0.6B and
        Qwen3-30B-A3B decoded slower. It pays where sampling is what a run waits for."""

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
        # Page 0 is padding's; a sequence needs another.
        if config.num_pages != -1 and config.num_pages < 2:
            raise ValueError(
                f"num_pages must be -1 or at least 2; got {config.num_pages}.",
            )
        if config.max_num_seqs < 1:
            raise ValueError(
                f"max_num_seqs must be positive; got {config.max_num_seqs}.",
            )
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
        self.max_num_seqs = config.max_num_seqs
        self.num_preemptions = 0
        self.num_steps = 0
        self.num_sequences = 0
        self.num_tokens = 0
        self._bound: _Bound | None = None
        self._width = -(-config.max_model_len // config.page_size)
        self._waiting = deque[_Sequence]()
        self._running: list[_Sequence] = []
        self._pending: _Pending | None = None
        self._ended: list[Completion] = []
        self._requests = 0
        self._compiled: Callable[[_Bound, _Step], Tensor] | None = (
            None if config.compiler is None else config.compiler(_Bound.forward)
        )

    def __call__(
        self,
        model: SampledTransformer,
        prompts: Sequence[Tensor],
        *,
        max_new_tokens: int | Sequence[int],
        stop: Callable[[], bool] = lambda: False,
        on_token: Callable[[int, int], object] = lambda _index, _token: None,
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
          RuntimeError: Requests added online have not ended.
          ValueError: A prompt or its budget is empty, or a request exceeds
            ``max_model_len`` or the whole pool.

        """
        budgets = (
            [max_new_tokens] * len(prompts)
            if isinstance(max_new_tokens, int)
            else list(max_new_tokens)
        )
        self._refuse_unfinished()
        self.bind(model)
        sequences = [
            self._sequence(
                cast(Sequence[int], prompt.tolist()),
                budget=budget,
                on_token=partial(on_token, index),
            )
            for index, (prompt, budget) in enumerate(zip(prompts, budgets, strict=True))
        ]
        self._waiting.extend(sequences)
        try:
            while self.unfinished and not stop():
                self.step()
        except BaseException:
            self._drop_requests()
            raise
        # Stopped: what still waits or runs does not outlive the call, but what ended
        # stays parked for a conversation's next turn.
        self._drop_requests(drop_parked=False)
        return [
            torch.tensor(
                sequence.tokens[sequence.prompt_length :],
                dtype=torch.long,
                device="cpu",
            )
            for sequence in sequences
        ]

    @property
    def unfinished(self) -> bool:
        """Whether a request added has not yet ended."""
        return bool(self._waiting or self._running)

    @property
    def num_pages_free(self) -> int:
        """Pages no request holds, page 0 aside.

        A page holding only keys a later prompt may reuse is free, as vLLM's
        KV-cache usage counts its cached, unreferenced blocks; so is a parked
        sequence's.

        Raises:
          RuntimeError: No model is bound.

        """
        bound = self._require_bound()
        return bound.pages.free + sum(len(s.pages) for s in bound.parked)

    @property
    def num_waiting(self) -> int:
        """Requests queued for pages, the evicted included."""
        return len(self._waiting)

    def bind(self, model: SampledTransformer) -> None:
        """Size the pool for ``model``, then compile and capture its steps.

        Binding the model already bound does nothing; another starts afresh, with
        a pool of its own.

        Args:
          model: The transformer to sample from; its mode is left as it is.

        Raises:
          RuntimeError: Requests of the model bound before have not ended.
          TypeError: ``model`` has no embedding weights.

        """
        if self._bound is not None and self._bound.model is model:
            return
        self._refuse_unfinished()
        self._drop_requests()
        self._bound = None
        proj_in = model.proj_in
        if proj_in is None or not has_weight(proj_in):
            raise TypeError("Sampling requires a proj_in with embedding weights.")
        device = proj_in.weight.device
        with _on(device):
            self._bound = self._built(model, proj_in=proj_in, device=device)

    def add_request(self, prompt: Sequence[int], *, max_new_tokens: int) -> int:
        """Queue ``prompt`` to continue by at most ``max_new_tokens``; steps run it.

        Args:
          prompt: Its token ids.
          max_new_tokens: Tokens its continuation may take.

        Returns:
          request_id: Names its ``Completion``.

        Raises:
          RuntimeError: No model is bound.
          ValueError: The prompt or its budget is empty, or the request exceeds
            ``max_model_len`` or the whole pool.

        """
        sequence = self._sequence(prompt, budget=max_new_tokens)
        self._waiting.append(sequence)
        return sequence.request_id

    def step(self) -> list[Completion]:
        """Launch one step over the running requests and the waiting ones that fit.

        The step's tokens are read by the next call, so a request ends one call
        after its last token is drawn.

        Returns:
          completions: The requests that ended, in the order they ended.

        Raises:
          RuntimeError: No model is bound.

        """
        bound = self._require_bound()
        with _on(bound.device):
            self._pending = self._advance(
                bound,
                self._waiting,
                self._running,
                self._pending,
            )
        ended, self._ended = self._ended, list[Completion]()
        return ended

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> None:
        """Copy named tensors into the bound model's parameters, in place.

        Names are the model's ``named_parameters()``: a tied head is its
        embedding, named once. Any subset may come; parameters not named keep
        their values. A parameter whose checkpoint stores it apart may come as
        its rows, a pair per piece in order, so no one joins them first.

        Loading nothing still forgets what the old weights computed, for a caller that
        changed them in place.

        Requests running keep the keys they hold, and none of their pages is
        reused; no later request reuses a page sealed or a sequence parked before.
        Returns once every copy is done, so the sources may change after.

        Args:
          weights: ``(name, tensor)`` pairs, each shaped as its parameter, or
            pieces that fill it along its first axis; any dtype and device.

        Raises:
          RuntimeError: No model is bound.
          ValueError: A name is not a parameter's, or a shape is not its.

        """
        bound = self._require_bound()
        params = dict(bound.model.named_parameters())
        named = dict[str, list[Tensor]]()
        for name, tensor in weights:
            named.setdefault(name, []).append(tensor)
        unknown = sorted(name for name in named if name not in params)
        misshapen = sorted(
            name
            for name, pieces in named.items()
            if name in params and not _fills(params[name], pieces)
        )
        if unknown or misshapen:
            raise ValueError(
                f"load_weights names no parameter {unknown}, and misshapes {misshapen}.",
            )
        with _on(bound.device):
            for name, pieces in named.items():
                rows = (
                    [params[name]]
                    if len(pieces) == 1
                    else params[name].split([len(piece) for piece in pieces])
                )
                for index, piece in enumerate(pieces):
                    rows[index].copy_(piece)
            for stage in bound.stages:
                _ready(stage.device).synchronize()
        bound.pages.forget()
        bound.drop_parked()
        # pragma: no mutate[truthiness] start -- Only its truth value is read.
        for sequence in self._running:
            sequence.cacheable = False
        # pragma: no mutate end

    def draw(self, model: TransformerLike, hidden: Tensor) -> Tensor:
        """Draw a token per ``[B, C]`` hidden state: its likeliest at temperature 0.

        Args:
          model: Its head maps hidden states to logits.
          hidden: Each sequence's last hidden state.

        Returns:
          tokens: ``[B]`` drawn token ids.

        """
        return self._drawn(model, hidden)[0]

    def _drawn(self, model: TransformerLike, hidden: Tensor) -> tuple[Tensor, Tensor]:
        """Draw a token per ``[B, C]`` hidden state, with its log-probability."""
        config = self.config
        with _launching_on(hidden.device):
            logits = model.project_to_logits(hidden)
            if config.temperature == 0 or (config.top_k == 0 and config.top_p == 1):
                return gumbel_max_log_prob(logits, temperature=config.temperature)
            # The nucleus is of the tempered softmax, so the logits are divided first,
            # in float32: a bfloat16 quotient would round neighbouring logits
            # together. Top-p takes the nucleus of what top-k left, as Hugging Face
            # and vLLM do; the draw's log-probability is under what both left.
            tempered = logits.float() / config.temperature
            tempered = tempered.masked_fill(
                ~mask_top_k(tempered, config.top_k),
                -math.inf,
            )
            tempered = tempered.masked_fill(
                ~mask_top_p(tempered, config.top_p),
                -math.inf,
            )
            return gumbel_max_log_prob(tempered, temperature=1.0)

    def _built(
        self,
        model: SampledTransformer,
        *,
        proj_in: TensorModule,
        device: torch.device,
    ) -> _Bound:
        """Build the pools and graphs for ``model``, its embedding on ``device``."""
        stages = [
            _Stage(device=stage_device, blocks=blocks)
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
        )
        if self.config.num_pages == -1:
            self.num_pages, self.max_num_seqs = self._fitting(bound)
        bound.cache = self._pools(
            stages,
            num_pages=self.num_pages,
            num_states=self.max_num_seqs + 1,
        )
        bound.pages = PagePool(self.num_pages, page_size=self.config.page_size)
        bound.states = deque(range(1, self.max_num_seqs + 1))
        bound.readback = (
            _readback(self.max_num_seqs, device=device),
            _readback(self.max_num_seqs, device=device),
        )
        if self.config.graph_batch_sizes:
            bound.graphs = self._capture(bound)
        self._warm(bound)
        return bound

    # Past torch's limit of 8 variants a function runs uncompiled, with only a warning;
    # a step's has one for each kind of step the run meets. The limit is each thread's
    # own, and an online caller steps from a thread of its own.
    def _run(self, bound: _Bound, step: _Step) -> Tensor:
        """Run the blocks over ``step``, compiled if the config says how."""
        if self._compiled is None:
            return bound.forward(step)
        with dynamo_patch(
            recompile_limit=256,
            accumulated_recompile_limit=4_096,
            fail_on_recompile_limit_hit=True,
        ):
            return self._compiled(bound, step)

    def _pools(
        self,
        stages: list[_Stage],
        *,
        num_pages: int,
        num_states: int = 1,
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
                num_states=num_states,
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
        elif graphs.largest < self.max_num_seqs:
            decoded = [2]
        else:
            decoded = list[int]()
        shapes = [
            [0] * rows,
            [0],
            *([length - 1] * count for count in decoded),
            [length - 1] * (self.max_num_seqs - 1) + [0],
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
            self.draw(bound.model, self._run(bound, step))

    # ``bound`` holds a two-page, one-slot probe pool, which the warmup writes.
    # An eager step holds every intermediate a compiled one may fuse away, so its peak
    # bounds the compiled step's; and compiling against the probe pool would compile
    # again against the real one.
    # State slots and pages split the memory once, before any request says how long
    # it is. The pages get as much as the slots, or less if ``max_model_len`` needs
    # less: whatever one length the requests have, at least half as many run as under
    # the best split for it. Slots for 1,024 sequences of Qwen3.8-27B, 147 MiB each,
    # would alone overfill an H200. Each device holds its own layers' share, and the
    # tightest one bounds both counts.
    def _fitting(self, bound: _Bound) -> tuple[int, int]:
        """Count the pages and sequences that fit beside the model and its widest prefill."""
        config = self.config
        page_bytes: dict[torch.device, int] = {}
        state_bytes: dict[torch.device, int] = {}
        for cache in bound.cache.values():
            if isinstance(cache, PagedKVCache):
                size = cache.k[0].nbytes + cache.v[0].nbytes
                page_bytes[cache.k.device] = page_bytes.get(cache.k.device, 0) + size
            else:
                size = cache.conv[0].nbytes + cache.recurrent[0].nbytes
                device = cache.recurrent.device
                state_bytes[device] = state_bytes.get(device, 0) + size
        devices = list(dict.fromkeys([*page_bytes, *state_bytes]))
        for device in devices:
            torch.cuda.reset_peak_memory_stats(device)
        warmup = _warmup(config, device=bound.device)
        self.draw(bound.model, self._run(bound, warmup))
        budgets: dict[torch.device, int] = {}
        for device in devices:
            free, total = torch.cuda.mem_get_info(device)
            stats = torch.cuda.memory_stats(device)
            # The allocator keeps the warmup's freed blocks reserved, so the device's
            # used memory already holds the peak: only what lies outside torch's
            # reserve is charged beside it, as vLLM counts. Charging the peak on top of
            # all used memory left 1.8 GiB of an H200 unused (Qwen3-30B-A3B).
            outside = total - free - cast(int, stats["reserved_bytes.all.current"])
            budgets[device] = (
                int(total * config.memory_fraction)
                - outside
                - cast(int, stats["allocated_bytes.all.peak"])
            )
        num_seqs = config.max_num_seqs
        for device, states in state_bytes.items():
            pages = page_bytes.get(device, 0)
            # Page 0 and slot 0 are padding's.
            sequence_bytes = states + min(states, self._width * pages)
            num_seqs = min(
                num_seqs,
                (budgets[device] - states - pages) // sequence_bytes,
            )
        # A model keeping no keys spends no memory on pages: each sequence gets its
        # longest, beside the never-used first page.
        num_pages = min(
            (
                (budgets[device] - (num_seqs + 1) * state_bytes.get(device, 0)) // size
                for device, size in page_bytes.items()
            ),
            default=1 + num_seqs * self._width,
        )
        if num_seqs < 1 or num_pages < 2:
            raise ValueError(
                f"No sequence fits in memory_fraction={config.memory_fraction} of "
                f"the device beside the model and a max_num_batched_tokens="
                f"{config.max_num_batched_tokens} step; lower the step or "
                f"max_model_len={config.max_model_len}, or raise the fraction.",
            )
        return num_pages, num_seqs

    def _refuse_unfinished(self) -> None:
        if self.unfinished:
            raise RuntimeError(
                "Requests added before have not ended; step until none is unfinished.",
            )

    # A step that raised may leave sequences holding pages; their keys and tokens are
    # of no use to anyone after. A step in flight copies into a buffer the next step
    # reuses, so it lands first.
    def _drop_requests(self, *, drop_parked: bool = True) -> None:
        """Forget every request, giving back the pages the running and parked hold."""
        if self._pending is not None:
            self._pending.ready.synchronize()
        if self._bound is not None:
            for sequence in self._running:
                self._bound.release(sequence)
            if drop_parked:
                self._bound.drop_parked()
        self._waiting.clear()
        self._running.clear()
        self._pending = None
        self._ended.clear()

    def _require_bound(self) -> _Bound:
        if self._bound is None:
            raise RuntimeError("No model is bound; call bind first.")
        return self._bound

    def _sequence(
        self,
        prompt: Sequence[int],
        *,
        budget: int,
        on_token: Callable[[int], object] = int,
    ) -> _Sequence:
        """Name a request; refuse one no schedule can finish."""
        self._require_bound()
        sequence = _Sequence(
            request_id=self._requests,
            tokens=list(prompt),
            prompt_length=len(prompt),
            budget=budget,
            on_token=on_token,
        )
        self._check(sequence)
        self._requests += 1
        return sequence

    def _check(self, sequence: _Sequence) -> None:
        """Refuse a request no schedule can finish."""
        if sequence.budget < 1:
            raise ValueError(f"max_new_tokens must be positive; got {sequence.budget}.")
        if not sequence.prompt_length:
            raise ValueError("An empty prompt has no token to continue.")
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
    # another shares, are reused, and only the rest is computed; so are the state and
    # pages of a parked sequence it continues. It holds pages for all its tokens at
    # once, and computes what of them ``budget`` leaves room for: the end returned.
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
        stateful = bound.stateful
        admitted: list[tuple[_Sequence, int]] = []
        while (
            waiting and budget > 0 and len(running) + len(admitted) < self.max_num_seqs
        ):
            sequence = waiting[0]
            if stateful:
                if not bound.admit(sequence):
                    break
            else:
                held = bound.pages.admit(sequence.tokens)
                if held is None:
                    break
                sequence.pages, sequence.computed = held
                sequence.sealed = sequence.computed // config.page_size
                sequence.state = bound.states.popleft()
            waiting.popleft()
            sequence.cacheable = True
            end = min(len(sequence.tokens), sequence.computed + budget)
            admitted.append((sequence, end))
            budget -= end - sequence.computed
        fresh = [sequence.state for sequence, _ in admitted if not sequence.computed]
        if fresh and stateful:
            bound.reset(fresh)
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
            elif bound.pages.free or bound.make_room(pages=1):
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
                self._land(bound, pending, running, in_flight=False)
                return None
            if len(kept) == len(pending.batch):
                drawn = pending.drawn
            elif kept:
                # Pinned and queued like the step's own tensors: an index copied from a
                # list waits for the step in flight, and the device idles meanwhile.
                # The draws are on the last stage's device, not the embedding's.
                drawn = pending.drawn[
                    _packed([kept], dtype=torch.long, device=pending.drawn.device)[0]
                ]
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
            self._land(bound, pending, running, in_flight=True)
        return launched

    def _reserve_ahead(self, bound: _Bound, batch: list[_Sequence]) -> bool:
        """Give each sequence a page for the token in flight; False if one has none."""
        for sequence in batch:
            if len(sequence.tokens) // self.config.page_size < len(sequence.pages):
                continue
            if not bound.pages.free and not bound.make_room(pages=1):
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
            self._run(bound, step)
            if graphs is None
            else graphs.replay(step, len(batch))
        )
        chunks: list[_Sequence] = []
        for sequence, end in zip(batch, ends, strict=True):
            if end < len(sequence.tokens):
                sequence.computed = end
                chunks.append(sequence)
        tokens, log_probs = self._drawn(bound.model, hidden)
        self.num_steps += 1
        self.num_sequences += len(batch)
        self.num_tokens += len(step.tokens)
        bound.flip = not bound.flip
        host, host_log_probs = (
            buffer[: len(batch)] for buffer in bound.readback[bound.flip]
        )
        host.copy_(tokens, non_blocking=True)
        host_log_probs.copy_(log_probs, non_blocking=True)
        return _Pending(
            batch=batch,
            chunks=chunks,
            drawn=tokens,
            host=host,
            host_log_probs=host_log_probs,
            ready=_ready(tokens.device),
        )

    # With ``in_flight``, a step launched since holds each of ``pending``'s sequences
    # that has budget left, and feeds it the token read here: one a stop token ends
    # has that token in its state and pages too.
    def _land(
        self,
        bound: _Bound,
        pending: _Pending,
        running: list[_Sequence],
        *,
        in_flight: bool,
    ) -> None:
        """Read a step's tokens, append one to each live sequence, retire the done."""
        pending.ready.synchronize()
        eos = self.config.eos_tokens
        tokens = cast(Sequence[int], pending.host.tolist())
        log_probs = cast(Sequence[float], pending.host_log_probs.tolist())
        stateful = bound.stateful
        for sequence, token, log_prob in zip(
            pending.batch,
            tokens,
            log_probs,
            strict=True,
        ):
            if sequence.finished or sequence in pending.chunks:
                continue
            sequence.computed = len(sequence.tokens)
            if sequence.cacheable and not stateful:
                sequence.sealed = bound.pages.seal(
                    sequence.pages,
                    sequence.tokens,
                    sealed=sequence.sealed,
                    computed=sequence.computed,
                )
            sequence.tokens.append(token)
            sequence.log_probs.append(log_prob)
            sequence.on_token(token)
            stopped = token in eos
            spent = len(sequence.tokens) - sequence.prompt_length == sequence.budget
            if stopped or spent:
                if stateful and sequence.cacheable:
                    if in_flight and not spent:
                        sequence.computed += 1
                    bound.parked.append(sequence)
                else:
                    bound.release(sequence)
                sequence.finished = True
                running.remove(sequence)
                self._ended.append(
                    Completion(
                        request_id=sequence.request_id,
                        token_ids=sequence.tokens[sequence.prompt_length :],
                        log_probs=sequence.log_probs,
                        finish_reason="stop" if stopped else "length",
                    ),
                )

    def _capture(self, bound: _Bound) -> _Graphs:
        """Capture a decode graph per batch size, largest first, sharing one pool."""
        config = self.config
        sizes = sorted(
            {min(size, self.max_num_seqs) for size in config.graph_batch_sizes},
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
            self._run(bound, step)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                hidden = self._run(bound, step)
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

    request_id: int = 0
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

    log_probs: list[float] = field(default_factory=list[float])
    """Each drawn token's log-probability."""

    cacheable: bool = True
    """Others may reuse its pages or state; not once new weights arrived while it ran."""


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
    host_log_probs: Tensor = field(default_factory=torch.FloatTensor)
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
    decode_rows: int = 0
    """Leading sequences with one query each, which the kernel decodes as a decode
    step's even beside a prefill."""

    prompts: tuple[Tensor, Tensor] = field(
        default_factory=lambda: (torch.IntTensor(), torch.IntTensor()),
    )
    """Token bounds ``[P + 1]`` of the rows after ``decode_rows``, from 0, and the
    ``[N, 2]`` row and index in it of each chunk of ``FLA_CHUNK`` tokens of theirs. Laid
    out once, on the host: fla's delta rule would read the bounds back in every layer to
    count its chunks, and the device would drain meanwhile."""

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

    pages: PagePool = field(default_factory=lambda: PagePool(0, page_size=1))
    """Which pages of ``cache`` who holds; no page until the pool is sized."""

    states: deque[int] = field(default_factory=deque[int])
    """State slots no sequence holds."""

    parked: list[_Sequence] = field(default_factory=list[_Sequence])
    """Ended sequences that keep their state slot and pages, the oldest first."""

    readback: tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]] = field(
        default_factory=lambda: (
            _readback(0, device=torch.device("cpu")),
            _readback(0, device=torch.device("cpu")),
        ),
    )
    """Two pairs of host buffers for drawn tokens and their log-probabilities: a step
    in flight copies into one while the host reads the last step's from the other."""

    graphs: _Graphs | None = None
    flip: bool = False

    @property
    def stateful(self) -> bool:
        """Whether a layer keeps a state slot per sequence, so no page is reused."""
        return any(isinstance(c, PagedDeltaState) for c in self.cache.values())

    def reset(self, states: list[int]) -> None:
        """Zero the slots ``states`` in every layer that keeps one.

        Args:
          states: The slots to zero; their indices reach each device in one
            non-blocking copy, so no step the device still runs is waited for.

        """
        rows: dict[torch.device, Tensor] = {}
        for cache in self.cache.values():
            if isinstance(cache, PagedDeltaState):
                device = cache.conv.device
                if device not in rows:
                    (rows[device],) = _packed([states], dtype=torch.long, device=device)
                cache.reset(rows[device])

    def release(self, sequence: _Sequence) -> None:
        """Let go of the pages and state slot ``sequence`` holds."""
        self.pages.release(sequence.pages)
        sequence.pages = []
        self.states.append(sequence.state)
        sequence.state = 0

    def admit(self, sequence: _Sequence) -> bool:
        """Give ``sequence`` a state slot and pages: a parked sequence's if it continues one.

        Args:
          sequence: A waiting sequence of a model with state slots.

        Returns:
          admitted: Whether its pages fit the pool.

        """
        tokens = sequence.tokens
        # Its last token is always computed, so the step returns its hidden state. The
        # one compared first differs in most conversations; their openings do not.
        turns = [
            s
            for s in self.parked
            if s.computed < len(tokens)
            and s.tokens[s.computed - 1] == tokens[s.computed - 1]
            and s.tokens[: s.computed] == tokens[: s.computed]
        ]
        last = max(turns, key=lambda s: s.computed, default=None)
        pages = list[int]() if last is None else last.pages
        computed = 0 if last is None else last.computed
        needed = -(-len(tokens) // self.pages.page_size) - len(pages)
        if not self.make_room(pages=needed, states=int(last is None), keep=last):
            return False
        if last is not None:
            self.parked.remove(last)
        sequence.state = self.states.popleft() if last is None else last.state
        sequence.pages = [*pages, *(self.pages.take() for _ in range(needed))]
        sequence.computed = computed
        return True

    def make_room(
        self,
        *,
        pages: int,
        states: int = 0,
        keep: _Sequence | None = None,
    ) -> bool:
        """Drop parked sequences, oldest first, until enough pages and slots are free.

        Args:
          pages: Pages to have free.
          states: State slots to have free.
          keep: A parked sequence not to drop.

        Returns:
          fits: Whether they are free; none is dropped when dropping all would not do.

        """
        others = [s for s in self.parked if s is not keep]
        if self.pages.free + sum(len(s.pages) for s in others) < pages:
            return False
        for sequence in others:
            if self.pages.free >= pages and len(self.states) >= states:
                break
            self.parked.remove(sequence)
            self.release(sequence)
        return True

    def drop_parked(self) -> None:
        """Let go of every parked sequence."""
        for sequence in self.parked:
            self.release(sequence)
        self.parked.clear()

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
            "decode_rows": step.decode_rows,
            "prompts": step.prompts,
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


# Dynamo ties sizes that are equal when it first traces into one symbol; the warm-up's
# buffers make some equal by chance, and every step that parts them compiled the
# model's pieces again (Qwen3-0.6B: capture 4.8 s, 2.3 s untied). Gradient mode and
# the current device are each thread's own, and an online caller steps from a thread
# of its own.
@contextmanager
def _on(device: torch.device) -> Generator[None]:
    """Run one call's work with no gradients, untied sizes and ``device`` current."""
    with torch.no_grad(), fx_config.patch(use_duck_shape=False), _launching_on(device):
        yield


def _fills(parameter: Tensor, pieces: list[Tensor]) -> bool:
    """Whether ``pieces`` make ``parameter``'s shape, stacked along the first axis."""
    if len(pieces) == 1:
        return pieces[0].shape == parameter.shape
    return all(piece.shape[1:] == parameter.shape[1:] for piece in pieces) and sum(
        len(piece) for piece in pieces
    ) == len(parameter)


def _readback(rows: int, *, device: torch.device) -> tuple[Tensor, Tensor]:
    """Host buffers, pinned for a GPU, for ``rows`` drawn tokens and log-probabilities."""
    pinned = device.type == "cuda"
    return (
        torch.empty(rows, dtype=torch.long, device="cpu", pin_memory=pinned),
        torch.empty(rows, dtype=torch.float32, device="cpu", pin_memory=pinned),
    )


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
    longs: list[Sequence[int]] = [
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
    # Rows are copied in C: padding each in Python cost 6.8 ms a step at 290 rows 640
    # wide, a fifth of its time. A row wider than ``width`` makes a negative count,
    # refused before it spills into the next.
    table = array("i")
    for row in pages:
        table.extend(array("i", row))
        table.frombytes(bytes(table.itemsize * (width - len(row))))
    decode_rows = next(
        (
            index
            for index, (first, end) in enumerate(itertools.pairwise(packed.bounds))
            if end - first != 1
        ),
        len(starts),
    )
    # The rows before each have one token.
    bounds = [bound - decode_rows for bound in packed.bounds[decode_rows:]]
    chunks = [
        value
        for row, (first, end) in enumerate(itertools.pairwise(bounds))
        for chunk in range(-(-(end - first) // FLA_CHUNK))
        for value in (row, chunk)
    ]
    ints: list[Sequence[int]] = [packed.bounds, lengths, table, [*bounds, *chunks]]
    (
        tokens_in,
        positions,
        slot_mapping,
        last,
        state_slots,
        cu_seqlens,
        seqused_k,
        page_table,
        prompts,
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
        decode_rows=decode_rows,
        prompts=(prompts[: len(bounds)], prompts[len(bounds) :].view(-1, 2)),
        last=last,
    )


# ``torch.tensor`` of a list converts each int alone; an ``array`` converts in C.
def _packed(
    segments: Sequence[Sequence[int]],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> list[Tensor]:
    """Copy ``segments`` to ``device`` in one non-blocking transfer; return views."""
    host = array("q" if dtype == torch.long else "i")
    cuts = list[slice]()
    for segment in segments:
        cuts.append(slice(len(host), len(host) + len(segment)))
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
    return [packed[cut] for cut in cuts]
