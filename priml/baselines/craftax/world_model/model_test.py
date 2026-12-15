"""Check the world model: Qwen3 parity, causality, and loss counts (rung R0)."""

from collections import Counter
from collections.abc import Callable
from functools import cache, partial
from typing import override
from unittest.mock import Mock, patch

import copy
import dataclasses
import math

from configgle import Fig
from torch import Tensor, nn
from torch._ops import OpOverload
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils import checkpoint
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointPolicy, SelectiveCheckpointContext

import pytest
import torch

from priml.baselines.craftax.world_model.attention import (
    VarlenAttention,
    row_cu_seqlens,
)
from priml.baselines.craftax.world_model.batch import (
    Kind,
    PackedBatch,
    Segment,
    pack_windows,
    register_packed_batch,
)
from priml.baselines.craftax.world_model.loss import ModalityLoss
from priml.baselines.craftax.world_model.model import (
    BoardEmbedding,
    DecoderBlock,
    EncoderBlock,
    FrameEncoder,
    GlobalLanguageModel,
    GlobalTransformer,
    LocalDecoder,
    WorldModel,
    WorldModelLogits,
    gathered_board,
    keep_attention,
    multi_hot_board,
    prefix_ids,
    schema_tables,
    to_autocast_dtype,
)
from priml.baselines.craftax.world_model.schema import done_id, number_id
from priml.baselines.craftax.world_model.testing import small_schema
from priml.cost import cost
from priml.model.attention.attention import Attention
from priml.model.attention.rope import HuggingFaceFrequencies, RoPE
from priml.model.embedding import Embedding
from priml.model.norm import RMSNorm
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.transformer import Transformer
from priml.testing.devices import assert_forward_placed
from priml.train.parallelism import materialize_meta, named_meta_state


def _tiny_global(config: GlobalTransformer.Config, *, layers: int) -> None:
    """Shrink the global stack to width 36: 9 query heads x 4, 3 KV heads."""
    config.channels_in = 36
    config.num_layers = layers
    block = config.block
    assert isinstance(block, TransformerBlock.Config)
    assert isinstance(block.attn, VarlenAttention.Config)
    assert isinstance(block.ffn, SwiGLU.Config)
    block.attn.channels_head = 4
    block.ffn.channels_hidden = 48


def _tiny_local(stack: Transformer.Config) -> None:
    """Shrink an encoder or decoder stack to one layer with a narrow MLP."""
    stack.num_layers = 1
    block = stack.block
    assert isinstance(block, TransformerBlock.Config | DecoderBlock.Config)
    assert isinstance(block.ffn, SwiGLU.Config)
    block.ffn.channels_hidden = 32


# The cut schema keeps every cell field and the reward and done prefix, and cuts a
# job's 152 local positions to 9: Craftax's 99 cells and 51 scalars cost the time.
def _tiny_world_model_config() -> WorldModel.Config:
    config = WorldModel.Config()
    config.schema = small_schema()
    config.encoder.channels_in = 16
    config.decoder.channels_in = 16
    assert isinstance(config.encoder, FrameEncoder.Config)
    _tiny_local(config.encoder.stack)
    _tiny_local(config.decoder.stack)
    _tiny_global(config.transformer, layers=1)
    return config


def _tiny_world_model() -> WorldModel:
    """Return the tiny model seeded 0, leaving the RNG where building it leaves it."""
    model, rng = _seeded_tiny_world_model()
    torch.set_rng_state(rng)
    return copy.deepcopy(model)


# Building the model takes 15 ms and copying it 3 ms, and most tests here start
# from it; each gets its own copy, so none sees another's gradients or hooks.
@cache
def _seeded_tiny_world_model() -> tuple[WorldModel, Tensor]:
    torch.manual_seed(0)
    model = _tiny_world_model_config().make()
    return model, torch.get_rng_state()


def _tiny_language_model_config() -> GlobalLanguageModel.Config:
    config = GlobalLanguageModel.Config(vocab_size=32)
    _tiny_global(config.transformer, layers=2)
    return config


def _segment(
    decisions: int,
    *,
    frames: int,
    starts: bool,
    terminal: bool,
    seed: int,
) -> Segment:
    """Return a segment of valid random tokens."""
    schema = small_schema()
    generator = torch.Generator().manual_seed(seed)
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


# ``windows=1`` keeps the first alone, for tests that run a model several times.
def _batch(*, windows: int = 2) -> PackedBatch:
    """Two windows: a terminal episode then a new one; mid-episode then a cut start."""
    return copy.deepcopy(_packed(windows))


# Packing takes 10 ms and nearly every test here packs; each gets its own copy.
@cache
def _packed(windows: int) -> PackedBatch:
    first = [
        _segment(3, frames=3, starts=True, terminal=True, seed=1),
        _segment(4, frames=5, starts=True, terminal=False, seed=2),
    ]
    second = [
        _segment(5, frames=6, starts=False, terminal=False, seed=3),
        _segment(2, frames=2, starts=True, terminal=True, seed=4),
    ]
    return pack_windows([first, second][:windows], t_g=14, s_max=4)


def test_language_model_is_causal_and_segment_isolated() -> None:
    torch.manual_seed(0)
    model = _tiny_language_model_config().make().eval()
    # One packed row holding both segments; ``cu_seqlens`` cuts it at 4.
    tokens = torch.randint(0, 32, (1, 9))
    cu_seqlens = torch.tensor([0, 4, 9], dtype=torch.int32)
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 4]])
    with torch.no_grad():
        base = model(tokens, positions=positions, cu_seqlens=cu_seqlens)
        later = tokens.clone()
        later[0, 6] = (later[0, 6] + 1) % 32
        moved = model(later, positions=positions, cu_seqlens=cu_seqlens)
        earlier = tokens.clone()
        earlier[0, 1] = (earlier[0, 1] + 1) % 32
        crossed = model(earlier, positions=positions, cu_seqlens=cu_seqlens)
        alone = model(
            tokens[:, 4:],
            positions=positions[:, 4:],
            cu_seqlens=row_cu_seqlens(1, 5, device=tokens.device),
        )
    torch.testing.assert_close(moved[0, :6], base[0, :6])
    assert not torch.allclose(moved[0, 6], base[0, 6])
    torch.testing.assert_close(crossed[0, 4:], base[0, 4:])
    torch.testing.assert_close(alone[0], base[0, 4:])


def test_world_model_forward_backward_counts_and_finite_losses() -> None:
    model = _tiny_world_model()
    batch = _batch()
    loss = model(batch)
    act_jobs = int((~batch.job_is_start).sum())
    framed_jobs = int((batch.job_next >= 0).sum())
    schema = small_schema()
    assert float(loss.count["action"]) == 12
    assert float(loss.count["reward"]) == act_jobs == float(loss.count["done"])
    assert float(loss.count["board"]) == schema.cell_slots * framed_jobs
    assert float(loss.count["hud"]) == len(schema.scalar_ranges) * framed_jobs
    assert (act_jobs, framed_jobs) == (12, 14)
    assert bool(loss.loss.isfinite())
    assert float(loss.z_loss.detach()) > 0
    loss.loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert bool(parameter.grad.isfinite().all()), name


def test_target_terms_are_the_terms_the_loss_sums() -> None:
    model = _tiny_world_model()
    batch = _batch()
    with torch.no_grad():
        logits = model.logits(batch)
        loss = model.loss(batch, logits)
        terms = model.target_terms(batch, logits)
    jobs = len(batch.job_at)
    schema = small_schema()
    shapes = {
        "action": batch.kind.shape,
        "reward": (jobs,),
        "done": (jobs,),
        "board": (jobs, schema.cell_slots),
        "hud": (jobs, len(schema.scalar_ranges)),
    }
    assert terms.keys() == shapes.keys() == loss.nll.keys()
    for name, (value, scored) in terms.items():
        assert value.nll.shape == value.logz_sq.shape == scored.shape == shapes[name]
        torch.testing.assert_close(value.nll[scored].sum(), loss.nll[name])
        torch.testing.assert_close(value.logz_sq[scored].sum(), loss.logz_sq[name])
        assert float(scored.sum()) == float(loss.count[name]), name


def test_action_term_scores_each_obs_position_by_the_next_action() -> None:
    model = _tiny_world_model()
    batch = _batch()
    uniform = torch.zeros(*batch.kind.shape, 43)
    spiked = uniform.scatter(-1, batch.action.roll(-1, dims=-1)[..., None].long(), 50.0)
    local = _oracle_local(batch, frames=batch.job_next)
    value, scored = model.target_terms(
        batch,
        WorldModelLogits(action=spiked, local=local),
    )["action"]
    kind = batch.kind
    expected = torch.zeros_like(scored)
    expected[:, :-1] = (kind[:, :-1] == Kind.OBS) & (kind[:, 1:] == Kind.ACT)
    assert torch.equal(scored, expected)
    assert float(value.nll[scored].abs().max()) == 0


def test_frame_slots_sum_cell_fields_then_append_scalars() -> None:
    model = _tiny_world_model()
    batch = _batch()
    slots = model.frame_slots(batch.cells, batch.aux)
    schema = small_schema()
    assert slots.shape == (len(batch.cells), schema.frame_slots, 16)
    weight = model.table.weight
    offsets = torch.tensor([field.offset for field in schema.cell_fields])
    frame, cell, scalar = 2, 1, 3
    torch.testing.assert_close(
        slots[frame, cell],
        weight[batch.cells[frame, cell].long() + offsets].sum(0),
    )
    torch.testing.assert_close(
        slots[frame, schema.cell_slots + scalar],
        weight[int(batch.aux[frame, scalar]) + number_id(0)],
    )


def test_a_gathered_board_sums_each_cells_fields_under_any_leading_axes() -> None:
    """Two leading axes, so the fields' axis is the second from the end, not the third."""
    table = nn.Embedding(7, 6)
    ids = torch.randint(7, (2, 3, 4, 5), generator=torch.Generator().manual_seed(0))
    board = gathered_board(table, ids)
    assert board.shape == (2, 3, 4, 6)
    torch.testing.assert_close(board, table.weight[ids].sum(-2))


def test_multi_hot_board_embeds_frames_like_the_summed_gathers() -> None:
    batch = _batch()
    gathered = _tiny_world_model()
    config = _tiny_world_model_config()
    config.embed_board = multi_hot_board
    multi_hot = config.make()
    # Integer-valued rows make both sums exact, whatever order either adds in.
    rows = torch.arange(gathered.table.weight.numel()).view_as(gathered.table.weight)
    slots: list[Tensor] = []
    gathers: list[int] = []
    for model in (gathered, multi_hot):
        with torch.no_grad():
            model.table.weight.copy_(rows % 7)
        with _OpCounter() as ops:
            slots.append(model.frame_slots(batch.cells, batch.aux))
        gathers.append(ops.counts["aten.embedding.default"])
    torch.testing.assert_close(slots[1], slots[0], rtol=0, atol=0)
    # The scalars stay one gather; the board's 8 fields become one matmul.
    assert gathers == [2, 1]


def test_multi_hot_board_keeps_the_loss_and_gradients() -> None:
    batch = _batch(windows=1)
    config = _tiny_world_model_config()
    config.embed_board = multi_hot_board
    torch.manual_seed(0)
    loss_multi_hot, grads_multi_hot = _loss_and_grads(config.make(), batch)
    loss, grads = _loss_and_grads(_tiny_world_model(), batch)
    torch.testing.assert_close(loss_multi_hot, loss)
    assert grads_multi_hot.keys() == grads.keys()
    for name, grad in grads.items():
        torch.testing.assert_close(grads_multi_hot[name], grad, msg=name)


def test_untied_output_scores_local_slots_against_its_own_table() -> None:
    batch = _batch()
    config = _tiny_world_model_config()
    config.output_table = Embedding.Config()
    torch.manual_seed(0)
    model = config.make()
    assert model.output_table is not None
    with torch.no_grad():
        before = model.logits(batch)
        model.output_table.weight.zero_()
        after = model.logits(batch)
    # The input table still embeds frames: only the local logits read the new one.
    torch.testing.assert_close(after.action, before.action, rtol=0, atol=0)
    assert bool((before.local != 0).any())
    assert bool((after.local == 0).all())


def test_a_tied_model_keeps_its_state_dict_keys() -> None:
    model = _tiny_world_model()
    assert model.output_table is None
    assert not any(key.startswith("output_table") for key in model.state_dict())


def test_the_global_rotary_spans_the_head_unless_given_its_own_width() -> None:
    widths: list[object] = []
    for rotary in (-1, 2):
        config = _tiny_language_model_config().transformer
        block = config.block
        assert isinstance(block, TransformerBlock.Config)
        assert isinstance(block.attn, VarlenAttention.Config)
        assert isinstance(block.attn.rope, RoPE.Config)
        block.attn.rope.channels_head = rotary
        config.finalize()
        widths.append(block.attn.rope.channels_head)
    # Heads are 4 wide; a partial rotary of 2 is the caller's to keep.
    assert widths == [4, 2]


def test_global_max_attention_logit_is_the_max_over_blocks() -> None:
    torch.manual_seed(0)
    config = _tiny_language_model_config()
    config.transformer.num_layers = 3
    model = config.make()
    blocks = model.transformer.blocks
    # The middle block dominates, so neither the first nor the last block suffices.
    with torch.no_grad():
        middle = blocks[1]
        assert isinstance(middle, TransformerBlock)
        assert isinstance(middle.attn, VarlenAttention)
        norm_q = middle.attn.norm_q
        assert isinstance(norm_q, RMSNorm)
        assert norm_q.weight is not None
        norm_q.weight.mul_(5)
        model(
            torch.randint(0, 32, (2, 9)),
            positions=torch.arange(9).expand(2, 9),
            cu_seqlens=row_cu_seqlens(2, 9, device=torch.device("cpu")),
        )
    per_block = [
        attn.max_logit
        for attn in model.modules()
        if isinstance(attn, VarlenAttention) and attn.max_logit is not None
    ]
    assert len(per_block) == 3
    largest = model.transformer.max_attention_logit()
    assert largest.shape == ()
    torch.testing.assert_close(largest, per_block[1])
    assert float(per_block[1]) > max(float(per_block[0]), float(per_block[2]))


def test_world_model_later_frame_never_changes_earlier_logits() -> None:
    model = _tiny_world_model().eval()
    batch = _batch()
    job = 1
    frame = int(batch.job_next[job])
    obs_of_frame = int((batch.frame_of[0] == frame).nonzero()[0, 0])
    cells = batch.cells.clone()
    cells[frame, 2, 0] = (cells[frame, 2, 0] + 1) % 37
    changed = _replace(batch, cells=cells)
    with torch.no_grad():
        base = model.logits(batch)
        moved = model.logits(changed)
    # Local slot 4 is cell 2; its tokens are first an INPUT at position 5.
    torch.testing.assert_close(moved.local[: job + 1, :5], base.local[: job + 1, :5])
    assert not torch.allclose(moved.local[job, 5:], base.local[job, 5:])
    torch.testing.assert_close(
        moved.action[0, :obs_of_frame],
        base.action[0, :obs_of_frame],
    )
    assert not torch.allclose(
        moved.action[0, obs_of_frame],
        base.action[0, obs_of_frame],
    )


def test_world_model_later_action_never_changes_earlier_logits() -> None:
    model = _tiny_world_model().eval()
    batch = _batch()
    act = int((batch.kind[0] == Kind.ACT).nonzero()[1, 0])
    action = batch.action.clone()
    action[0, act] = (action[0, act] + 1) % 43
    with torch.no_grad():
        base = model.logits(batch)
        moved = model.logits(_replace(batch, action=action))
    earlier_jobs = int((batch.job_at < act).sum())
    torch.testing.assert_close(moved.local[:earlier_jobs], base.local[:earlier_jobs])
    torch.testing.assert_close(moved.action[0, :act], base.action[0, :act])
    assert not torch.allclose(moved.local[earlier_jobs], base.local[earlier_jobs])


def test_plan_sizes_match_the_plan_parameter_counts() -> None:
    """The design's own sizes are the subject: each stack's blocks, at full width."""
    default = WorldModel.Config()
    config = default.copy_tree().finalize()
    assert isinstance(default.encoder, FrameEncoder.Config)
    assert isinstance(config.encoder, FrameEncoder.Config)
    counts = {
        "global": _blocks(default.transformer, config.transformer),
        "encoder": _blocks(default.encoder.stack, config.encoder.stack),
        "decoder": _blocks(default.decoder.stack, config.decoder.stack),
    }
    assert abs(counts["global"] / 283e6 - 1) < 0.005, counts
    assert abs(counts["encoder"] / 12.4e6 - 1) < 0.01, counts
    assert abs(counts["decoder"] / 16.6e6 - 1) < 0.01, counts


def test_decoder_block_cross_attends_to_memory() -> None:
    config = DecoderBlock.Config(channels_in=8)
    assert isinstance(config.cross_attn, Attention.Config)
    block = config.make()
    x = torch.randn(2, 3, 8)
    memory = torch.randn(2, 5, 8)
    out = block(x, memory=memory)
    assert not torch.allclose(block(x, memory=memory + 1), out)


# Eager CPU RMSNorm of a bfloat16 input under a float32 scale takes torch's
# unfused path and says so; compiled training decomposes the norm either way.
@pytest.mark.filterwarnings("ignore:Mismatch dtype between input and weight")
@pytest.mark.parametrize("cast", [False, True])
def test_local_blocks_run_on_a_residual_stream_of_the_autocast_dtype(
    cast: bool,
) -> None:
    model = _local_stream_model(cast=cast)
    seen = _record_block_dtypes(model)
    # Autocast leaves an embedding's float32 output alone, so without the cast
    # every local residual stream runs in float32.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(_batch())
    assert torch.isfinite(loss.loss)
    # The encoder block's input, then the decoder block's input and memory.
    assert seen == [torch.bfloat16 if cast else torch.float32] * 3


def test_an_autocast_stream_stays_float32_without_autocast() -> None:
    # Inference loads a trained model and runs without autocast.
    model = _local_stream_model(cast=True)
    seen = _record_block_dtypes(model)
    with torch.no_grad():
        loss = model(_batch())
    assert torch.isfinite(loss.loss)
    assert seen == [torch.float32] * 3


@pytest.mark.parametrize("grad", [True, False])
def test_decoder_block_checkpoints_only_when_a_backward_can_run(grad: bool) -> None:
    block = DecoderBlock.Config(channels_in=8, checkpoint=True).make()
    spy = Mock(wraps=checkpoint.checkpoint)
    with (
        patch("priml.baselines.craftax.world_model.model.checkpoint", spy),
        torch.set_grad_enabled(grad),
    ):
        block(torch.randn(2, 3, 8), memory=torch.randn(2, 5, 8))
    assert spy.call_count == int(grad)


@pytest.fixture(scope="module")
def stored_local_reference() -> tuple[
    PackedBatch,
    Tensor,
    dict[str, Tensor],
    list[int],
]:
    """Evaluate the independent stored-activation loss and gradients once."""
    batch = _batch(windows=1)
    stored = _local_model(layers=2, checkpoint=False)
    calls = _count_local_calls(stored)
    loss, grads = _loss_and_grads(stored, batch)
    return batch, loss, grads, calls


def test_checkpointed_local_blocks_recompute_with_equal_loss_and_gradients(
    stored_local_reference: tuple[PackedBatch, Tensor, dict[str, Tensor], list[int]],
) -> None:
    batch, loss, grads, stored_calls = stored_local_reference
    recomputed = _local_model(layers=2, checkpoint=True)
    recomputed_calls = _count_local_calls(recomputed)
    loss_recomputed, grads_recomputed = _loss_and_grads(recomputed, batch)
    # One call per block in forward; a checkpointed block runs again in backward.
    assert stored_calls == [1] * 4
    assert recomputed_calls == [2] * 4
    torch.testing.assert_close(loss_recomputed, loss, rtol=0, atol=0)
    assert grads_recomputed.keys() == grads.keys()
    for name, grad in grads.items():
        torch.testing.assert_close(grads_recomputed[name], grad, rtol=0, atol=0)


@pytest.fixture(scope="module")
def local_recompute_reference() -> tuple[
    PackedBatch,
    Tensor,
    dict[str, Tensor],
    list[int],
    Counter[str],
]:
    """Measure the independent full-recompute path with every local block retained."""
    batch = pack_windows(
        [[_segment(2, frames=2, starts=True, terminal=True, seed=1)]],
        t_g=5,
        s_max=1,
    )
    plain = _local_model(layers=2, checkpoint=True)
    calls = _count_local_calls(plain)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), _OpCounter() as ops:
        loss, grads = _loss_and_grads(plain, batch)
    return batch, loss, grads, calls, ops.counts


def test_recompute_keeping_attention_reruns_all_but_the_attention_kernels(
    local_recompute_reference: tuple[
        PackedBatch,
        Tensor,
        dict[str, Tensor],
        list[int],
        Counter[str],
    ],
) -> None:
    batch, loss, grads, calls, counts = local_recompute_reference
    kept = _local_model(layers=2, checkpoint=True, keeps_attention=True)
    calls_kept = _count_local_calls(kept)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), _OpCounter() as ops_kept:
        loss_kept, grads_kept = _loss_and_grads(kept, batch)
    # Both re-run every block's feed-forward in backward...
    assert calls == calls_kept == [2] * 4
    # ...but a kept block's attention kernels run once: the encoder's
    # self-attention and the decoder's self- and cross-attention, in 2 blocks each.
    kernel = "aten._scaled_dot_product_flash_attention_for_cpu.default"
    assert counts[kernel] - ops_kept.counts[kernel] == 2 * 1 + 2 * 2
    torch.testing.assert_close(loss_kept, loss, rtol=0, atol=0)
    assert grads_kept.keys() == grads.keys()
    for name, grad in grads.items():
        torch.testing.assert_close(grads_kept[name], grad, rtol=0, atol=0, msg=name)


@pytest.mark.compute_torch_compile
@pytest.mark.gpu_torch_cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("keeps_attention", [False, True])
def test_checkpointed_local_blocks_compile_fullgraph_to_the_eager_gradients(
    keeps_attention: bool,
) -> None:
    device = torch.device("cuda")
    batch = _batch().to(device)
    # One block a stack: Dynamo's trace grows with depth, and a second block
    # repeats the same checkpointed region (measured 4.1 s -> 3.3 s cold).
    stored = _local_model(layers=1, checkpoint=False).to(device)
    recomputed = _local_model(
        layers=1,
        checkpoint=True,
        keeps_attention=keeps_attention,
    ).to(device)
    torch.compiler.reset()
    try:
        compiled = torch.compile(recomputed, fullgraph=True, backend="aot_eager")
        loss_compiled, grads_compiled = _loss_and_grads(compiled, batch)
    finally:
        torch.compiler.reset()
    loss, grads = _loss_and_grads(stored, batch)
    torch.testing.assert_close(loss_compiled, loss, rtol=1e-6, atol=1e-6)
    for name, grad in grads.items():
        torch.testing.assert_close(
            grads_compiled[name],
            grad,
            rtol=1e-5,
            atol=1e-7,
            msg=name,
        )


# The eager world model is the cached build's copy: its reset draws every value anew.
@pytest.mark.parametrize(
    ("build", "eager_model"),
    [
        (_tiny_world_model_config, _tiny_world_model),
        (_tiny_language_model_config, lambda: _tiny_language_model_config().make()),
    ],
    ids=["world_model", "language_model"],
)
def test_meta_materialization_matches_eager_reset_bit_for_bit(
    build: Callable[[], WorldModel.Config | GlobalLanguageModel.Config],
    eager_model: Callable[[], WorldModel | GlobalLanguageModel],
) -> None:
    with torch.device("meta"):
        meta = build().make()
    torch.manual_seed(1)
    materialize_meta(meta, torch.device("cpu"))
    eager = eager_model()
    torch.manual_seed(1)
    eager.reset_parameters()
    expected = dict(named_meta_state(eager))
    for name, tensor in named_meta_state(meta):
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)


@pytest.mark.parametrize(
    "build",
    [_tiny_world_model_config, _tiny_language_model_config],
)
def test_meta_materialization_draws_the_plan_init(
    build: Callable[[], WorldModel.Config | GlobalLanguageModel.Config],
) -> None:
    with torch.device("meta"):
        model = build().make()
    torch.manual_seed(0)
    materialize_meta(model, torch.device("cpu"))
    norms = {
        f"{name}.weight"
        for name, module in model.named_modules()
        if isinstance(module, RMSNorm)
    }
    assert len(norms) > 4
    for name, parameter in model.named_parameters():
        if name in norms:
            assert bool((parameter == 1).all()), name
        else:
            tolerance = 0.2 if parameter.numel() >= 256 else 0.5
            assert abs(float(parameter.detach().std()) / 0.02 - 1) < tolerance, name


def test_action_is_scored_from_the_obs_position_never_the_act_position() -> None:
    model = _tiny_world_model()
    batch = _batch()
    local = _oracle_local(batch, frames=batch.job_next)
    uniform = torch.zeros(*batch.kind.shape, 43)
    # At each obs position, the spike sits on the action taken right after it.
    obs = uniform.clone()
    obs[:, :-1] = uniform[:, :-1].scatter(-1, batch.action[:, 1:, None].long(), 50.0)
    obs *= (batch.kind == Kind.OBS)[..., None]
    # At each act position, the spike sits on that position's own (input) action.
    act = uniform.scatter(-1, batch.action[..., None].long(), 50.0)
    act *= (batch.kind == Kind.ACT)[..., None]
    read_obs = model.loss(batch, WorldModelLogits(action=obs, local=local))
    read_act = model.loss(batch, WorldModelLogits(action=act, local=local))
    count = read_obs.count["action"]
    assert float(count) == 12
    assert float(read_obs.nll["action"]) == 0
    torch.testing.assert_close(read_act.nll["action"], count * math.log(43))


def test_each_job_is_scored_against_its_next_frame() -> None:
    model = _tiny_world_model()
    batch = _batch()
    action = torch.zeros(*batch.kind.shape, 43)
    # A terminal job has no next frame; its oracle names its current frame, which
    # scores nonzero only if the model wrongly scores a terminal job's frame.
    frames = torch.where(batch.job_next >= 0, batch.job_next, batch.job_memory)
    assert bool(((batch.job_next < 0) & (batch.job_memory > 0)).any())
    following = _oracle_local(batch, frames=frames)
    current = _oracle_local(batch, frames=batch.job_memory)
    right = model.loss(batch, WorldModelLogits(action=action, local=following))
    wrong = model.loss(batch, WorldModelLogits(action=action, local=current))
    for name in ("reward", "done", "board", "hud"):
        assert float(right.nll[name]) == 0, name
    assert float(wrong.nll["board"]) > 100
    assert float(wrong.nll["hud"]) > 100


def test_reward_and_done_are_scored_on_act_jobs_only() -> None:
    model = _tiny_world_model()
    batch = _batch()
    action = torch.zeros(*batch.kind.shape, 43)
    local = _oracle_local(batch, frames=batch.job_next)
    start = batch.job_is_start
    assert bool(start.any())
    assert bool((~start).any())
    # Rolling a prefix slot moves its spike off the target, onto another allowed ID.
    starts_wrong, acts_wrong = local.clone(), local.clone()
    starts_wrong[start, :2] = local[start, :2].roll(1, dims=-1)
    acts_wrong[~start, :2] = local[~start, :2].roll(1, dims=-1)
    ignored = model.loss(batch, WorldModelLogits(action=action, local=starts_wrong))
    scored = model.loss(batch, WorldModelLogits(action=action, local=acts_wrong))
    for name in ("reward", "done"):
        assert float(ignored.nll[name]) == 0, name
        assert float(scored.nll[name]) > 100, name
        assert float(scored.count[name]) == int((~start).sum()), name


def test_start_jobs_read_the_null_memory_not_a_frame() -> None:
    model = _tiny_world_model().eval()
    batch = _batch()
    start = batch.job_is_start
    # Reversing the frame order changes every frame, including frame 0, which a
    # null job's clamped index would otherwise gather.
    changed = _replace(batch, cells=batch.cells.flip(0), aux=batch.aux.flip(0))
    with torch.no_grad():
        base = model.logits(batch)
        moved = model.logits(changed)
    # Positions 0-2 read only c, reward, and done; later ones read next-frame slots.
    torch.testing.assert_close(moved.local[start, :3], base.local[start, :3])
    assert not torch.allclose(moved.local[~start, :3], base.local[~start, :3])


def test_start_jobs_are_fed_reward_zero_and_done_false() -> None:
    model = _tiny_world_model().eval()
    batch = _batch(windows=1)
    start = batch.job_is_start
    assert bool((batch.job_reward[start] == 0).all())
    assert not bool(batch.job_done[start].any())
    reward, done = batch.job_reward.clone(), batch.job_done.clone()
    reward[start], done[start] = 3, True
    with torch.no_grad():
        base = model.logits(batch)
        ignored = model.logits(_replace(batch, job_reward=reward, job_done=done))
        # The same jobs flagged as act jobs read their stored reward 0, done false.
        unflagged = model.logits(_replace(batch, job_is_start=torch.zeros_like(start)))
        reward[~start] += 1
        live = model.logits(_replace(batch, job_reward=reward))
    torch.testing.assert_close(ignored.local, base.local)
    torch.testing.assert_close(unflagged.local, base.local)
    assert not torch.allclose(live.local[~start, 2:], base.local[~start, 2:])


def test_other_segments_never_change_a_segments_logits() -> None:
    model = _tiny_world_model().eval()
    batch = _batch()
    mine = batch.segment == 1
    mine[1] = False
    jobs = mine.flatten()[batch.job_at.long()]
    frames = torch.cat(
        [batch.frame_of[mine], batch.job_next[jobs], batch.job_memory[jobs]],
    )
    others = torch.ones(len(batch.cells), dtype=torch.bool)
    others[frames[frames >= 0].long()] = False
    cells, aux = batch.cells.clone(), batch.aux.clone()
    cells[others], aux[others] = cells[others].flip(0), aux[others].flip(0)
    is_act = batch.kind == Kind.ACT
    action = torch.where(mine | ~is_act, batch.action, (batch.action + 1) % 43)
    reward = torch.where(jobs, batch.job_reward, batch.job_reward + 1)
    changed = _replace(batch, cells=cells, aux=aux, action=action, job_reward=reward)
    with torch.no_grad():
        base = model.logits(batch)
        moved = model.logits(changed)
    torch.testing.assert_close(moved.action[mine], base.action[mine])
    torch.testing.assert_close(moved.local[jobs], base.local[jobs])
    assert not torch.allclose(moved.action[~mine], base.action[~mine])
    assert not torch.allclose(moved.local[~jobs], base.local[~jobs])


def test_packed_segment_scores_like_the_segment_alone() -> None:
    model = _tiny_world_model().eval()
    packed = _batch()
    segment = _segment(4, frames=5, starts=True, terminal=False, seed=2)
    alone = pack_windows([[segment]], t_g=7, s_max=1)
    mine = packed.segment == 1
    mine[1] = False
    jobs = mine.flatten()[packed.job_at.long()]
    with torch.no_grad():
        full = model.logits(packed)
        expected = model.logits(alone)
    sliced = WorldModelLogits(action=full.action[mine][None], local=full.local[jobs])
    torch.testing.assert_close(sliced.action, expected.action)
    torch.testing.assert_close(sliced.local, expected.local)
    torch.testing.assert_close(
        model.loss(alone, sliced).loss,
        model.loss(alone, expected).loss,
    )


def test_global_positions_come_from_batch_pos() -> None:
    model = _tiny_world_model().eval()
    batch = _batch()
    with torch.no_grad():
        base = model.logits(batch)
        stretched = model.logits(_replace(batch, pos=batch.pos * 2))
    assert not torch.allclose(stretched.action, base.action)
    assert not torch.allclose(stretched.local, base.local)


def test_a_decoder_block_is_placed_and_traces() -> None:
    config = DecoderBlock.Config(channels_in=16)
    assert isinstance(config.ffn, SwiGLU.Config)
    config.ffn.channels_hidden = 32
    x = torch.randn(2, 3, 16, requires_grad=True)
    memory = torch.randn(2, 5, 16, requires_grad=True)
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    assert cost(config, x, keywords={"memory": memory}).params == params
    assert_forward_placed(module, (x, memory), _decoded)


def test_the_frame_encoder_is_placed_and_traces() -> None:
    config = FrameEncoder.Config(channels_in=16, num_slots=3)
    _tiny_local(config.stack)
    slots = torch.randn(2, 3, 16, requires_grad=True)
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    assert cost(config, slots).params == params
    assert_forward_placed(module, slots, _encoded)


def test_the_local_decoder_is_placed_and_traces() -> None:
    config = LocalDecoder.Config(channels_in=16, num_slots=3)
    _tiny_local(config.stack)
    x = torch.randn(2, 3, 16, requires_grad=True)
    memory = torch.randn(2, 5, 16, requires_grad=True)
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    traced = cost(
        config,
        x,
        keywords={"memory": memory, "has_memory": torch.tensor([True, False])},
    )
    assert traced.params == params
    assert_forward_placed(module, (x, memory), _decoded_jobs)


def test_the_global_stack_attention_and_encoder_block_are_placed_and_trace() -> None:
    """Each class the models only hold as a child, on its own."""
    stack = GlobalTransformer.Config()
    _tiny_global(stack, layers=1)
    attention = _first_block(stack.copy_tree().finalize()).attn
    assert isinstance(attention, VarlenAttention.Config)
    x = torch.randn(2, 3, 36, requires_grad=True)
    segments = {
        "positions": torch.arange(3).expand(2, 3),
        "cu_seqlens": row_cu_seqlens(2, 3, device=x.device),
    }
    for config in (stack, attention):
        module = config.make()
        params = sum(p.numel() for p in module.parameters())
        assert cost(config, x, keywords=segments).params == params
        assert_forward_placed(module, x, _one_segment_per_row)
    encoder = FrameEncoder.Config()
    encoder.channels_in = 16
    _tiny_local(encoder.stack)
    block = _first_block(encoder.copy_tree().finalize().stack)
    assert isinstance(block, EncoderBlock.Config)
    rows = torch.randn(2, 3, 16, requires_grad=True)
    module = block.make()
    params = sum(p.numel() for p in module.parameters())
    assert cost(block, rows).params == params
    assert_forward_placed(module, rows)


def test_the_language_model_is_placed_and_traces() -> None:
    config = _tiny_language_model_config()
    tokens = torch.randint(0, 32, (2, 5))
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    traced = cost(
        config,
        tokens,
        keywords={
            "positions": torch.arange(5).expand(2, 5),
            "cu_seqlens": row_cu_seqlens(2, 5, device=tokens.device),
        },
    )
    assert traced.params == params
    assert_forward_placed(module, tokens, _language_logits)


@pytest.mark.parametrize(
    ("board", "untied"),
    [(gathered_board, False), (multi_hot_board, True)],
    ids=["gathered_tied", "multi_hot_untied"],
)
def test_the_world_model_is_placed_and_traces(
    board: BoardEmbedding,
    untied: bool,
) -> None:
    config = _tiny_world_model_config()
    config.embed_board = board
    if untied:
        config.output_table = Embedding.Config()
    segment = _segment(2, frames=2, starts=True, terminal=True, seed=1)
    batch = pack_windows([[segment]], t_g=14, s_max=4)
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    register_packed_batch()
    assert cost(config, batch).params == params
    assert_forward_placed(module, batch.kind, partial(_packed_loss, batch=batch))


def test_a_decoder_block_must_keep_its_width() -> None:
    with pytest.raises(ValueError, match="must equal channels_out=12"):
        DecoderBlock.Config(channels_in=8, channels_out=12).make()


def test_a_decoder_block_needs_its_memory() -> None:
    block = DecoderBlock.Config(channels_in=8).make()
    with pytest.raises(ValueError, match="needs memory"):
        block(torch.randn(2, 3, 8))


def test_the_max_attention_logit_is_read_only_after_a_forward() -> None:
    torch.manual_seed(0)
    model = _tiny_language_model_config().make()
    with pytest.raises(ValueError, match=r"^Read it after a forward\.$"):
        model.transformer.max_attention_logit()


def test_the_default_global_block_is_the_designs_qwen3_block() -> None:
    block = GlobalTransformer.Config().block
    assert isinstance(block, TransformerBlock.Config)
    assert isinstance(block.ffn, SwiGLU.Config)
    assert block.ffn.channels_hidden == 3_072
    assert isinstance(block.attn, VarlenAttention.Config)
    assert isinstance(block.attn.rope, RoPE.Config)
    frequencies = block.attn.rope.frequencies
    assert isinstance(frequencies, HuggingFaceFrequencies.Config)
    assert frequencies.base == 500_000.0


def test_the_language_models_table_draws_from_its_configured_init() -> None:
    config = _tiny_language_model_config()
    config.init_weight = nn.init.ones_
    table = config.make().embedding.weight
    assert torch.equal(table, torch.ones_like(table))


def test_the_schema_tables_are_buffers_no_checkpoint_holds() -> None:
    """They are derived from the schema, so a checkpoint saved without them loads."""
    # Built here, not copied from the module's cached model: its constructor
    # registers them.
    module = _tiny_world_model_config().make()
    tables = {"cell_offsets", "cell_index", "scalar_rows", "scalar_allowed"}
    assert tables <= {name for name, _ in module.named_buffers()}
    assert not tables & module.state_dict().keys()


def test_a_schema_of_no_fields_or_slots_has_empty_integer_tables() -> None:
    empty = dataclasses.replace(
        small_schema(),
        cell_fields=(),
        scalar_names=(),
        scalar_ranges=(),
        prefix_names=(),
        prefix_ranges=(),
    )
    tables = schema_tables(empty)
    assert tables["cell_offsets"].dtype == tables["scalar_rows"].dtype == torch.long
    assert tables["cell_index"].dtype == torch.long
    assert tuple(tables["cell_index"].shape) == (0, 0)
    assert tuple(tables["scalar_rows"].shape) == (0,)


def test_each_action_is_scored_from_the_frame_before_it_and_nothing_else_is() -> None:
    model = _tiny_world_model()
    # `start`, obs, act, obs, act, then padding: an unfinished episode of 2 decisions.
    segment = _segment(2, frames=3, starts=True, terminal=False, seed=5)
    batch = pack_windows([[segment]], t_g=14, s_max=4)
    with torch.no_grad():
        _, scored = model.target_terms(batch, model.logits(batch))["action"]
    assert scored.nonzero().tolist() == [[0, 1], [0, 3]]


def test_the_last_column_targets_its_own_rows_first_action() -> None:
    """The last column is never scored, but its NLL rolls within its own row."""
    model = _tiny_world_model()
    batch = _batch()
    action = batch.action.clone()
    action[1, 0] = (action[0, 0] + 1) % 43
    batch = _replace(batch, action=action)
    with torch.no_grad():
        logits = model.logits(batch)
    value, _ = model.target_terms(batch, logits)["action"]
    expected = torch.nn.functional.cross_entropy(
        logits.action[:, -1],
        batch.action[:, 0].long(),
        reduction="none",
    )
    torch.testing.assert_close(value.nll[:, -1], expected)


def test_an_action_after_a_non_observation_is_not_scored() -> None:
    model = _tiny_world_model()
    batch = _batch()
    kind = batch.kind.clone()
    kind[0, 0], kind[0, 1] = Kind.START.value, Kind.ACT.value
    with torch.no_grad():
        logits = model.logits(batch)
    _, scored = model.target_terms(_replace(batch, kind=kind), logits)["action"]
    assert not scored[0, 0]


def test_reward_and_done_are_each_scored_from_their_own_slot() -> None:
    """Job 1 follows an action; another reward moves its reward's NLL alone."""
    model = _tiny_world_model()
    batch = _batch(windows=1)
    with torch.no_grad():
        logits = model.logits(batch)
    reward = batch.job_reward.clone()
    reward[1] += 1
    before = model.target_terms(batch, logits)
    after = model.target_terms(_replace(batch, job_reward=reward), logits)
    assert not torch.equal(after["reward"][0].nll[1], before["reward"][0].nll[1])
    assert torch.equal(after["done"][0].nll, before["done"][0].nll)


def test_a_decoder_block_adds_each_sublayers_output_to_its_stream() -> None:
    torch.manual_seed(0)
    config = DecoderBlock.Config()
    config.channels_in = 16
    assert isinstance(config.ffn, SwiGLU.Config)
    config.ffn.channels_hidden = 32
    block = config.make()
    outputs: list[Tensor] = []

    def keep_output(module: nn.Module, args: tuple[object, ...], out: Tensor) -> None:
        del module, args
        outputs.append(out)

    for sublayer in (block.attn, block.cross_attn, block.ffn):
        assert isinstance(sublayer, nn.Module)
        sublayer.register_forward_hook(keep_output)
    x = torch.randn(2, 3, 16)
    out = block(x, memory=torch.randn(2, 5, 16))
    attended, crossed, fed = outputs
    assert all(bool(output.any()) for output in outputs)
    assert torch.equal(out, x + attended + crossed + fed)


def test_a_checkpointed_block_asks_its_configured_policy_what_to_store() -> None:
    asked: list[str] = []

    def recompute_everything(
        ctx: SelectiveCheckpointContext,
        op: OpOverload,
        /,
        *args: object,
        **kwargs: object,
    ) -> CheckpointPolicy:
        del ctx, args, kwargs
        asked.append(str(op))
        return CheckpointPolicy.PREFER_RECOMPUTE

    encoder = FrameEncoder.Config()
    encoder.channels_in = 16
    encoding = _first_block(encoder.finalize().stack)
    assert isinstance(encoding, EncoderBlock.Config)
    decoding = DecoderBlock.Config()
    decoding.channels_in = 16
    for config in (encoding, decoding):
        config.checkpoint = True
        asked.clear()
        config.recompute_policy = recompute_everything
        block = config.make()
        x = torch.randn(2, 3, 16, requires_grad=True)
        block(x, memory=torch.randn(2, 5, 16))
        assert asked, type(block)


def test_keep_attention_stores_every_fused_attention_kernels_output() -> None:
    ctx = SelectiveCheckpointContext(is_recompute=False)
    aten = torch.ops.aten
    for kernel in (
        aten._scaled_dot_product_cudnn_attention.default,
        aten._scaled_dot_product_flash_attention.default,
        aten._scaled_dot_product_efficient_attention.default,
        aten._scaled_dot_product_flash_attention_for_cpu.default,
    ):
        assert keep_attention(ctx, kernel) is CheckpointPolicy.MUST_SAVE, kernel
    add = aten.add.Tensor
    assert keep_attention(ctx, add) is CheckpointPolicy.PREFER_RECOMPUTE


def test_a_world_model_needs_one_local_width() -> None:
    config = _tiny_world_model_config()
    config.decoder.channels_in = 8
    with pytest.raises(
        ValueError,
        match=r"^The encoder and decoder share one table, so one width\.$",
    ):
        config.make()


def test_a_world_model_refuses_a_local_prefix_it_cannot_score() -> None:
    config = _tiny_world_model_config()
    config.schema = dataclasses.replace(config.schema, prefix_names=("reward",))
    with pytest.raises(ValueError, match=r"Unsupported local prefix \('reward',\)"):
        config.make()


def test_a_schema_without_a_prefix_feeds_no_prefix_ids() -> None:
    batch = _batch()
    unprefixed = dataclasses.replace(small_schema(), prefix_names=(), prefix_ranges=())
    ids = prefix_ids(batch, schema=unprefixed, scalar_offset=number_id(0))
    assert ids.shape == (len(batch.job_at), 0)
    assert ids.dtype == torch.int64


def test_a_decoder_block_fills_only_the_widths_its_sublayers_left_unset() -> None:
    class Widths(nn.Module):
        """A sublayer that infers neither width from the other."""

        class Config(Fig["Widths"]):
            channels_in: int = -1
            """Input width."""

            channels_out: int = -1
            """Output width."""

        def __init__(self, config: Config) -> None:
            del config
            super().__init__()

        @override
        def forward(self, x: Tensor, /, *args: object, **kwargs: object) -> Tensor:
            del args, kwargs
            return x

        def reset_parameters(self) -> None:
            """Own no parameters."""

    config = DecoderBlock.Config()
    config.channels_in = 16
    unset, preset = Widths.Config(), Widths.Config()
    preset.channels_in = 6
    preset.channels_out = 10
    config.attn = unset
    config.ffn = preset
    config.finalize()
    assert (config.channels_out, unset.channels_in, unset.channels_out) == (16, 16, 16)
    assert (preset.channels_in, preset.channels_out) == (6, 10)


def test_the_global_rotary_spans_the_head_of_every_listed_block() -> None:
    config = GlobalTransformer.Config()
    _tiny_global(config, layers=2)
    template = config.block
    assert isinstance(template, TransformerBlock.Config)
    config.block = [template, template.copy_tree()]
    config.finalize()
    assert isinstance(config.block, list)
    for block in config.block:
        assert isinstance(block, TransformerBlock.Config)
        assert isinstance(block.attn, VarlenAttention.Config)
        assert isinstance(block.attn.rope, RoPE.Config)
        assert block.attn.rope.channels_head == 4


def _oracle_local(batch: PackedBatch, *, frames: Tensor) -> Tensor:
    """Return local logits spiking on each job's prefix and on ``frames``' tokens."""
    schema = small_schema()
    prefix = len(schema.prefix_names)
    board_end = prefix + schema.cell_slots
    jobs = torch.arange(len(frames))
    logits = torch.zeros(len(frames), schema.local_slots, schema.vocab_size)
    logits[jobs, 0, batch.job_reward.long() + number_id(0)] = 50.0
    logits[jobs, 1, batch.job_done.long() + done_id(done=False)] = 50.0
    frame = frames.clamp(min=0).long()
    offsets = torch.tensor([field.offset for field in schema.cell_fields])
    board = batch.cells[frame].long() + offsets
    logits[:, prefix:board_end] = logits[:, prefix:board_end].scatter(-1, board, 50.0)
    hud = batch.aux[frame, :, None].long() + number_id(0)
    logits[:, board_end:] = logits[:, board_end:].scatter(-1, hud, 50.0)
    return logits


def _local_model(
    *,
    layers: int,
    checkpoint: bool,
    keeps_attention: bool = False,
) -> WorldModel:
    """Return a tiny model with ``layers``-block local stacks, all checkpointed or none."""
    return copy.deepcopy(_seeded_local_model(layers, checkpoint, keeps_attention))


# As ``_seeded_tiny_world_model``: each test gets its own copy of one build.
@cache
def _seeded_local_model(
    layers: int,
    checkpoint: bool,
    keeps_attention: bool,
) -> WorldModel:
    config = _tiny_world_model_config()
    assert isinstance(config.encoder, FrameEncoder.Config)
    for stack in (config.encoder.stack, config.decoder.stack):
        stack.num_layers = layers
        assert isinstance(stack.block, (EncoderBlock.Config, DecoderBlock.Config))
        stack.block.checkpoint = checkpoint
        stack.block.recompute_policy = keep_attention if keeps_attention else None
    torch.manual_seed(0)
    return config.make()


class _OpCounter(TorchDispatchMode):
    """Count the aten ops that run, by name; a recompute's replayed outputs never do."""

    def __init__(self) -> None:
        super().__init__()
        self.counts: Counter[str] = Counter()

    @override
    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type[object], ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        del types
        self.counts[str(func)] += 1
        return func(*args, **(kwargs or {}))


# A pre-hook, because a recompute stops once it has every tensor backward needs, inside
# the feed-forward, before a forward hook would fire.
def _count_local_calls(model: WorldModel) -> list[int]:
    """Return per-local-block counts of feed-forward calls, updated as they happen."""
    calls: list[int] = []
    assert isinstance(model.encoder, FrameEncoder)
    for stack in (model.encoder.stack, model.decoder.stack):
        for block in stack.blocks:
            assert isinstance(block, TransformerBlock | DecoderBlock)
            assert isinstance(block.ffn, nn.Module)
            calls.append(0)
            block.ffn.register_forward_pre_hook(
                partial(_count_call, calls, len(calls) - 1),
            )
    return calls


def _count_call(calls: list[int], index: int, *hook_args: object) -> None:
    """Forward pre-hook: add one to ``calls[index]``."""
    del hook_args
    calls[index] += 1


def _local_stream_model(*, cast: bool) -> WorldModel:
    """Return the tiny world model, its local streams cast under autocast or not."""
    config = _tiny_world_model_config()
    assert isinstance(config.encoder, FrameEncoder.Config)
    stream = to_autocast_dtype if cast else None
    config.encoder.cast_stream = config.decoder.cast_stream = stream
    torch.manual_seed(0)
    return config.make()


def _record_block_dtypes(model: WorldModel) -> list[torch.dtype]:
    """Return a list the local blocks append their inputs' dtypes to."""
    seen: list[torch.dtype] = []
    assert isinstance(model.encoder, FrameEncoder)
    for stack in (model.encoder.stack, model.decoder.stack):
        for block in stack.blocks:
            block.register_forward_pre_hook(
                partial(_record_dtypes, seen),
                with_kwargs=True,
            )
    return seen


def _record_dtypes(
    seen: list[torch.dtype],
    module: nn.Module,
    args: tuple[Tensor, ...],
    kwargs: dict[str, object],
) -> None:
    """Forward pre-hook: record the block input's dtype and its memory's, if any."""
    del module
    seen.extend(
        value.dtype
        for value in (*args, kwargs.get("memory"))
        if isinstance(value, Tensor)
    )


def _loss_and_grads(
    model: Callable[[PackedBatch], object],
    batch: PackedBatch,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return the loss of ``batch`` and every parameter's gradient after its backward."""
    loss = model(batch)
    assert isinstance(loss, ModalityLoss)
    loss.loss.backward()
    assert isinstance(model, nn.Module)
    grads: dict[str, Tensor] = {}
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        grads[name.removeprefix("_orig_mod.")] = parameter.grad
    return loss.loss.detach(), grads


# The whole 312M-parameter model takes 0.4 s to build even on the meta device.
# The default stack broadcasts one template, so its blocks differ only in their depth
# index, which sizes nothing.
def _blocks(default: Transformer.Config, stack: Transformer.Config) -> int:
    """Return a stack's block parameters: one block on the meta device, times its depth."""
    assert not isinstance(default.block, list)
    assert isinstance(stack.block, list)
    with torch.device("meta"):
        block = stack.block[0].make()
    assert isinstance(block, nn.Module)
    return stack.num_layers * sum(p.numel() for p in block.parameters())


def _replace(batch: PackedBatch, **tensors: Tensor) -> PackedBatch:
    """Return ``batch`` with some tensors swapped."""
    fields = {name: getattr(batch, name) for name in PackedBatch.__dataclass_fields__}
    return PackedBatch(**(fields | tensors))


def _decoded(model: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
    """Run a decoder block on ``(x, memory)``."""
    assert isinstance(model, DecoderBlock)
    x, memory = inputs
    return model(x, memory=memory)


def _encoded(model: nn.Module, slots: Tensor) -> Tensor:
    """Sum both of a frame encoder's outputs, so backward reaches every product."""
    assert isinstance(model, FrameEncoder)
    pooled, memory = model(slots)
    return pooled.sum() + memory.sum()


def _decoded_jobs(model: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
    """Run a local decoder on ``(inputs, memory)``, the second job reading the null."""
    assert isinstance(model, LocalDecoder)
    x, memory = inputs
    has_memory = torch.tensor([True, False], device=x.device)
    return model(x, memory=memory, has_memory=has_memory)


def _first_block(stack: Transformer.Config) -> TransformerBlock.Config:
    """Return a finalized stack's first block, at priml's block class."""
    block = stack.block[0] if isinstance(stack.block, list) else stack.block
    assert isinstance(block, TransformerBlock.Config)
    return block


def _one_segment_per_row(model: nn.Module, x: Tensor) -> Tensor:
    """Run a varlen module on ``[rows, length, C]`` inputs, one segment per row."""
    assert isinstance(model, GlobalTransformer | VarlenAttention)
    rows, length = x.shape[:2]
    return model(
        x,
        positions=torch.arange(length, device=x.device).expand(rows, length),
        cu_seqlens=row_cu_seqlens(rows, length, device=x.device),
    )


def _language_logits(model: nn.Module, tokens: Tensor) -> Tensor:
    """Run the language model on one segment per row."""
    assert isinstance(model, GlobalLanguageModel)
    rows, length = tokens.shape
    positions = torch.arange(length).expand(rows, length)
    return model(
        tokens,
        positions=positions,
        cu_seqlens=row_cu_seqlens(rows, length, device=tokens.device),
    )


def _packed_loss(model: nn.Module, inputs: Tensor, *, batch: PackedBatch) -> Tensor:
    """Return ``model``'s loss on ``batch``, moved to where ``inputs`` lives."""
    assert isinstance(model, WorldModel)
    return model(batch.to(inputs.device)).loss


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
