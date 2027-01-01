"""Actual Qwen3 checkpoints, one layer and full depth, compared on the GPU."""

from pathlib import Path

import logging

from treekle import from_plain

import pytest
import torch

from priml import hub
from priml.model.attention.attention import Attention
from priml.model.attention.kernel import SdpaNaive
from priml.model.attention.rope import RoPE
from priml.model.state_dict import remap_hf_state_dict
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.mmdit_graft_test import (
    _assert_transferred,
    _language_only_masks,
)
from priml.model.transformer.qwen3 import Qwen3
from priml.model.transformer.qwen3_mmdit_graft import Qwen3MMDiTGraft
from priml.testing.bfb import host_agnostic_numerics


logger = logging.getLogger(__name__)


@pytest.mark.gpu_torch_cuda
@pytest.mark.network_huggingface
def test_one_layer_pretrained_qwen3_graft(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the real-checkpoint memory test")
    pytest.importorskip("transformers")
    from transformers.models.auto.configuration_auto import (  # noqa: PLC0415 -- The optional Transformers dependency is loaded only in these tests.
        AutoConfig,
    )

    repo = "Qwen/Qwen3-0.6B"
    hf_config = AutoConfig.from_pretrained(repo)
    hf_config.num_hidden_layers = 1
    # ``PretrainedConfig`` resolves model fields through ``__getattribute__``,
    # so the checker sees no ``layer_types``; read it through ``to_dict``.
    layer_types = from_plain(
        from_plain(hf_config.to_dict(), dict[str, object])["layer_types"],
        list[str],
    )
    hf_config.layer_types = layer_types[:1]
    config = Qwen3.Config.from_hf(from_plain(hf_config.to_dict(), dict[str, object]))
    assert isinstance(config.block, TransformerBlock.Config)
    assert isinstance(config.block.attn, Attention.Config)
    config.block.attn.attn_kernel = SdpaNaive.Config()
    pretrained = hub.load_transformers_model(
        repo,
        "AutoModelForCausalLM",
        config=hf_config,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    # Built on meta: the pretrained weights replace every parameter, so a
    # random init of the 155M-parameter embedding would only be overwritten.
    with torch.device("meta"):
        source = config.make()
    for module in source.modules():
        if isinstance(module, RoPE):
            module.to_empty(device="cpu")
    source.load_state_dict(
        remap_hf_state_dict(pretrained.state_dict(), config.finalized()),
        strict=True,
        assign=True,
    )
    checkpoint = tmp_path / "checkpoint"
    pretrained.save_pretrained(checkpoint)
    del pretrained
    source = source.cuda().eval()
    graft = Qwen3MMDiTGraft.load(checkpoint, device="cuda", dtype=torch.float32).eval()
    for block in graft.blocks:
        block.attn.attn_kernel = SdpaNaive.Config().make()
    _assert_transferred(source, graft)
    tokens = torch.tensor([[1, 2, 3], [4, 5, 6]], device="cuda")
    other = torch.randn(2, 3, config.channels_in, device="cuda")
    # A mask is [..., S_i, sum(S_j)]; one stream makes it square.
    mask = torch.cat(
        (
            torch.full((3, 3), float("-inf"), device="cuda").triu(1),
            torch.full((3, 3), float("-inf"), device="cuda"),
        ),
        -1,
    )
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), host_agnostic_numerics():
        expected = source(tokens)
        actual, outputs = graft(tokens, [other], attn_mask=[mask, None])
        assert torch.equal(actual, expected)
        assert torch.count_nonzero(actual) > 0
        assert outputs[0].shape == other.shape
    peak = torch.cuda.max_memory_allocated()
    logger.info(
        "Qwen3 checkpoint=%s, retained_layers=1, width=%s, peak_cuda_bytes=%s",
        repo,
        config.channels_in,
        peak,
    )
    assert peak < 8 * 1024**3


@pytest.mark.gpu_torch_cuda
@pytest.mark.network_huggingface
def test_full_depth_pretrained_qwen3_graft() -> None:
    """Compare every layer of the real checkpoint in its own bfloat16."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the real-checkpoint parity test")
    pytest.importorskip("transformers")
    repo = "Qwen/Qwen3-0.6B"
    torch.cuda.reset_peak_memory_stats()
    source = Qwen3.load(repo, device="cuda", dtype=torch.bfloat16).eval()
    graft = Qwen3MMDiTGraft.load(repo, device="cuda", dtype=torch.bfloat16).eval()
    for block in source.blocks:
        assert isinstance(block, TransformerBlock)
        assert isinstance(block.attn, Attention)
        block.attn.attn_kernel = SdpaNaive.Config().make()
    for block in graft.blocks:
        block.attn.attn_kernel = SdpaNaive.Config().make()
    assert len(graft.blocks) == source.num_layers
    assert source.num_layers == 28
    _assert_transferred(source, graft=graft)
    tokens = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], device="cuda")
    other = torch.randn(2, 3, source.channels_in, device="cuda", dtype=torch.bfloat16)
    masks = _language_only_masks(5, modality=3, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), host_agnostic_numerics():
        expected = source(tokens)
        actual, outputs = graft(tokens, [other], attn_mask=masks)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)
    assert torch.count_nonzero(actual) > 0
    assert outputs[0].shape == other.shape
    peak = torch.cuda.max_memory_allocated()
    logger.info(
        "Qwen3 checkpoint=%s, retained_layers=%s, width=%s, peak_cuda_bytes=%s",
        repo,
        source.num_layers,
        source.channels_in,
        peak,
    )
    assert peak < 8 * 1024**3


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
