"""Tests for one native Qwen3.5 DPPO update."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override

import json
import shutil

from torch import Tensor, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from treekle import from_plain, json_loads

import pytest
import torch
import torch.distributed as dist

from priml import hub
from priml.baselines.tmax import train_step
from priml.baselines.tmax.scoring import (
    ScoringLinear,
    ScoringTiedLinear,
    response_logprobs,
)
from priml.baselines.tmax.train_step import (
    TMaxDPPOTrainStep,
    _cluster_attention,
    _global_token_count,
    _hf_projection_order,
    _merge_results,
    _row_metrics,
    _row_response_tokens,
    _rows,
    _scoring_head,
    _update_token_count,
    qwen35_4b_config,
    tiny_qwen35_config,
)
from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.kernel import Sdpa, SdpaNaive
from priml.model.linear import Linear
from priml.model.norm import RMSNorm
from priml.model.special import TiedLinear
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.qwen3_5 import Qwen35
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.qwen3_5 import hf_config, native_qwen35_config
from priml.train import hf_export, parallelism
from priml.train.grad_clip import GlobalNormClip
from priml.train.hf_export import HfExport
from priml.train.parallelism import FullySharded, NoParallel


_CWD: Final[Path] = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from collections.abc import Mapping

    from priml.baselines.tmax.scoring import LogitModel
    from priml.train.custom_types import TrainStepOutput


_TESTDATA: Final = _CWD / "testdata"


def _batch() -> dict[str, object]:
    """Build one small packed batch for train-step tests."""
    return {
        "query_responses": torch.tensor([1, 2, 3, 4, 5, 6]),
        "attention_mask": torch.ones(6, dtype=torch.long),
        "position_ids": torch.arange(6),
        "response_mask": torch.tensor([0, 0, 0, 1, 1, 1]),
        "prompt_mask": torch.tensor([1, 1, 1, 0, 0, 0]),
        "rollout_sample_ids": torch.zeros(6, dtype=torch.long),
        "model_steps": torch.zeros(6, dtype=torch.long),
        "vllm_logprobs": torch.tensor([float("nan")] * 3 + [-3.0] * 3),
        "advantages": torch.tensor([0.0, 0.0, 0.0, 1.0, -1.0, 0.5]),
    }


def _row(*, prompt: int, response: int, logprob: float = -0.5) -> dict[str, object]:
    """One packed single-segment row with a uniform positive advantage."""
    total = prompt + response
    return {
        "query_responses": torch.arange(1, total + 1),
        "attention_mask": torch.ones(total, dtype=torch.long),
        "position_ids": torch.arange(total),
        "response_mask": torch.tensor([0] * prompt + [1] * response, dtype=torch.long),
        "prompt_mask": torch.tensor([1] * prompt + [0] * response, dtype=torch.long),
        "rollout_sample_ids": torch.zeros(total, dtype=torch.long),
        "model_steps": torch.zeros(total, dtype=torch.long),
        "vllm_logprobs": torch.tensor([float("nan")] * prompt + [logprob] * response),
        "advantages": torch.tensor([0.0] * prompt + [1.0] * response),
    }


def _step() -> TMaxDPPOTrainStep:
    """Build a deterministic CPU step over the tiny shared Qwen3.5 fixture."""
    torch.manual_seed(0)
    config = TMaxDPPOTrainStep.Config()
    config.model = tiny_qwen35_config()
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    config.clip = GlobalNormClip.Config()
    return config.make()


def test_native_qwen_dppo_update_changes_parameters() -> None:
    """Produce a finite loss, advance the step, and update model weights."""
    step = _step()
    before = next(step.model.parameters()).detach().clone()
    result = step.train_step(**step.preprocess_batch(_batch()))
    assert result["loss"].ndim == 0
    assert step.global_step == 1
    assert torch.isfinite(result["loss"])
    tokens = cast(Tensor, _row_metrics(result)["response_tokens"])
    assert tokens == 3.0
    assert tokens.dtype == result["loss"].dtype
    assert not torch.equal(before, next(step.model.parameters()).detach())


def test_multi_row_loss_is_one_global_token_mean() -> None:
    """Average a multi-row loss over all response tokens in the update."""
    step = _step()
    first = _row(prompt=3, response=3)
    second = _row(prompt=2, response=2, logprob=-0.25)
    together = step.train_loss(rows=(first, second), response_token_count=5.0)
    first_alone = step.train_loss(rows=(first,), response_token_count=5.0)
    second_alone = step.train_loss(rows=(second,), response_token_count=5.0)
    torch.testing.assert_close(
        together["loss"],
        first_alone["loss"] + second_alone["loss"],
        rtol=0.0,
        atol=0.0,
    )
    assert cast(Tensor, _row_metrics(together)["response_tokens"]) == 5.0
    # Every row reports its SHARE of the update's global token mean, so the
    # merge sums the shares -- averaging row means would shrink the number
    # (float32 sums in a different order, hence the tolerance).
    torch.testing.assert_close(
        cast(Tensor, _row_metrics(together)["ratio_mean"]),
        cast(Tensor, _row_metrics(first_alone)["ratio_mean"])
        + cast(Tensor, _row_metrics(second_alone)["ratio_mean"]),
        rtol=1e-6,
        atol=0.0,
    )


def test_per_row_backward_matches_one_summed_backward() -> None:
    """Match one batched update with per-row backward calls and one step."""
    first = _row(prompt=3, response=3)
    second = _row(prompt=2, response=2, logprob=-0.25)
    batched = _step()
    sequential = _step()
    batched.train_step(
        **batched.preprocess_batch(
            {"rows": (first, second), "response_token_count": 5.0},
        ),
    )
    for row in (first, second):
        alone = sequential.train_loss(
            **sequential.preprocess_batch(
                {"rows": (row,), "response_token_count": 5.0},
            ),
        )
        alone["loss"].backward()
    sequential.step()
    for batched_param, sequential_param in zip(
        batched.model.parameters(),
        sequential.model.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(
            batched_param.detach(),
            sequential_param.detach(),
            rtol=0.0,
            atol=0.0,
        )


def test_microbatch_accumulation_is_rejected() -> None:
    """Reject gradient accumulation because each batch is one full update."""
    config = TMaxDPPOTrainStep.Config()
    config.accumulate_grad_batches = 2
    with pytest.raises(ValueError, match="accumulate_grad_batches"):
        config.make()


def test_checkpoint_metadata_failures_are_loud(tmp_path: Path) -> None:
    """Report distinct errors for invalid checkpoint metadata."""
    config = TMaxDPPOTrainStep.Config()
    config.model_path = tmp_path
    with pytest.raises(FileNotFoundError, match="config not found"):
        config.make()

    (tmp_path / "config.json").write_text("[]", encoding="utf-8")
    with pytest.raises(TypeError, match="object"):
        config.make()

    (tmp_path / "config.json").write_text(json.dumps(hf_config()), encoding="utf-8")
    with pytest.raises(ValueError, match="pad_token_id"):
        config.make()


def test_pad_id_defaults_to_zero_without_a_checkpoint() -> None:
    """Use padding id zero for the checkpoint-free smoke model."""
    assert _step().pad_token_id == 0


def test_the_smoke_model_is_the_hf_parity_fixture() -> None:
    """The step builds exactly the architecture priml's HF parity tests pin.

    ``qwen3_5_hf_test`` proves the native class reproduces Hugging Face Qwen3.5
    -- which is the model the released trainer runs -- bit for bit on logits and
    gradients, but only for the config it builds there. Asserting the identity
    is what transfers that evidence to this training step, gate/up projection
    order included, instead of relying on the two merely looking similar. The
    label-scoring head is the one difference; unscored it projects the same.
    """
    expected = native_qwen35_config()
    assert isinstance(expected.proj_out, Linear.Config)
    expected.proj_out = ScoringLinear.Config().update(expected.proj_out)
    # The prefix names an export's weights; it computes nothing.
    expected.hf.prefix = "model."
    assert tiny_qwen35_config().pformat() == expected.pformat()


def test_the_hf_projection_order_refuses_a_tree_it_cannot_reach() -> None:
    """A required guard, not a nicety: skipping a block trains the wrong order."""
    with pytest.raises(TypeError, match="explicit block list"):
        _hf_projection_order(Qwen35.Config())

    template = Qwen35.Config()
    template.block = [SwiGLU.Config()]
    with pytest.raises(TypeError, match="TransformerBlock configs"):
        _hf_projection_order(template)

    template = Qwen35.Config()
    block = TransformerBlock.Config()
    # Type-valid but not a SwiGLU: exactly the case the third guard exists for.
    block.ffn = RMSNorm.Config()
    template.block = [block]
    with pytest.raises(TypeError, match="SwiGLU feed-forward blocks"):
        _hf_projection_order(template)


def test_the_scoring_head_refuses_a_head_it_cannot_score_through() -> None:
    """Only a linear head has the weight chunked fp32 scoring projects with."""
    with pytest.raises(TypeError, match="linear head"):
        _scoring_head(Qwen35.Config())


def test_the_scoring_head_borrows_the_module_the_tied_head_named() -> None:
    config = Qwen35.Config()
    config.proj_out = TiedLinear.Config(tied="somewhere")
    head = _scoring_head(config).proj_out
    assert isinstance(head, ScoringTiedLinear.Config)
    assert head.tied == "somewhere"


def test_temperature_must_be_positive() -> None:
    """Reject a non-positive scoring temperature."""
    config = TMaxDPPOTrainStep.Config()
    config.temperature = 0.0
    with pytest.raises(ValueError, match="temperature"):
        config.make()


def test_the_cluster_recipe_fuses_full_attention() -> None:
    """A 67,584-token row cannot be scored with a dense score tensor.

    ``SdpaNaive`` materializes ``q @ k^T``, which for Qwen3.5-4B's 32 heads over
    a full-length packed row is ~145 GB in bfloat16 -- the released launcher
    therefore runs the fused flash backend its own ``detect_attn_implementation``
    selects. The cluster path must not inherit the eager-equivalent default that
    the CPU parity goldens pin.
    """
    config = _cluster_attention(Qwen35.Config.from_hf(hf_config()))
    assert isinstance(config.block, list)
    kernels = [
        block.attn.attn_kernel
        for block in config.block
        if isinstance(block, TransformerBlock.Config)
        and isinstance(block.attn, GatedAttention.Config)
    ]
    assert kernels, "the fixture must carry a full-attention block"
    assert all(isinstance(kernel, Sdpa.Config) for kernel in kernels)


def test_a_tied_embedding_scores_through_the_tied_head() -> None:
    tied = tiny_qwen35_config(tie_word_embeddings=True)
    untied = tiny_qwen35_config()
    assert isinstance(tied.proj_out, ScoringTiedLinear.Config)
    assert isinstance(untied.proj_out, ScoringLinear.Config)


def test_the_released_4b_recipe_is_tied_scored_and_fused() -> None:
    config = qwen35_4b_config()
    assert isinstance(config.proj_out, ScoringTiedLinear.Config)
    assert isinstance(config.block, list)
    assert len(config.block) == 32
    kernels = [
        block.attn.attn_kernel
        for block in config.block
        if isinstance(block, TransformerBlock.Config)
        and isinstance(block.attn, GatedAttention.Config)
    ]
    assert len(kernels) == 8
    assert all(isinstance(kernel, Sdpa.Config) for kernel in kernels)
    for block in config.block:
        assert isinstance(block, TransformerBlock.Config)
        assert isinstance(block.ffn, SwiGLU.Config)
        assert block.ffn.split_gate_projection


def test_the_eager_parity_paths_keep_the_naive_kernel() -> None:
    """The HF parity evidence was generated against eager attention, so it stays."""
    config = tiny_qwen35_config()
    assert isinstance(config.block, list)
    for block in config.block:
        assert isinstance(block, TransformerBlock.Config)
        if isinstance(block.attn, GatedAttention.Config):
            assert isinstance(block.attn.attn_kernel, SdpaNaive.Config)


def test_the_cluster_attention_refuses_a_tree_it_cannot_reach() -> None:
    """Reject attention fusion for a model without explicit blocks."""
    with pytest.raises(TypeError, match="explicit block list"):
        _cluster_attention(Qwen35.Config())

    template = Qwen35.Config()
    template.block = [SwiGLU.Config()]
    with pytest.raises(TypeError, match="TransformerBlock configs"):
        _cluster_attention(template)


def test_a_staged_checkpoint_scores_on_the_fused_kernel(tmp_path: Path) -> None:
    """The checkpoint defines the cluster recipe; the built policy is fused."""
    source = _staged_tiny_checkpoint(tmp_path / "source")
    config = TMaxDPPOTrainStep.Config()
    config.model_path = source
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    step = config.make()
    kernels = [
        module.attn_kernel
        for module in step.model.modules()
        if isinstance(module, GatedAttention)
    ]
    assert kernels, "the fixture must build a full-attention block"
    assert all(isinstance(kernel, Sdpa) for kernel in kernels)


def test_divergence_threshold_must_be_positive() -> None:
    """Reject a non-positive trust-region threshold."""
    config = TMaxDPPOTrainStep.Config()
    config.divergence_threshold = 0.0
    with pytest.raises(ValueError, match="divergence threshold"):
        config.make()


def test_a_negative_pad_token_id_is_refused() -> None:
    """Reject a negative padding token id."""
    config = TMaxDPPOTrainStep.Config()
    config.pad_token_id = -1
    with pytest.raises(ValueError, match="pad_token_id"):
        config.make()


def test_pad_token_id_zero_may_be_set_explicitly() -> None:
    config = TMaxDPPOTrainStep.Config()
    config.parallelism = NoParallel.Config(device="cpu")
    config.pad_token_id = 0
    assert config.make().pad_token_id == 0


def test_a_staged_checkpoint_owns_the_architecture_and_pad_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """exp000's checkpoint is the source of truth for the model and the pad id."""
    metadata = {**hf_config(), "pad_token_id": 7}
    (tmp_path / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
    architecture = Qwen35.Config.from_hf(metadata)

    def load(*_args: object, **_kwargs: object) -> Qwen35:
        """Return the small model used to test checkpoint adoption."""
        return architecture.make()

    monkeypatch.setattr("priml.baselines.tmax.train_step.Qwen35.load", load)
    config = TMaxDPPOTrainStep.Config()
    config.model_path = tmp_path
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    assert config.make().pad_token_id == 7


def test_a_declared_architecture_must_match_the_staged_checkpoint(
    tmp_path: Path,
) -> None:
    """Reject a declared model that differs from the staged checkpoint."""
    source = _staged_tiny_checkpoint(tmp_path / "source")
    config = TMaxDPPOTrainStep.Config()
    config.model_path = source
    config.model = tiny_qwen35_config(hidden_size=8)
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    with pytest.raises(ValueError, match=r"does not match step\.model"):
        config.make()


def test_a_declared_architecture_that_matches_the_checkpoint_is_accepted(
    tmp_path: Path,
) -> None:
    source = _staged_tiny_checkpoint(tmp_path / "source", hidden_size=8)
    config = TMaxDPPOTrainStep.Config()
    config.model_path = source
    config.model = _cluster_attention(tiny_qwen35_config(hidden_size=8))
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    assert config.make().hf_source == source


def test_a_multimodal_checkpoint_drops_its_vision_weights(
    tmp_path: Path,
    shared_tiny_checkpoint: Path,
) -> None:
    """The released 4B source wraps the text model together with a vision tower."""
    metadata, weights = hub.load_hf_checkpoint(shared_tiny_checkpoint)
    source = tmp_path / "multimodal"
    hub.save_hf_checkpoint(
        source,
        metadata,
        {**weights, "model.visual.proj.weight": torch.ones(2, 3)},
    )
    config = TMaxDPPOTrainStep.Config()
    config.model_path = source
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    assert config.make().hf_state_dict().keys() == weights.keys()


def test_an_empty_model_path_means_no_checkpoint() -> None:
    config = TMaxDPPOTrainStep.Config()
    config.model_path = ""
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    assert config.make().hf_source is None


def _staged_tiny_checkpoint(
    root: Path,
    *,
    hidden_size: int = 16,
    vocab_size: int = 32,
    num_hidden_layers: int = 2,
) -> Path:
    """Stage a tiny source checkpoint: config, safetensors weights, tokenizer."""
    torch.manual_seed(0)
    layer_types = from_plain(hf_config()["layer_types"], list[str])
    metadata: dict[str, object] = {
        **hf_config(),
        "vocab_size": vocab_size,
        "num_hidden_layers": num_hidden_layers,
        "layer_types": layer_types[:num_hidden_layers],
        "hidden_size": hidden_size,
        "intermediate_size": hidden_size * 3 // 2,
        "head_dim": hidden_size // 2,
        "linear_key_head_dim": hidden_size // 4,
        "linear_value_head_dim": hidden_size // 4,
        "pad_token_id": 7,
    }
    architecture = Qwen35.Config.from_hf(metadata)
    model = architecture.make()
    architecture.hf.prefix = "model."
    hub.save_hf_checkpoint(
        root,
        metadata,
        architecture.hf.make().export(model.state_dict(), architecture),
    )
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def shared_tiny_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Stage the identical small source shared by checkpoint-path tests."""
    return _staged_tiny_checkpoint(
        tmp_path_factory.mktemp("tmax-checkpoint") / "source",
        hidden_size=8,
        vocab_size=8,
        num_hidden_layers=1,
    )


def test_full_checkpoint_loads_into_fully_sharded_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shared_tiny_checkpoint: Path,
) -> None:
    """Rebuild a full checkpoint through an FSDP-sharded model."""
    checkpoint = shared_tiny_checkpoint
    dist.init_process_group(
        backend="gloo",
        init_method=(tmp_path / "gloo-rendezvous").resolve().as_uri(),
        rank=0,
        world_size=1,
    )
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))
        monkeypatch.setattr(parallelism, "global_device_mesh", lambda: mesh)
        config = TMaxDPPOTrainStep.Config()
        config.model_path = checkpoint
        config.parallelism = FullySharded.Config()
        config.dtype_autocast = None
        step = config.make()
        assert isinstance(next(step.model.parameters()), DTensor)
        actual = step.hf_state_dict()
    finally:
        dist.destroy_process_group()
    _, expected = hub.load_hf_checkpoint(checkpoint)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert torch.equal(actual[name], value), name


def test_export_round_trips_the_trained_weights(
    tmp_path: Path,
    shared_tiny_checkpoint: Path,
) -> None:
    """The exported checkpoint is the staged format with the trained weights."""
    source = shutil.copytree(shared_tiny_checkpoint, tmp_path / "source")
    (source / "generation_config.json").write_text("{}", encoding="utf-8")
    (source / "README.md").write_text("not part of the export", encoding="utf-8")
    config = TMaxDPPOTrainStep.Config()
    config.model_path = source
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    step = config.make()

    # Move the policy off its initialization so the export is proven to read
    # the CURRENT weights, not the staged ones it was built from.
    parameter = next(step.model.parameters())
    with torch.no_grad():
        parameter.add_(1.0)
    _export(step, tmp_path / "export")

    reloaded = Qwen35.load(tmp_path / "export")
    for name, value in step.model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[name], value)
    written = json_loads(
        (tmp_path / "export" / "config.json").read_text(encoding="utf-8"),
        dict[str, object],
    )
    assert written == {
        **hf_config(),
        "vocab_size": 8,
        "num_hidden_layers": 1,
        "layer_types": ["linear_attention"],
        "hidden_size": 8,
        "intermediate_size": 12,
        "head_dim": 4,
        "linear_key_head_dim": 2,
        "linear_value_head_dim": 2,
        "pad_token_id": 7,
    }
    assert (tmp_path / "export" / "tokenizer.json").is_file()
    assert (tmp_path / "export" / "generation_config.json").is_file()
    assert not (tmp_path / "export" / "README.md").exists()


def test_export_needs_the_staged_source(tmp_path: Path) -> None:
    """A checkpoint-free smoke model has no config or tokenizer to carry."""
    step = _step()
    assert step.hf_source is None
    with pytest.raises(ValueError, match="model_path"):
        step.hf_config()
    with pytest.raises(ValueError, match="source checkpoint"):
        _export(step, tmp_path / "export")


def _export(step: TMaxDPPOTrainStep, directory: Path) -> None:
    """Write ``step`` with the default export, as the end of training would."""
    export = HfExport.Config()
    export.working_dir = directory
    export.make().save(_Loop(step=step), step.global_step)


@dataclass(slots=True, kw_only=True)
class _Loop:
    """A checkpointable training loop as the export reads it: its train step."""

    step: TMaxDPPOTrainStep

    def state_dict(self) -> dict[str, object]:
        return {}

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        del state_dict


def _staged_step(tmp_path: Path) -> TMaxDPPOTrainStep:
    config = TMaxDPPOTrainStep.Config()
    config.model_path = _staged_tiny_checkpoint(tmp_path / "source")
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    return config.make()


def test_export_writes_only_on_rank_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rank gathers the policy; only rank zero writes the directory."""
    step = _staged_step(tmp_path)
    monkeypatch.setattr(hf_export, "is_rank_zero", lambda: False)
    _export(step, tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_export_refuses_a_wrapper_without_a_text_config(tmp_path: Path) -> None:
    step = _staged_step(tmp_path)
    assert step._checkpoint_metadata is not None
    step._checkpoint_metadata["text_config"] = "not a mapping"
    with pytest.raises(TypeError, match="no text_config"):
        _export(step, tmp_path / "export")


@pytest.mark.parametrize(
    ("tokenizer_config", "match"),
    [
        ("{not json", "could not be read"),
        ("[]", "could not be read"),
        ("{}", "no pad token with a resolvable id"),
        ('{"pad_token": {"content": "<pad>"}}', "no pad token with a resolvable id"),
    ],
)
def test_the_staged_tokenizer_must_resolve_a_pad_id(
    tmp_path: Path,
    tokenizer_config: str,
    match: str,
) -> None:
    (tmp_path / "tokenizer_config.json").write_text(tokenizer_config, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        train_step._tokenizer_pad_token_id(tmp_path)


def test_the_pad_token_may_be_an_added_token_record(tmp_path: Path) -> None:
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "pad_token": {"content": "<pad>"},
                "added_tokens_decoder": {"7": {"content": "<pad>"}},
            },
        ),
        encoding="utf-8",
    )
    assert train_step._tokenizer_pad_token_id(tmp_path) == 7


def test_export_derives_the_text_only_config(
    tmp_path: Path,
    shared_tiny_checkpoint: Path,
) -> None:
    """The released multimodal source exports as the text model upstream saves.

    Upstream's trainer holds the text model ``AutoModelForCausalLM`` maps the
    conditional-generation config onto (``Qwen3_5ForCausalLM``, which drops
    the vision tower at load), and that model's own ``save_pretrained`` writes
    the extracted text config. The export carries that config rather than
    refusing the real source checkpoint after the run that produced it.
    """
    source = shared_tiny_checkpoint
    config = TMaxDPPOTrainStep.Config()
    config.model_path = source
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    step = config.make()
    assert step._checkpoint_metadata is not None
    # The released form: a conditional-generation wrapper around a
    # text_config whose own tied-head flag differs from the wrapper's.
    step._checkpoint_metadata["text_config"] = {
        **hf_config(),
        "vocab_size": 8,
        "num_hidden_layers": 1,
        "layer_types": ["linear_attention"],
        "hidden_size": 8,
        "intermediate_size": 12,
        "head_dim": 4,
        "linear_key_head_dim": 2,
        "linear_value_head_dim": 2,
        "tie_word_embeddings": True,
    }
    step._checkpoint_metadata["architectures"] = ["Qwen3_5ForConditionalGeneration"]
    step._checkpoint_metadata["model_type"] = "qwen3_5"
    step._checkpoint_metadata["tie_word_embeddings"] = False
    _export(step, tmp_path / "export")

    written = json_loads(
        (tmp_path / "export" / "config.json").read_text(encoding="utf-8"),
        dict[str, object],
    )
    assert "text_config" not in written
    assert written["architectures"] == ["Qwen3_5ForCausalLM"]
    assert written["model_type"] == "qwen3_5_text"
    # The wrapper's tied-head flag propagates over the nested one, exactly as
    # transformers' text-config extraction and Qwen35.Config.from_hf read it.
    assert written["tie_word_embeddings"] is False
    # The exported checkpoint reloads as the trained text model.
    reloaded = Qwen35.load(tmp_path / "export")
    for name, value in step.model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[name], value)


def test_the_pad_id_resolves_from_the_staged_tokenizer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The released source's config carries no pad id; upstream uses the tokenizer's.

    Upstream's trainer takes ``tokenizer.pad_token_id`` off the tokenizer
    built from the staged checkpoint, and the released ``hamishivi/Qwen3.5-4B``
    ``config.json`` names none -- so a config-only reader has nothing to
    fall back on and must resolve the tokenizer's, not refuse to start.
    """
    metadata = {**hf_config()}
    assert "pad_token_id" not in metadata
    (tmp_path / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "pad_token": "<|endoftext|>",
                "added_tokens_decoder": {
                    "248044": {"content": "<|endoftext|>"},
                    "248046": {"content": "<|im_end|>"},
                },
            },
        ),
        encoding="utf-8",
    )
    architecture = Qwen35.Config.from_hf(metadata)

    def load(*_args: object, **_kwargs: object) -> Qwen35:
        """Return the small model used to test checkpoint adoption."""
        return architecture.make()

    monkeypatch.setattr("priml.baselines.tmax.train_step.Qwen35.load", load)
    config = TMaxDPPOTrainStep.Config()
    config.model_path = tmp_path
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    assert config.make().pad_token_id == 248_044


def test_an_unresolvable_pad_id_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No config pad id and no staged tokenizer to resolve one: refuse, don't guess."""
    metadata = {**hf_config()}
    (tmp_path / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
    architecture = Qwen35.Config.from_hf(metadata)

    def load(*_args: object, **_kwargs: object) -> Qwen35:
        """Return a checkpoint model without a usable padding id."""
        return architecture.make()

    monkeypatch.setattr("priml.baselines.tmax.train_step.Qwen35.load", load)
    config = TMaxDPPOTrainStep.Config()
    config.model_path = tmp_path
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    with pytest.raises(ValueError, match="pad_token_id"):
        config.make()


def test_a_staged_checkpoint_does_not_patch_its_head(tmp_path: Path) -> None:
    """Fp32 scoring is injected per call, leaving the registered head intact."""
    source = _staged_tiny_checkpoint(tmp_path / "source")
    staged = TMaxDPPOTrainStep.Config()
    staged.model_path = source
    staged.parallelism = NoParallel.Config(device="cpu")
    staged.dtype_autocast = torch.bfloat16
    staged_step = staged.make()
    tokens = torch.arange(1, 7).unsqueeze(0)
    positions = torch.arange(6).unsqueeze(0)
    staged_model = cast(Qwen35, staged_step.model)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        staged_logits = staged_model(tokens, positions=positions)
    assert staged_logits.dtype == torch.bfloat16
    assert "forward" not in vars(staged_model.proj_out)


def test_eval_loss_is_a_detached_diagnostic() -> None:
    """Return a finite evaluation loss without a gradient."""
    step = _step()
    result = step.eval_loss(
        **step.preprocess_batch({"rows": (_row(prompt=3, response=3),)}),
    )
    loss = result["loss"]
    assert not loss.requires_grad
    assert torch.isfinite(loss)


def test_only_evaluation_scores_with_the_model_in_eval_mode() -> None:
    step = _step()
    modes: list[bool] = []

    def record(module: nn.Module, *_: object) -> None:
        modes.append(module.training)

    step.model.register_forward_pre_hook(record)
    step.train_loss(**_batch())
    step.eval_loss(**_batch())
    assert modes == [True, False]


def test_the_scoring_settings_reach_the_model_and_the_objective() -> None:
    """Temperature, pad id, and divergence are the configured ones."""
    config = TMaxDPPOTrainStep.Config()
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    config.temperature = 2.0
    config.pad_token_id = 5
    config.divergence_fn = _constant_divergence
    step = config.make()
    batch = _batch()
    result = step.eval_loss(**batch)
    with torch.no_grad():
        expected = response_logprobs(
            cast("LogitModel", step.model),
            tokens=cast(Tensor, batch["query_responses"]),
            segments=cast(Tensor, batch["attention_mask"]),
            positions=cast(Tensor, batch["position_ids"]),
            pad_token_id=5,
            temperature=2.0,
        )
    torch.testing.assert_close(result["model"], expected[0])
    divergence = cast(Tensor, _row_metrics(result)["divergence_mean"])
    assert float(divergence) == 0.25


def _constant_divergence(rollout: Tensor, policy: Tensor) -> Tensor:
    del policy
    return torch.full_like(rollout, 0.25)


@pytest.mark.parametrize(("head_chunk_size", "fp32_head"), [(2, False), (None, True)])
def test_the_configured_head_scoring_needs_a_scoring_head(
    *,
    head_chunk_size: int | None,
    fp32_head: bool,
) -> None:
    """Either setting reaches the head, so a plain head refuses it."""
    config = TMaxDPPOTrainStep.Config()
    config.model = native_qwen35_config()
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    config.head_chunk_size = head_chunk_size
    config.fp32_head = fp32_head
    with pytest.raises(TypeError, match="scoring head"):
        config.make().train_loss(**_batch())


def test_a_wider_world_scales_the_reported_update_and_its_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FSDP averages over ranks, so each rank multiplies its share by the world."""
    updates: list[tuple[Tensor, dict[str, float | Tensor], Tensor]] = []
    for world in (1, 2):
        monkeypatch.setattr(
            train_step,
            "data_parallel_shape",
            lambda world=world: (0, world),
        )
        step = _step()
        monkeypatch.setattr(step, "step", lambda: None)
        result = step.train_step(**step.preprocess_batch(_batch()))
        gradient = next(step.model.parameters()).grad
        assert gradient is not None
        updates.append((result["loss"], _row_metrics(result), gradient))
    (loss, metrics, gradient), (wide_loss, wide_metrics, wide_gradient) = updates
    assert loss != 0
    torch.testing.assert_close(wide_loss, 2 * loss)
    torch.testing.assert_close(wide_gradient, 2 * gradient)
    for name, value in metrics.items():
        torch.testing.assert_close(wide_metrics[name], 2 * value)


def test_a_row_that_is_not_one_dimensional_is_refused() -> None:
    """Require each packed row to be one-dimensional."""
    row = _row(prompt=2, response=2)
    row["query_responses"] = cast(Tensor, row["query_responses"]).unsqueeze(0)
    with pytest.raises(ValueError, match="one packed row"):
        _step().train_loss(rows=(row,), response_token_count=4.0)


def test_row_tensors_must_share_one_shape() -> None:
    """Require every per-token tensor in a row to share one shape."""
    row = _row(prompt=2, response=2)
    row["advantages"] = cast(Tensor, row["advantages"])[:-1]
    with pytest.raises(ValueError, match="same shape"):
        _step().train_loss(rows=(row,), response_token_count=4.0)


def test_a_non_tensor_row_field_is_refused() -> None:
    """Reject a row field that is not a tensor."""
    row = _row(prompt=2, response=2)
    row["advantages"] = [0.0, 0.0, 1.0, 1.0]
    with pytest.raises(TypeError, match=r"advantages must be a torch\.Tensor"):
        _step().train_loss(rows=(row,), response_token_count=4.0)


def test_an_empty_row_batch_is_refused() -> None:
    """Require an update to contain at least one packed row."""
    with pytest.raises(ValueError, match="non-empty list or tuple"):
        _rows({"rows": []})


def test_a_row_batch_of_non_mappings_is_refused() -> None:
    """Require every row in a batch to be a mapping."""
    with pytest.raises(TypeError, match="mapping objects"):
        _rows({"rows": [1]})


def test_a_pinned_row_token_count_is_reused() -> None:
    """Reuse a row's stored response-token count."""
    row = {"row_response_tokens": 3, "response_mask": torch.zeros(5, dtype=torch.long)}
    assert _row_response_tokens(row) == 3


def test_a_scalar_tensor_token_count_is_read() -> None:
    """Read an update token count from a scalar tensor."""
    assert _global_token_count({"response_token_count": torch.tensor(5.0)}) == 5.0


def test_a_non_scalar_token_count_is_refused() -> None:
    """Reject a token count containing more than one value."""
    with pytest.raises(ValueError, match="must be scalar"):
        _global_token_count({"response_token_count": torch.tensor([1.0, 2.0])})


def test_a_non_numeric_token_count_is_refused() -> None:
    """Reject a token count that is not numeric."""
    with pytest.raises(TypeError, match="scalar number"):
        _global_token_count({"response_token_count": "many"})


def test_a_non_positive_token_count_is_refused() -> None:
    """Require the update token count to be positive and finite."""
    with pytest.raises(ValueError, match="positive and finite"):
        _global_token_count({"response_token_count": 0.0})


def test_an_update_without_response_tokens_is_refused() -> None:
    """Reject an update with no response tokens to score."""
    row = {"response_mask": torch.zeros(4, dtype=torch.long)}
    with pytest.raises(ValueError, match="at least one response token"):
        _update_token_count({}, (row,))


def test_a_row_result_without_metrics_is_refused() -> None:
    """Require row results to include metrics before merging."""
    with pytest.raises(ValueError, match="must carry its metrics"):
        _row_metrics(cast("TrainStepOutput", {"loss": torch.zeros(())}))


def test_the_smallest_update_scores_one_response_token() -> None:
    assert _global_token_count({"response_token_count": 1}) == 1.0
    row = {"response_mask": torch.tensor([0, 1, 0, 0])}
    assert _update_token_count({}, (row,)) == 1.0


def test_merging_rows_sums_losses_and_weights_means_by_tokens() -> None:
    rows: list[TrainStepOutput] = [
        {
            "loss": torch.tensor(loss),
            "model": torch.tensor([[loss]]),
            "metrics": {
                "dppo_loss": torch.tensor(loss),
                "ratio_mean": torch.tensor(ratio),
                "divergence_mean": torch.tensor(ratio / 2),
                "response_tokens": torch.tensor(tokens),
            },
        }
        for loss, ratio, tokens in ((1.0, 1.5, 2.0), (3.0, 0.5, 4.0))
    ]
    merged = _merge_results(rows, token_count=10.0)
    assert merged["loss"] == 4.0
    assert merged["model"].tolist() == [1.0, 3.0]
    metrics = {name: float(value) for name, value in _row_metrics(merged).items()}
    assert metrics == pytest.approx(
        {
            "dppo_loss": 4.0,
            "response_tokens": 6.0,
            "ratio_mean": 0.5,
            "divergence_mean": 0.25,
        },
    )


def test_merging_no_rows_is_refused() -> None:
    """Reject an empty set of row results."""
    with pytest.raises(ValueError, match="empty DPPO result"):
        _merge_results([], token_count=1.0)


class _TrainStepModule(nn.Module):
    """Adapts the DPPO step to the module interface the golden harness drives.

    Registering the step's model as a child puts its weights in this module's
    ``state_dict``, which is what the harness randomizes and compares.
    """

    def __init__(self) -> None:
        """Build the three-update module used by the compiled golden test."""
        super().__init__()
        torch.manual_seed(0)
        config = TMaxDPPOTrainStep.Config()
        # Half the shared fixture's width: the golden stores the whole state
        # twice (pre-run and post-run), and the repo's golden size limit is
        # 32 KiB.
        config.model = tiny_qwen35_config(hidden_size=8)
        config.parallelism = NoParallel.Config(device="cpu")
        config.dtype_autocast = None
        self.step = config.make()
        self.inner = self.step.model

    @override
    def forward(self, **row: Tensor) -> Tensor:
        """Run three training updates and return their losses."""
        losses = [self.step.train_step(**row)["loss"] for _ in range(3)]
        return torch.stack(losses)


# Wrapping the whole train step, not just a forward, is what makes the golden
# cover the recipe: the DPPO mask, the loss, and AdamW all affect the compared
# end state. Not compute_training: three tiny CPU updates, like imagenet's
# three-step golden.
def test_dppo_train_steps_bfb(regenerate_b4b: bool) -> None:
    """Pin three DPPO updates: losses and every resulting weight."""
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_TESTDATA,
        golden_name="dppo_three_steps",
        build_module=_TrainStepModule,
        build_input=_batch,
        seed=42,
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
