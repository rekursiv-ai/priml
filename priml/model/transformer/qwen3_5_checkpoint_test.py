"""Resume native hybrid language-model training with registered LoRA weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeGuard, cast, override
from unittest.mock import patch

import copy
import json
import random
import shutil

from configgle import Fig, Makes, PartialConfig
from torch import Tensor, nn
from torch.nn import functional
from torch.nn.utils import parametrize

import pytest
import torch

from priml.math.seed import RngState, get_rng_state, numpy_rng
from priml.model.attention.attention import Attention
from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.gated_delta_net import GatedDeltaNet
from priml.model.custom_types import has_weight
from priml.model.linear import Linear
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.qwen3_5 import (
    Qwen35,
    _sources,
    export_hf_plan,
    export_hf_state_dict,
    remap_hf_state_dict,
)
from priml.optimizers.composite import CompositeOptimizer
from priml.runtime import SingleProcess
from priml.testing.qwen3_5 import hf_config
from priml.timer import CheckpointableStepTimer
from priml.train.checkpointer import Checkpointer
from priml.train.profiler import PhaseTimer
from priml.train.train_loop import TrainLoop
from priml.train.train_step import TrainStep


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    from priml.loss.custom_types import LossOutput
    from priml.train.custom_types import OptimizerProtocol, TrainStepOutput
else:
    from wrapt import lazy_import

    Qwen3_5TextConfig = lazy_import(
        "transformers.models.qwen3_5.configuration_qwen3_5",
        "Qwen3_5TextConfig",
    )
    Qwen3_5ForCausalLM = lazy_import(
        "transformers.models.qwen3_5.modeling_qwen3_5",
        "Qwen3_5ForCausalLM",
    )


@pytest.fixture(scope="module")
def reference_training(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[TrainLoop, dict[str, Tensor], RngState, Path]:
    directory = tmp_path_factory.mktemp("reference")
    reference = _loop_config(directory).make()
    assert isinstance(reference.step, _RecordingStep)
    initial = copy.deepcopy(reference.step.model.state_dict())
    _assert_trainable_membership(reference.step)
    reference.train()
    assert reference.checkpointer is not None
    assert reference.checkpointer.available_steps() == [1, 2]
    return reference, initial, get_rng_state(), directory / "checkpoints"


@pytest.mark.parametrize("source", ["cadence", "final"])
def test_lora_training_checkpoint_resumes_exactly(
    tmp_path: Path,
    source: Literal["cadence", "final"],
    reference_training: tuple[TrainLoop, dict[str, Tensor], RngState, Path],
) -> None:
    """A rebuilt hybrid resumes the next microbatch and optimizer update exactly."""
    reference, initial, reference_rng, source_dir = reference_training
    assert isinstance(reference.step, _RecordingStep)
    if source == "final":
        prefix_config = _loop_config(tmp_path / "prefix")
        prefix_config.max_steps = 1
        assert isinstance(prefix_config.checkpointer, Checkpointer.Config)
        prefix_config.checkpointer.save_every = 2
        prefix = prefix_config.make()
        prefix.train()
        assert prefix.checkpointer is not None
        assert prefix.checkpointer.available_steps() == [1]
        source_dir = tmp_path / "prefix" / "checkpoints"

    resumed_dir = tmp_path / "resumed" / "checkpoints"
    resumed_dir.mkdir(parents=True)
    shutil.copyfile(source_dir / "step_00000001.pt", resumed_dir / "step_00000001.pt")
    resumed_config = _loop_config(tmp_path / "resumed")
    # Construction must not accidentally recreate the checkpoint's initialization.
    resumed_config.seed = 91
    resumed = resumed_config.make()
    assert isinstance(resumed.step, _RecordingStep)
    _assert_trainable_membership(resumed.step)
    assert resumed.step.global_step == 1
    assert resumed.step.accumulation_steps == resumed.step.accumulated_samples == 0
    resumed.train()

    expected = reference.step.observations[2:]
    actual = resumed.step.observations
    assert len(actual) == len(expected) == 2
    for restored, continuous in zip(actual, expected, strict=True):
        assert torch.equal(restored.media, continuous.media)
        assert torch.equal(restored.label, continuous.label)
        _assert_rng_equal(restored.rng, continuous.rng)
        assert torch.equal(restored.loss, continuous.loss)
    _assert_rng_equal(get_rng_state(), reference_rng)
    torch.testing.assert_close(
        resumed.step.model.state_dict(),
        reference.step.model.state_dict(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        resumed.step.optimizer.state_dict(),
        reference.step.optimizer.state_dict(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        resumed.step.last_microbatch_grads,
        reference.step.last_microbatch_grads,
        rtol=0,
        atol=0,
    )
    assert resumed.step.global_step == 2
    for name, parameter in reference.step.model.named_parameters():
        if parameter.requires_grad:
            assert not torch.equal(initial[name], parameter), name
        else:
            assert torch.equal(initial[name], parameter), name


def test_lora_adapter_only_roundtrip(tmp_path: Path) -> None:
    """Adapter weights alone reproduce logits on the same frozen native base."""
    config = _loop_config(tmp_path)
    config.max_steps = 1
    config.checkpointer = None
    loop = config.make()
    assert isinstance(loop.step, _RecordingStep)
    assert isinstance(loop.step.model, Qwen35)
    initial = copy.deepcopy(loop.step.model.state_dict())
    tokens = torch.tensor([[1, 2]])
    before = loop.step.model.forward(tokens).detach()
    loop.train()
    expected = loop.step.model.forward(tokens).detach()
    assert not torch.equal(expected, before)
    adapters = {
        name: parameter.detach().clone()
        for name, parameter in loop.step.model.named_parameters()
        if parameter.requires_grad
    }
    path = tmp_path / "adapters.pt"
    torch.save(adapters, path)

    restored = config.finalized().step.make().model
    assert isinstance(restored, Qwen35)
    restored.load_state_dict(initial)
    serialized = torch.load(path, weights_only=True)
    assert _is_tensor_state_dict(serialized)
    incompatible = restored.load_state_dict(serialized, strict=False)
    assert incompatible.unexpected_keys == []
    assert set(incompatible.missing_keys) == set(initial) - set(adapters)
    assert torch.equal(restored.forward(tokens), expected)
    for name, parameter in restored.named_parameters():
        if not parameter.requires_grad:
            assert torch.equal(parameter, initial[name]), name


def _loop_config(
    directory: Path,
) -> TrainLoop.Config[_RecordingStep.Config, _TokenStream.Config]:
    config = TrainLoop.Config(
        step=_RecordingStep.Config(),
        dataset=_TokenStream.Config(),
    )
    config.base_dir = directory
    config.working_dir = "."
    config.seed = 42
    config.max_steps = 2
    config.num_steps_eval = 0
    config.eval_every_epoch = False
    config.early_train_log_steps = 0
    config.phase_timer = PhaseTimer.Config(heartbeat_interval_sec=0)
    runtime = SingleProcess.Config()
    runtime.device = "cpu"
    config.runtime = runtime
    model_config = hf_config()
    model_config.update(vocab_size=5, hidden_size=8, intermediate_size=10, head_dim=4)
    config.step.model = Qwen35.Config.from_hf(model_config)
    config.step.compile = None
    config.step.accumulate_grad_batches = 2
    config.step.train_budget_steps = config.max_steps
    config.step.loss = PartialConfig(_token_loss)
    optimizer = CompositeOptimizer.Config()
    optimizer.optimizers = [PartialConfig(torch.optim.AdamW)]
    config.step.optimizer = optimizer
    assert isinstance(config.checkpointer, Checkpointer.Config)
    config.checkpointer.save_every = 1
    return config


class _LowRankWeight(nn.Module):
    """Represent a nonzero LoRA update to a frozen native weight."""

    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        self.lora_a = nn.Parameter(torch.randn(2, weight.shape[1]) * 0.05)
        self.lora_b = nn.Parameter(torch.randn(weight.shape[0], 2) * 0.05)

    @override
    def forward(self, weight: Tensor) -> Tensor:
        return weight + self.lora_b @ self.lora_a


@dataclass(frozen=True, slots=True, kw_only=True)
class _Observation:
    media: Tensor
    label: Tensor
    rng: RngState
    loss: Tensor


class _RecordingStep(TrainStep):
    """Adapt batch arguments and observe the real supervised TrainStep."""

    class Config(Makes["_RecordingStep"], TrainStep.Config[Qwen35.Config]):
        """Native model and real optimizer, with observations outside checkpoint state."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.observations: list[_Observation] = []

    @override
    def build_optimizer(self, model: nn.Module) -> OptimizerProtocol:
        model.requires_grad_(False)
        for module in tuple(model.modules()):
            if isinstance(module, Linear):
                parametrize.register_parametrization(
                    module,
                    "weight",
                    _LowRankWeight(module.weight),
                )
        return super().build_optimizer(model)

    @override
    def __call__(self, *args: object, **kwargs: object) -> Tensor:
        del args
        media = kwargs["media"]
        assert isinstance(media, Tensor)
        result: object = super().__call__(media)
        assert isinstance(result, Tensor)
        return result

    @override
    def train_step(self, **preprocessed_batch: object) -> TrainStepOutput:
        media, label = preprocessed_batch["media"], preprocessed_batch["label"]
        assert isinstance(media, Tensor)
        assert isinstance(label, Tensor)
        rng = get_rng_state()
        result = super().train_step(**preprocessed_batch)
        self.observations.append(
            _Observation(
                media=media.clone(),
                label=label.clone(),
                rng=rng,
                loss=result["loss"].detach().clone(),
            ),
        )
        return result


class _TokenStream:
    """Checkpoint a cursor in a tiny stream whose batches consume all CPU RNGs."""

    class Config(Fig["_TokenStream"]):
        """Fixed tiny stream for checkpoint integration tests."""

    def __init__(self, config: Config) -> None:
        del config
        self.cursor = 0
        self.timer_epoch = CheckpointableStepTimer()

    def train_dataloader(self) -> Iterator[dict[str, Tensor]]:
        while True:
            media = torch.randint(0, 5, (2, 3))
            media[0, 0] = self.cursor % 5
            offsets = list(range(1, 8))
            random.shuffle(offsets)
            label = (media + offsets[0] + int(numpy_rng.integers(1, 8))) % 5
            self.cursor += 1
            yield {"media": media, "label": label}

    def eval_dataloader(self) -> tuple[()]:
        return ()

    def state_dict(self) -> dict[str, object]:
        return {"cursor": self.cursor}

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        cursor = state_dict["cursor"]
        assert isinstance(cursor, int)
        self.cursor = cursor


def _token_loss(prediction: Tensor, **batch: object) -> LossOutput:
    label = batch["label"]
    assert isinstance(label, Tensor)
    return {
        "loss": functional.cross_entropy(
            prediction.flatten(0, 1),
            label.flatten(),
            reduction="none",
        ),
    }


def _assert_rng_equal(actual: RngState, expected: RngState) -> None:
    assert torch.equal(actual["torch"], expected["torch"])
    assert actual["python"] == expected["python"]
    assert "numpy" in actual
    assert "numpy" in expected
    assert actual["numpy"] == expected["numpy"]


def _is_tensor_state_dict(value: object) -> TypeGuard[dict[str, Tensor]]:
    """Return whether an adapter state dictionary contains named tensors."""
    if not isinstance(value, dict):
        return False
    state_dict = cast(dict[object, object], value)
    return all(
        isinstance(name, str) and isinstance(parameter, Tensor)
        for name, parameter in state_dict.items()
    )


def _parameters_in(group: Mapping[str, object]) -> list[Tensor]:
    params = group["params"]
    assert _is_tensor_list(params)
    return params


def _is_tensor_list(value: object) -> TypeGuard[list[Tensor]]:
    """Return whether a list contains only tensors."""
    if not isinstance(value, list):
        return False
    items = cast(list[object], value)
    return all(isinstance(item, Tensor) for item in items)


def _assert_trainable_membership(step: TrainStep) -> None:
    assert isinstance(step.model, Qwen35)
    trainable = {
        name: parameter
        for name, parameter in step.model.named_parameters()
        if parameter.requires_grad
    }
    assert trainable
    assert set(trainable) == {
        name
        for name, _ in step.model.named_parameters()
        if name.endswith((".lora_a", ".lora_b"))
    }
    for module in step.model.modules():
        if isinstance(module, _LowRankWeight):
            assert torch.count_nonzero(module.lora_b @ module.lora_a) > 0
    assert {id(parameter) for parameter in trainable.values()} == {
        id(parameter)
        for group in step.optimizer.param_groups
        for parameter in _parameters_in(group)
    }


def test_reference_weights_load_strictly() -> None:
    config = hf_config()
    reference = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config))
    native = Qwen35.Config.from_hf(config)
    state = reference.state_dict()
    mapped = remap_hf_state_dict(state, native)
    # A tensor stored whole is the checkpoint's own, uncopied.
    assert mapped["proj_in.weight"] is state["model.embed_tokens.weight"]
    model = native.make()
    model.load_state_dict(mapped, strict=True)
    assert has_weight(model.proj_out)
    assert torch.equal(model.proj_out.weight, reference.lm_head.weight)


def test_missing_head_is_not_discarded() -> None:
    config = hf_config()
    reference = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config))
    state = reference.state_dict()
    del state["lm_head.weight"]
    with pytest.raises(ValueError, match="lm_head"):
        remap_hf_state_dict(state, Qwen35.Config.from_hf(config), non_text="discard")


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("missing", "Missing"),
        ("extra", "Unexpected"),
        ("shape", "has shape"),
        ("integer", "floating-point"),
    ],
)
def test_rejects_incomplete_or_malformed_text_weights(
    mutation: str,
    match: str,
) -> None:
    config = hf_config()
    reference = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config))
    state = reference.state_dict()
    name = "model.layers.0.linear_attn.in_proj_qkv.weight"
    if mutation == "missing":
        del state[name]
    elif mutation == "extra":
        state["model.unexpected.weight"] = torch.zeros(1)
    elif mutation == "shape":
        state[name] = state[name][1:]
    else:
        state[name] = state[name].to(torch.int32)
    with pytest.raises(ValueError, match=match):
        remap_hf_state_dict(state, Qwen35.Config.from_hf(config))


def test_conditional_namespace_and_explicit_nontext_policy() -> None:
    config = hf_config()
    reference = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config))
    state = {
        name.replace("model.", "model.language_model.", 1): tensor
        for name, tensor in reference.state_dict().items()
    }
    state["model.visual.patch_embed.proj.weight"] = torch.zeros(2, 3)
    state["visual.patch_embed.proj.weight"] = torch.zeros(2, 3)
    state["mtp.extra.weight"] = torch.zeros(2, 3)
    state["model.mtp.extra.weight"] = torch.zeros(2, 3)
    native_config = Qwen35.Config.from_hf(config)
    with pytest.raises(ValueError, match="Unexpected"):
        remap_hf_state_dict(state, native_config)
    mapped = remap_hf_state_dict(state, native_config, non_text="discard")
    assert torch.equal(mapped["proj_out.weight"], state["lm_head.weight"])
    state["model.language_model.extra.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="extra"):
        remap_hf_state_dict(state, native_config, non_text="discard")


def test_local_text_loading_preserves_parameters_and_logits(tmp_path: Path) -> None:
    config = hf_config()
    reference = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config))
    (tmp_path / "config.json").write_text(json.dumps(config))
    torch.save(reference.state_dict(), tmp_path / "pytorch_model.bin")
    native_config = Qwen35.Config.from_hf(config)
    expected = native_config.make()
    expected.load_state_dict(remap_hf_state_dict(reference.state_dict(), native_config))
    loaded = Qwen35.load(tmp_path)
    torch.testing.assert_close(
        loaded.state_dict(),
        expected.state_dict(),
        rtol=0,
        atol=0,
    )
    tokens = torch.tensor([[1, 2, 3]])
    assert torch.equal(loaded(tokens), expected(tokens))
    assert torch.equal(loaded.hidden_states(tokens), expected.hidden_states(tokens))


def test_rejects_an_unknown_non_text_policy() -> None:
    config = hf_config()
    reference = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config))
    with pytest.raises(ValueError, match="Unsupported non_text policy") as error:
        remap_hf_state_dict(
            reference.state_dict(),
            Qwen35.Config.from_hf(config),
            non_text="keep",
        )
    assert str(error.value) == "Unsupported non_text policy: 'keep'."


@pytest.mark.parametrize("mutation", ["none", "both"])
def test_rejects_zero_or_two_text_embedding_namespaces(mutation: str) -> None:
    config = hf_config()
    state = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config)).state_dict()
    if mutation == "none":
        del state["model.embed_tokens.weight"]
    else:
        state["embed_tokens.weight"] = state["model.embed_tokens.weight"]
    with pytest.raises(ValueError, match=r"exactly one embed_tokens\.weight") as error:
        remap_hf_state_dict(state, Qwen35.Config.from_hf(config))
    assert str(error.value) == "The checkpoint needs exactly one embed_tokens.weight."


def test_rejects_a_config_that_builds_no_module() -> None:
    config = hf_config()
    state = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config)).state_dict()
    native_config = Qwen35.Config.from_hf(config)
    with (
        patch.object(Qwen35.Config, "make", return_value=object()),
        pytest.raises(TypeError, match=r"must build an nn\.Module") as error,
    ):
        remap_hf_state_dict(state, native_config)
    assert str(error.value) == "A deep model config must build an nn.Module."


def test_export_rejects_a_config_that_builds_no_module() -> None:
    native_config = Qwen35.Config.from_hf(hf_config())
    state = native_config.make().state_dict()
    with (
        patch.object(Qwen35.Config, "make", return_value=object()),
        pytest.raises(TypeError, match=r"must build an nn\.Module"),
    ):
        export_hf_state_dict(state, native_config)


def test_rejects_an_injected_block_that_is_not_a_transformer_block() -> None:
    config = hf_config()
    state = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config)).state_dict()
    native_config = Qwen35.Config.from_hf(config)
    assert isinstance(native_config.block, list)
    native_config.block[0] = _CustomBlock.Config()
    with pytest.raises(TypeError, match="native TransformerBlock") as error:
        remap_hf_state_dict(state, native_config)
    assert (
        str(error.value)
        == "HF mapping requires native TransformerBlock configurations."
    )


def test_sources_rejects_an_unknown_namespace_even_for_a_known_weight() -> None:
    native_config = Qwen35.Config.from_hf(hf_config())
    assert isinstance(native_config.block, list)
    blocks: list[TransformerBlock.Config] = []
    for block in native_config.block:
        assert isinstance(block, TransformerBlock.Config)
        blocks.append(block)

    with pytest.raises(
        ValueError,
        match="Unsupported native checkpoint parameter",
    ) as error:
        _sources("other.0.ffn.up_proj.weight", rows=4, prefix="model.", blocks=blocks)
    assert (
        str(error.value)
        == "Unsupported native checkpoint parameter: other.0.ffn.up_proj.weight."
    )


def test_rejects_a_top_level_parameter_without_an_hf_counterpart() -> None:
    """A head bias exists in no Qwen3.5 checkpoint, so the mapping refuses it."""
    config = hf_config()
    state = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config)).state_dict()
    native_config = Qwen35.Config.from_hf(config)
    assert isinstance(native_config.proj_out, Linear.Config)
    native_config.proj_out.bias = True
    with pytest.raises(
        ValueError,
        match=r"Unsupported native checkpoint parameter: proj_out\.bias",
    ) as error:
        remap_hf_state_dict(state, native_config)
    assert str(error.value) == "Unsupported native checkpoint parameter: proj_out.bias."


def test_rejects_an_injected_attention_without_an_hf_counterpart() -> None:
    config = hf_config()
    state = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config)).state_dict()
    native_config = Qwen35.Config.from_hf(config)
    assert isinstance(native_config.block, list)
    block = native_config.block[1]
    assert isinstance(block, TransformerBlock.Config)
    attention = Attention.Config()
    attention.num_heads = 2
    attention.num_heads_kv = 1
    attention.channels_head = 8
    block.attn = attention
    with pytest.raises(
        ValueError,
        match=r"Unsupported native checkpoint parameter: blocks\.1\.attn",
    ):
        remap_hf_state_dict(state, native_config)


def test_an_attention_parameter_outside_the_projections_maps_by_name() -> None:
    """A gated-attention parameter with no projection prefix keeps its own name."""
    config = hf_config()
    state = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config)).state_dict()
    native_config = Qwen35.Config.from_hf(config)
    assert isinstance(native_config.block, list)
    block = native_config.block[1]
    assert isinstance(block, TransformerBlock.Config)
    assert isinstance(block.attn, GatedAttention.Config)
    extra = _ExtraGatedAttention.Config()
    extra.update(block.attn)
    block.attn = extra
    with pytest.raises(
        ValueError,
        match=r"Missing checkpoint weight: model\.layers\.1\.self_attn\.extra",
    ):
        remap_hf_state_dict(state, native_config)
    state["model.layers.1.self_attn.extra"] = torch.full((1,), 7.0)
    mapped = remap_hf_state_dict(state, native_config)
    assert torch.equal(mapped["blocks.1.attn.extra"], torch.full((1,), 7.0))


class _ExtraGatedAttention(GatedAttention):
    """Gated attention carrying one parameter outside the projection map."""

    class Config(Makes["_ExtraGatedAttention"], GatedAttention.Config):
        """Same fields as the parent; only the built module differs."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.extra = torch.nn.Parameter(torch.zeros(1))


def test_tied_head_on_a_different_device_is_rejected() -> None:
    config = hf_config()
    config["tie_word_embeddings"] = True
    state = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config)).state_dict()
    native_config = Qwen35.Config.from_hf(config)
    with patch("torch.equal", side_effect=AssertionError("compared across devices")):
        head = state["lm_head.weight"]
        state["lm_head.weight"] = head.to("meta")
        with pytest.raises(ValueError, match="device") as error:
            remap_hf_state_dict(state, native_config)
        assert (
            str(error.value) == "Tied lm_head.weight must match the embedding device."
        )


class _CustomBlock(torch.nn.Module):
    """A Configgle-injectable block with a parameter but no HF layout."""

    class Config(Fig["_CustomBlock"]):
        channels_in: int = -1
        """Input feature width."""

        channels_out: int = -1
        """Output feature width."""

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.ffn = torch.nn.Linear(16, 16, bias=False)

    def reset_parameters(self) -> None:
        """Leave the test block unchanged."""

    @override
    def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        del kwargs
        return self.ffn(x)


def test_tied_head_alias_must_match_the_embedding() -> None:
    config = hf_config()
    config["tie_word_embeddings"] = True
    reference = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config))
    state = reference.state_dict()
    native_config = Qwen35.Config.from_hf(config)
    mapped = remap_hf_state_dict(state, native_config)
    native_config.make().load_state_dict(mapped, strict=True)
    assert "proj_out.weight" not in mapped
    state["lm_head.weight"] = state["lm_head.weight"] + 1
    with pytest.raises(ValueError, match="Tied") as error:
        remap_hf_state_dict(state, native_config)
    assert str(error.value) == "Tied lm_head.weight differs from the embedding weight."
    state["lm_head.weight"] = state["model.embed_tokens.weight"].double()
    with pytest.raises(ValueError, match="dtype") as error:
        remap_hf_state_dict(state, native_config)
    assert str(error.value) == "Tied lm_head.weight must match the embedding dtype."
    del state["lm_head.weight"]
    native_config.make().load_state_dict(remap_hf_state_dict(state, native_config))


def test_export_is_the_inverse_of_remap() -> None:
    """Recover every native weight after exporting and remapping it."""
    native_config = Qwen35.Config.from_hf(hf_config())
    model = native_config.make()
    exported = export_hf_state_dict(model.state_dict(), native_config)
    remapped = remap_hf_state_dict(exported, native_config)
    expected = model.state_dict()
    assert set(remapped) == set(expected)
    for name, value in expected.items():
        assert torch.equal(remapped[name], value)


def test_export_splits_the_fused_gate_up_projection() -> None:
    """Split the fused gate and up projection into Hugging Face weights."""
    native_config = Qwen35.Config.from_hf(hf_config())
    model = native_config.make()
    fused = model.state_dict()["blocks.0.ffn.up_proj.weight"]
    exported = export_hf_state_dict(model.state_dict(), native_config)
    half = fused.shape[0] // 2
    assert torch.equal(exported["model.layers.0.mlp.gate_proj.weight"], fused[:half])
    assert torch.equal(exported["model.layers.0.mlp.up_proj.weight"], fused[half:])


@pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
def test_export_plan_names_each_hf_tensor_by_its_native_rows(prefix: str) -> None:
    """Each planned tensor is its native weight's rows, in the export's order."""
    native_config = Qwen35.Config.from_hf(hf_config())
    state = native_config.make().state_dict()
    exported = export_hf_state_dict(state, native_config, prefix=prefix)
    plan = export_hf_plan(native_config, prefix=prefix)
    assert [name for name, _, _ in plan] == list(exported)
    for name, native, rows in plan:
        assert torch.equal(state[native][rows], exported[name]), name
    # The fused gate and up projection is the one weight read as two row ranges.
    split = [(name, rows) for name, _, rows in plan if rows != slice(None)]
    half = state["blocks.0.ffn.up_proj.weight"].shape[0] // 2
    assert split[:2] == [
        (f"{prefix}layers.0.mlp.gate_proj.weight", slice(0, half)),
        (f"{prefix}layers.0.mlp.up_proj.weight", slice(half, 2 * half)),
    ]


def test_fused_projections_load_the_checkpoint_s_and_export_them() -> None:
    """A model with its input projections fused samples as one with them apart, and
    writes the same checkpoint.
    """
    config = hf_config()
    checkpoint = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config)).state_dict()
    apart = Qwen35.Config.from_hf(config)
    fused = Qwen35.Config.from_hf(config)
    assert isinstance(fused.block, list)
    for block in fused.block:
        assert isinstance(block, TransformerBlock.Config)
        if isinstance(block.attn, GatedAttention.Config):
            block.attn.proj_qkv = Linear.Config()
        else:
            assert isinstance(block.attn, GatedDeltaNet.Config)
            block.attn.proj_qkvz = Linear.Config()
            block.attn.proj_ba = Linear.Config()
    models = [native.make().eval() for native in (apart, fused)]
    for model, native in zip(models, (apart, fused), strict=True):
        model.load_state_dict(remap_hf_state_dict(checkpoint, native))
    tokens = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        torch.testing.assert_close(models[1](tokens), models[0](tokens))
    names = set(models[1].state_dict())
    assert "blocks.0.attn.proj_qkvz.weight" in names
    assert "blocks.1.attn.proj_qkv.weight" in names
    exported = export_hf_state_dict(models[1].state_dict(), fused)
    assert exported.keys() == checkpoint.keys()
    for name, tensor in exported.items():
        assert torch.equal(tensor, checkpoint[name]), name


def test_export_omits_the_tied_head() -> None:
    """Store a tied output head only through its shared embedding weight."""
    config = hf_config()
    config["tie_word_embeddings"] = True
    native_config = Qwen35.Config.from_hf(config)
    model = native_config.make()
    exported = export_hf_state_dict(model.state_dict(), native_config)
    assert "lm_head.weight" not in exported
    model.load_state_dict(remap_hf_state_dict(exported, native_config), strict=True)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("missing", "Missing"),
        ("extra", "Unexpected"),
        ("shape", "has shape"),
        ("integer", "floating-point"),
    ],
)
def test_export_rejects_incomplete_or_malformed_native_state(
    mutation: str,
    match: str,
) -> None:
    """Reject missing, extra, reshaped, and non-floating native weights."""
    native_config = Qwen35.Config.from_hf(hf_config())
    state = dict(native_config.make().state_dict())
    name = "blocks.0.ffn.up_proj.weight"
    if mutation == "missing":
        del state[name]
    elif mutation == "extra":
        state["blocks.9.norm.weight"] = torch.zeros(2, 3)
    elif mutation == "shape":
        state[name] = state[name][1:]
    else:
        state[name] = state[name].to(torch.int32)
    with pytest.raises(ValueError, match=match):
        export_hf_state_dict(state, native_config)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
