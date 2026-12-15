"""Construction, tracing, and the init-and-forward golden of the EEG networks."""

from __future__ import annotations

from pathlib import Path
from typing import Final, Self, override

from configgle import Fig, InlineConfig

import pytest
import torch

from priml.baselines.motor_imagery.model import (
    AttentionEEGNet,
    MultiScaleEEGNet,
    ShallowConvNet,
)
from priml.baselines.motor_imagery.testing import compare_record, model_record
from priml.cost import cost
from priml.model.conv import Conv2d
from priml.model.linear import Linear
from priml.model.norm import BatchNorm2d
from priml.model.pool import AvgPool2d
from priml.model.special import Dropout
from priml.model.squeeze_excitation import SqueezeExcitation
from priml.model.swiglu import elu, relu
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.devices import assert_forward_placed
from priml.testing.golden import (
    PinnedRandom,
    assert_tensor_golden_part,
    tensor_bits_equal,
)


_CWD: Final[Path] = Path(__file__).resolve().parent


def _as[T](config: object, kind: type[T]) -> T:
    """Narrow a slot to the config the test edits."""
    assert isinstance(config, kind)
    return config


def _small(
    model_type: type[MultiScaleEEGNet | ShallowConvNet | AttentionEEGNet],
) -> MultiScaleEEGNet.Config | ShallowConvNet.Config | AttentionEEGNet.Config:
    cfg = model_type.Config(3, 2)
    cfg.num_samples = 100
    cfg.channels_hidden = 2
    if isinstance(cfg, (MultiScaleEEGNet.Config, AttentionEEGNet.Config)):
        cfg.channels_projection = 2
    return cfg


@pytest.mark.parametrize(
    "model_type",
    [MultiScaleEEGNet, ShallowConvNet, AttentionEEGNet],
)
def test_state_saved_under_the_source_names_loads_strictly(
    model_type: type[MultiScaleEEGNet | ShallowConvNet | AttentionEEGNet],
) -> None:
    cfg = _small(model_type)
    saved = cfg.make()
    source = {
        key.replace("norm", "bn").replace("proj_out", "classifier"): value
        for key, value in saved.state_dict().items()
    }
    assert source.keys() != saved.state_dict().keys()
    loaded = cfg.make()
    loaded.load_state_dict(source)
    compare_record(
        model_record(saved, prefix="model"),
        model_record(loaded, prefix="model"),
    )


@pytest.mark.parametrize(
    "model_type",
    [MultiScaleEEGNet, ShallowConvNet, AttentionEEGNet],
)
def test_networks_compose_native_priml_parameter_layers(
    model_type: type[MultiScaleEEGNet | ShallowConvNet | AttentionEEGNet],
) -> None:
    model = _small(model_type).make()
    leaves = [
        part
        for part in model.modules()
        if isinstance(part, (torch.nn.Conv2d, torch.nn.Linear, torch.nn.BatchNorm2d))
    ]
    assert leaves
    assert all(isinstance(part, (Conv2d, Linear, BatchNorm2d)) for part in leaves)
    assert type(model.proj_out) is Linear
    for part in model.modules():
        if isinstance(part, torch.nn.Dropout):
            assert isinstance(part, Dropout)
        if isinstance(part, torch.nn.AvgPool2d):
            assert isinstance(part, AvgPool2d)
    if isinstance(model, AttentionEEGNet):
        assert isinstance(model.se1, SqueezeExcitation)
        assert isinstance(model.se2, SqueezeExcitation)


@pytest.mark.parametrize(
    "model_type",
    [MultiScaleEEGNet, ShallowConvNet, AttentionEEGNet],
)
@pytest.mark.parametrize("initializer", ["zeros", "uniform"])
def test_projection_respects_an_explicit_child_initializer(
    model_type: type[MultiScaleEEGNet | ShallowConvNet | AttentionEEGNet],
    initializer: str,
) -> None:
    cfg = _small(model_type)
    init = torch.nn.init.zeros_ if initializer == "zeros" else torch.nn.init.uniform_
    _as(cfg.proj_out, Linear.Config).init_bias = init
    resolved = cfg.finalized()
    assert _as(resolved.proj_out, Linear.Config).init_bias is init
    bias = _as(resolved.make().proj_out, Linear).bias
    assert bias is not None
    if initializer == "zeros":
        assert torch.equal(bias, torch.zeros(2))
    else:
        assert ((bias >= 0) & (bias <= 1)).all()


@pytest.mark.parametrize(
    "model_type",
    [MultiScaleEEGNet, ShallowConvNet, AttentionEEGNet],
)
@pytest.mark.parametrize("change", ["conv_bias", "normalization", "projection"])
def test_configured_child_parameter_ownership_is_traced(
    model_type: type[MultiScaleEEGNet | ShallowConvNet | AttentionEEGNet],
    change: str,
) -> None:
    cfg = _small(model_type)
    if change == "conv_bias":
        if isinstance(cfg, MultiScaleEEGNet.Config):
            _as(cfg.conv_t1, Conv2d.Config).bias = True
        else:
            assert isinstance(cfg, (ShallowConvNet.Config, AttentionEEGNet.Config))
            _as(cfg.conv_t, Conv2d.Config).bias = True
    elif change == "normalization":
        if isinstance(cfg, ShallowConvNet.Config):
            _as(cfg.norm, BatchNorm2d.Config).elementwise_affine = False
        else:
            assert isinstance(cfg, (MultiScaleEEGNet.Config, AttentionEEGNet.Config))
            _as(cfg.norm_s, BatchNorm2d.Config).elementwise_affine = False
    else:
        _as(cfg.proj_out, Linear.Config).bias = False
    resolved = cfg.finalized()
    model = resolved.make()
    expected = sum(parameter.numel() for parameter in model.parameters())
    # EEG convolutions require one input plane.
    assert cost(resolved, torch.randn(4, 1, 3, 100)).params == expected


class IdentityPool(torch.nn.Identity):
    """Declare identity geometry for an injected spatial transform."""

    def reset_parameters(self) -> None:
        """Retain the stateless identity transform."""

    class Config(Fig["IdentityPool"]):
        """Construct a transform preserving both spatial axes."""

        def output_grid(self, input_grid: tuple[int, ...]) -> tuple[int, ...]:
            """Return the input grid unchanged."""
            return input_grid

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()


@pytest.mark.parametrize(
    "model_type",
    [MultiScaleEEGNet, ShallowConvNet, AttentionEEGNet],
)
@pytest.mark.parametrize("kind", ["identity", "average"])
def test_injected_pool_geometry_sizes_the_projection(
    model_type: type[MultiScaleEEGNet | ShallowConvNet | AttentionEEGNet],
    kind: str,
) -> None:
    cfg = _small(model_type)
    if isinstance(cfg, ShallowConvNet.Config):
        cfg.pool = (
            IdentityPool.Config()
            if kind == "identity"
            else AvgPool2d.Config(kernel_size=(1, 20), stride=(1, 10))
        )
    else:
        assert isinstance(cfg, (MultiScaleEEGNet.Config, AttentionEEGNet.Config))
        cfg.pool1 = (
            IdentityPool.Config()
            if kind == "identity"
            else AvgPool2d.Config(kernel_size=(1, 2))
        )
        cfg.pool2 = (
            IdentityPool.Config()
            if kind == "identity"
            else AvgPool2d.Config(kernel_size=(1, 3))
        )
    resolved = cfg.finalized()
    model = resolved.make()
    # EEG convolutions require one input plane.
    media = torch.randn(4, 1, 3, 100, requires_grad=True)
    assert model(media).shape == (4, 2)
    assert cost(resolved, media).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, media)


@pytest.mark.parametrize("model_type", [MultiScaleEEGNet, AttentionEEGNet])
def test_activation_slot_sets_the_nonlinearity(
    model_type: type[MultiScaleEEGNet | AttentionEEGNet],
) -> None:
    cfg = _small(model_type)
    assert isinstance(cfg, (MultiScaleEEGNet.Config, AttentionEEGNet.Config))
    assert cfg.activation is elu
    # MultiScaleEEGNet.__init__ fixes the Conv2d input plane to one.
    media = torch.randn(4, 1, 3, 100)
    with host_agnostic_numerics(), PinnedRandom():
        baseline_model = cfg.make().eval()
    cfg.activation = relu
    with host_agnostic_numerics(), PinnedRandom():
        swapped_model = cfg.make().eval()
    assert not torch.equal(baseline_model(media), swapped_model(media))


def test_activation_slot_accepts_a_config_building_a_module() -> None:
    cfg = _small(MultiScaleEEGNet)
    # MultiScaleEEGNet.__init__ fixes the Conv2d input plane to one.
    media = torch.randn(4, 1, 3, 100)
    with host_agnostic_numerics(), PinnedRandom():
        baseline = cfg.make().eval()
    assert isinstance(cfg, MultiScaleEEGNet.Config)
    cfg.activation = InlineConfig(torch.nn.ELU)
    with host_agnostic_numerics(), PinnedRandom():
        built = cfg.make().eval()
    assert torch.equal(baseline(media), built(media))


class DerivedGate(torch.nn.Module):
    """Require width propagation before finalization, at each gate position."""

    class Config(Fig["DerivedGate"]):
        channels_in: int = 16
        """Input width supplied by the containing network."""

        derived_width: int = -1
        """Width resolved by child finalization."""

        @override
        def finalize(self) -> Self:
            self.derived_width = self.channels_in
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.width = config.derived_width

    @override
    def forward(self, media: torch.Tensor) -> torch.Tensor:
        assert media.shape[1] == self.width
        return media


@pytest.mark.parametrize("finalized_template", [False, True])
def test_injected_gates_derive_their_own_final_width_before_construction(
    finalized_template: bool,
) -> None:
    cfg = AttentionEEGNet.Config(8, 2)
    cfg.channels_hidden = 2
    cfg.channels_projection = 5
    cfg.num_samples = 100
    cfg.gate = (
        DerivedGate.Config().finalized() if finalized_template else DerivedGate.Config()
    )
    model = cfg.make()
    assert isinstance(model.se1, DerivedGate)
    assert isinstance(model.se2, DerivedGate)
    assert model.se1.width == 4
    assert model.se2.width == 5


@pytest.mark.parametrize("reduction", [1, 2, 4, 100])
def test_gate_bottleneck_is_the_integer_reduction_of_its_position_width(
    reduction: int,
) -> None:
    cfg = AttentionEEGNet.Config(8, 2)
    cfg.channels_hidden = 2
    cfg.channels_projection = 5
    cfg.num_samples = 100
    cfg.reduction = reduction
    first, second = cfg.finalized().gates
    assert _as(first, SqueezeExcitation.Config).channels_hidden == max(
        1,
        4 // reduction,
    )
    assert _as(second, SqueezeExcitation.Config).channels_hidden == max(
        1,
        5 // reduction,
    )


@pytest.mark.parametrize(
    "model_type",
    [MultiScaleEEGNet, ShallowConvNet, AttentionEEGNet],
)
def test_constructor_warms_the_features_with_exactly_one_window(
    model_type: type[MultiScaleEEGNet | ShallowConvNet | AttentionEEGNet],
) -> None:
    class RecordingDrop(torch.nn.Module):
        """Pass features through, recording the shape of each call."""

        class Config(Fig["RecordingDrop"]):
            """Nothing to configure."""

        def __init__(self, config: Config) -> None:
            del config
            super().__init__()
            self.shapes: list[tuple[int, ...]] = []

        @override
        def forward(self, media: torch.Tensor) -> torch.Tensor:
            self.shapes.append(tuple(media.shape))
            return media

    cfg = _small(model_type)
    if isinstance(cfg, ShallowConvNet.Config):
        cfg.drop = RecordingDrop.Config()
    else:
        assert isinstance(cfg, (MultiScaleEEGNet.Config, AttentionEEGNet.Config))
        cfg.drop2 = RecordingDrop.Config()
    model = cfg.make()
    last = model.drop if isinstance(model, ShallowConvNet) else model.drop2
    assert isinstance(last, RecordingDrop)
    # Each network's __init__ warms its features on a single zero window.
    assert [shape[0] for shape in last.shapes] == [1]


@pytest.mark.parametrize(
    "model_type",
    [MultiScaleEEGNet, ShallowConvNet, AttentionEEGNet],
)
def test_constructor_dummy_updates_every_batch_norm_running_buffer(
    model_type: type[MultiScaleEEGNet | ShallowConvNet | AttentionEEGNet],
) -> None:
    cfg = _small(model_type)
    with host_agnostic_numerics(), PinnedRandom():
        model = cfg.make()
    norms = [part for part in model.modules() if isinstance(part, torch.nn.BatchNorm2d)]
    assert norms
    for norm in norms:
        assert norm.momentum is not None
        assert norm.running_mean is not None
        assert norm.running_var is not None
        assert norm.num_batches_tracked is not None
        assert norm.num_batches_tracked == 1
        assert tensor_bits_equal(norm.running_mean, torch.zeros_like(norm.running_mean))
        assert tensor_bits_equal(
            norm.running_var,
            torch.full_like(norm.running_var, 1.0 - norm.momentum),
        )


@pytest.mark.parametrize(
    "model_type",
    [MultiScaleEEGNet, ShallowConvNet, AttentionEEGNet],
)
def test_model_init_and_forward_match_golden(
    model_type: type[MultiScaleEEGNet | ShallowConvNet | AttentionEEGNet],
) -> None:
    with host_agnostic_numerics(), PinnedRandom():
        model = _small(model_type).make()
        record = model_record(model, prefix="init")
        model.eval()
        # Every network's Conv2d requires a singleton input plane.
        media = torch.arange(4 * 3 * 100).reshape(4, 1, 3, 100).float() / 100
        with torch.no_grad():
            record["init/logits"] = model(media)
    assert_tensor_golden_part(
        _CWD / "testdata" / f"{model_type.__name__.lower()}.pt",
        prefix="init/",
        record=record,
    )


@pytest.mark.parametrize(
    "model_type",
    [MultiScaleEEGNet, ShallowConvNet, AttentionEEGNet],
)
def test_complete_model_traces_and_places_its_forward(
    model_type: type[MultiScaleEEGNet | ShallowConvNet | AttentionEEGNet],
) -> None:
    cfg = model_type.Config(3, 8)
    cfg.num_samples = 100
    cfg.channels_hidden = 2
    if isinstance(cfg, (MultiScaleEEGNet.Config, AttentionEEGNet.Config)):
        cfg.channels_projection = 7
    if isinstance(cfg, AttentionEEGNet.Config):
        cfg.reduction = 2
    # All three model __init__ methods fix one input plane; their _features
    # methods derive the pooling widths and depthwise channel ties.
    media = torch.randn(5, 1, 3, 100, requires_grad=True)
    model = cfg.make()
    assert cost(cfg, media).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, media)


def test_default_gate_traces_and_places_its_forward() -> None:
    cfg = _as(AttentionEEGNet.Config().gate, SqueezeExcitation.Config)
    cfg.channels_in = 5
    cfg.channels_hidden = 2
    # SqueezeExcitation.forward requires collapsed spatial height one.
    media = torch.randn(3, 5, 1, 4, requires_grad=True)
    gate = cfg.make()
    assert cost(cfg, media).params == sum(p.numel() for p in gate.parameters())
    assert_forward_placed(gate, media)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
