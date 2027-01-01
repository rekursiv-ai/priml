"""Tests for linear module."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

from torch.distributed.tensor import Replicate, Shard

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model import linear
from priml.model.init import kaiming_uniform
from priml.model.linear import EnsembleLinear, Linear, scaled_linear
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.golden import assert_pprint_golden


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_linear_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="linear",
        config=Linear.Config(4, 3),
    )


def test_linear_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="linear",
        build_module=lambda: Linear.Config(3, channels_out=2).make(),
        build_input=lambda: weyl_randn(2, 4, 3),
        seed=0,
    )


def test_linear_injected_kernel_receives_parameters_and_input() -> None:
    calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []

    def kernel(
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        calls.append((input, weight, bias))
        return torch.nn.functional.linear(input, weight, bias)

    module = Linear.Config(3, 2, bias=True, linear_fn=kernel).make()
    inputs = torch.randn(2, 3)

    assert torch.equal(
        module(inputs),
        torch.nn.functional.linear(inputs, module.weight, module.bias),
    )
    assert calls == [(inputs, module.weight, module.bias)]


def test_ensemble_linear_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="ensemble_linear",
        config=EnsembleLinear.Config(4, channels_out=3, num_ensemble=2),
    )


def test_ensemble_linear_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="ensemble_linear",
        build_module=lambda: EnsembleLinear.Config(
            3,
            channels_out=2,
            num_ensemble=2,
        ).make(),
        build_input=lambda: weyl_randn(2, 4, 3),
        seed=0,
    )


def test_linear():
    m = Linear.Config(32, 64).make()
    x = torch.randn(2, 8, 32)
    assert m(x).shape == (2, 8, 64)
    assert m.bias is None


def test_linear_bias():
    m = Linear.Config(32, 64, bias=True).make()
    assert m.bias is not None
    assert torch.equal(m.bias, torch.zeros(64))


def test_linear_builds_its_parameters_on_the_configured_device() -> None:
    config = Linear.Config()
    config.channels_in = 3
    config.channels_out = 2
    config.bias = True
    config.device = "meta"
    module = config.make()
    assert module.bias is not None
    assert module.weight.device == module.bias.device == torch.device("meta")


@pytest.mark.parametrize("config_type", [Linear.Config, EnsembleLinear.Config])
def test_linear_module_records_its_shard_style(
    config_type: type[Linear.Config | EnsembleLinear.Config],
) -> None:
    config = config_type()
    config.channels_in = 3
    config.channels_out = 2
    if isinstance(config, EnsembleLinear.Config):
        config.num_ensemble = 4
    assert config.make().shard is None
    config.shard = "colwise"
    assert config.make().shard == "colwise"


def test_ensemble_linear_scales_every_member_by_its_depth() -> None:
    config = EnsembleLinear.Config()
    config.channels_in = 3
    config.channels_out = 2
    config.num_ensemble = 4
    torch.manual_seed(7)
    shallow = config.make()
    config.depth_index = ((3, 5),)
    torch.manual_seed(7)
    deep = config.make()
    assert shallow.weight.abs().min() > 0
    assert torch.equal(deep.weight, shallow.weight / 2)


@pytest.mark.parametrize("channels_in", [7, 352])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_linear_none_bias_initializer_uses_torch_fan_in_uniform(
    channels_in: int,
    dtype: torch.dtype,
) -> None:
    # At fan-in 352, torch's reciprocal square root differs from pow(-0.5).
    torch.manual_seed(19)
    expected = torch.nn.Linear(channels_in, 5, bias=True, dtype=dtype)
    expected_rng = torch.get_rng_state()

    torch.manual_seed(19)
    actual = Linear.Config(
        channels_in=channels_in,
        channels_out=5,
        bias=True,
        dtype=dtype,
        init_bias=None,
    ).make()

    assert torch.equal(actual.weight, expected.weight)
    assert actual.bias is not None
    assert expected.bias is not None
    assert torch.equal(actual.bias, expected.bias)
    assert torch.equal(torch.get_rng_state(), expected_rng)


def test_linear_reset_draws_a_widened_bias_in_its_construction_dtype() -> None:
    """Torch steps the generator differently for float64, so the draw stays float32."""
    config = Linear.Config()
    config.channels_in = 7
    config.channels_out = 5
    config.bias = True
    config.init_weight = torch.nn.init.zeros_
    config.init_bias = None
    torch.manual_seed(19)
    built = config.make()
    assert built.bias is not None
    expected = built.bias.detach().clone()
    expected_rng = torch.get_rng_state()
    assert expected.abs().max() > 0

    widened = built.double()
    assert widened.bias is not None
    torch.manual_seed(19)
    widened.reset_parameters()

    assert widened.bias.dtype == torch.float64
    assert torch.equal(widened.bias, expected.double())
    assert torch.get_rng_state().equal(expected_rng)


def test_linear_reset_preserves_construction_dtype_bias_draw_after_cast() -> None:
    """A moved module resets as though torch initialized before the dtype cast."""
    config = Linear.Config(
        channels_in=7,
        channels_out=5,
        bias=True,
        init_weight=kaiming_uniform,
        init_bias=None,
    )
    torch.manual_seed(19)
    expected = config.make().to(torch.bfloat16)
    expected_state = {
        name: value.clone() for name, value in expected.state_dict().items()
    }
    expected_rng = torch.get_rng_state()

    torch.manual_seed(19)
    actual = config.make().to(torch.bfloat16)
    torch.manual_seed(19)
    actual.reset_parameters()

    assert torch.get_rng_state().equal(expected_rng)
    for name, value in actual.state_dict().items():
        assert torch.equal(value, expected_state[name]), name


def test_zero_fan_in_bias_matches_torch_and_retains_rng() -> None:
    torch.manual_seed(19)
    with pytest.warns(UserWarning, match="zero-element"):
        expected = torch.nn.Linear(0, 3)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(19)
    with pytest.warns(UserWarning, match="zero-element"):
        actual = Linear.Config(0, 3, bias=True, init_bias=None).make()
    assert actual.bias is not None
    assert expected.bias is not None
    assert torch.equal(actual.bias, expected.bias)
    assert torch.equal(torch.get_rng_state(), expected_rng)


def test_linear_channels_infer_from_out():
    m = Linear.Config(channels_out=64).make()
    assert m.in_features == 64


def test_linear_channels_infer_from_in():
    m = Linear.Config(channels_in=64).make()
    assert m.out_features == 64


def test_linear_forward_accepts_messages_and_rejects_positional_extras():
    m = Linear.Config(32, 32).make()
    x = torch.randn(2, 8, 32)
    assert m(x, key="val").shape == (2, 8, 32)
    with pytest.raises(TypeError):
        m(x, "extra")


def test_linear_reset_parameters():
    m = Linear.Config(32, 32).make()
    m.reset_parameters()


def test_linear_arbitrary_batch_dims():
    """Linear supports arbitrary leading batch dims."""
    m = Linear.Config(16, 32).make()
    x = torch.randn(2, 3, 4, 8, 16)
    assert m(x).shape == (2, 3, 4, 8, 32)


def test_ensemble_linear_infers_either_channel_boundary() -> None:
    assert EnsembleLinear.Config(channels_in=64).finalize().channels_out == 64
    assert EnsembleLinear.Config(channels_out=32).finalize().channels_in == 32


def test_ensemble_linear():
    m = EnsembleLinear.Config(channels_in=64, channels_out=16, num_ensemble=4).make()
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 4, 16)


def test_ensemble_linear_with_bias():
    m = EnsembleLinear.Config(
        channels_in=64,
        channels_out=16,
        num_ensemble=4,
        bias=True,
    ).make()
    assert m.bias is not None
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 4, 16)


def test_a_layers_output_is_one_width_until_its_owner_splits_it() -> None:
    assert Linear.Config(3, 4).make().output_sizes == [4]
    assert EnsembleLinear.Config(3, 4, num_ensemble=5).make().output_sizes == [20]


def test_scaled_linear_scales_the_whole_output() -> None:
    x, weight, bias = torch.randn(4, 3), torch.randn(2, 3), torch.randn(2)
    expected = (x @ weight.T + bias) * 0.5
    torch.testing.assert_close(scaled_linear(x, weight, bias, scale=0.5), expected)


def test_ensemble_linear_reset():
    m = EnsembleLinear.Config(channels_in=64, channels_out=16, num_ensemble=4).make()
    m.reset_parameters()


def test_ensemble_parallel_style_shards_parameters_and_installs_input_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = EnsembleLinear.Config(4, 3, num_ensemble=2, bias=True).make()
    mesh = cast("DeviceMesh", object())
    distributed: list[tuple[torch.Tensor, object]] = []
    hooked_inputs: list[tuple[object, ...]] = []

    def distribute(
        tensor: torch.Tensor,
        device_mesh: DeviceMesh,
        placements: object,
    ) -> torch.Tensor:
        assert device_mesh is mesh
        distributed.append((tensor, placements))
        return tensor

    def replicate(
        device_mesh: DeviceMesh,
        hooked_module: torch.nn.Module,
        inputs: tuple[object, ...],
    ) -> tuple[object, ...]:
        assert device_mesh is mesh
        assert hooked_module is module
        hooked_inputs.append(inputs)
        return inputs

    monkeypatch.setattr(linear, "distribute_tensor", distribute)
    monkeypatch.setattr(linear, "_replicate_input", replicate)

    style = module.tensor_parallel_style()
    assert style._apply(module, mesh) is module
    module(torch.randn(2, 4))

    assert [placements for _, placements in distributed] == [[Shard(0)], [Shard(0)]]
    assert len(hooked_inputs) == 1


def test_ensemble_parallel_input_is_replicated(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = cast("DeviceMesh", object())

    class FakeDTensor:
        def __init__(self, local: object) -> None:
            self.local = local
            self.redistributions: list[tuple[DeviceMesh, object]] = []

        @classmethod
        def from_local(
            cls,
            local: object,
            device_mesh: DeviceMesh,
            placements: object,
            *,
            run_check: bool,
        ) -> FakeDTensor:
            assert device_mesh is mesh
            assert placements == [Replicate()]
            assert run_check is False
            return cls(local)

        def redistribute(
            self,
            device_mesh: DeviceMesh,
            placements: object,
        ) -> FakeDTensor:
            self.redistributions.append((device_mesh, placements))
            return self

    monkeypatch.setattr(linear, "DTensor", FakeDTensor)
    local = torch.randn(2, 4)

    replicated, extra = linear._replicate_input(
        mesh,
        torch.nn.Identity(),
        cast(tuple[torch.Tensor, ...], (local, "extra")),
    )
    assert isinstance(replicated, FakeDTensor)
    assert replicated.local is local
    assert extra == "extra"

    (redistributed,) = linear._replicate_input(mesh, torch.nn.Identity(), (replicated,))
    assert redistributed is replicated
    assert replicated.redistributions == [(mesh, [Replicate()])]


@pytest.mark.parametrize(
    "config",
    [
        Linear.Config(4, 3),
        Linear.Config(4, 3, bias=True),
        EnsembleLinear.Config(4, 3, num_ensemble=5, bias=True),
    ],
)
def test_linear_traces_and_follows_its_input_device(
    config: Linear.Config | EnsembleLinear.Config,
) -> None:
    module = config.make()
    inputs = torch.randn(2, 4, requires_grad=True)
    assert cost(config, inputs).params == sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
