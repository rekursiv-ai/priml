"""Check that a trained world model is rebuilt with its checkpointed weights."""

from pathlib import Path
from pickle import UnpicklingError

import pytest
import torch

from priml.baselines.craftax.world_model.checkpoint import load_world_model, model_state
from priml.baselines.craftax.world_model.experiments import WorldModelLoop, exp_smoke
from priml.model.linear import Linear


def test_load_world_model_restores_weights_and_applies_overrides(
    tmp_path: Path,
) -> None:
    torch.manual_seed(1)
    saved = exp_smoke().step.model.make()
    torch.save({"step": {"model": saved.state_dict()}, "rng": {}}, tmp_path / "s.pt")
    torch.manual_seed(2)
    model, config = load_world_model(
        "priml.baselines.craftax.world_model.experiments.exp_smoke",
        tmp_path / "s.pt",
        overrides=["dataset.sampler_seed=3"],
    )
    assert not model.training
    assert config.dataset.sampler_seed == 3
    assert str(config.dataset.corpus).endswith("smoke/corpora/smoke.json")
    for (name, ours), theirs in zip(
        model.state_dict().items(),
        saved.state_dict().values(),
        strict=True,
    ):
        assert torch.equal(ours, theirs), name


@pytest.mark.parametrize(
    "experiment",
    [
        "priml.baselines.craftax.experiments.exp_smoke",
        "priml.baselines.craftax.world_model.checkpoint_test.smoke_on_a_linear",
    ],
)
def test_an_experiment_training_another_model_is_refused(
    experiment: str,
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError, match="does not train a WorldModel"):
        load_world_model(experiment, tmp_path / "absent.pt")


def test_a_checkpoint_of_more_than_tensors_and_plain_containers_is_refused(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "s.pt"
    torch.save({"step": {"model": {}}, "written_to": tmp_path}, checkpoint)
    with pytest.raises(UnpicklingError, match="Weights only"):
        model_state(checkpoint)


def smoke_on_a_linear() -> WorldModelLoop.Config:
    """Return exp_smoke training a linear map instead of a world model."""
    config = exp_smoke()
    config.step.model = Linear.Config(channels_in=2, channels_out=3)
    return config


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
