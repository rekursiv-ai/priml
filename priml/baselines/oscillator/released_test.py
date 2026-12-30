"""Check that only the scored futures contain the release."""

import torch

from priml.baselines.oscillator.chained import ChainedData
from priml.baselines.oscillator.released import ReleasedData, at_rest


def test_release_changes_only_the_scored_future() -> None:
    geometry = {
        "seq_len": 48,
        "pred_len": 8,
        "recent_steps": (12, 14),
        "segment_steps": (8, 10),
        "outage": (0, 0),
    }
    data = ReleasedData.Config(**geometry).make()
    released = data.sample(count=3, seed=5)
    plain = ChainedData.Config(**geometry).make().sample(count=3, seed=5)
    assert torch.equal(released.windows.media, plain.windows.media)
    assert torch.equal(released.windows.label, plain.windows.label)
    assert torch.equal(released.states[:, :48], plain.states[:, :48])
    assert not torch.allclose(released.states[:, 48:, 0], plain.states[:, 48:, 0])
    oracle = data.dynamics.forecast(
        released.states[:, 47],
        coefficients=released.after,
        steps=8,
    )
    assert torch.equal(oracle, released.states[:, 48:])


def test_at_rest_keeps_the_hidden_state() -> None:
    state = torch.arange(1.0, 9.0)[None]
    assert at_rest(state).tolist() == [[0, 0, 3, 4, 5, 6, 7, 8]]
    assert state[0, 0] == 1


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
