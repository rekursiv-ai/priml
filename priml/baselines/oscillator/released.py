"""Stop the observed mass at rest when the forecast starts, then let it go."""

from __future__ import annotations

from dataclasses import field, replace
from typing import TYPE_CHECKING, override

from configgle import Makeable, Makes2
from torch import Tensor

import torch

from priml.baselines.oscillator.chained import ChainedData, ChainedDynamics


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.oscillator.forced import ForcedDynamics
    from priml.baselines.oscillator.regimes import EvaluatorEpisodes


def at_rest(state: Tensor) -> Tensor:
    """Put the observed mass at zero with no velocity; hidden state is untouched."""
    return torch.cat((torch.zeros_like(state[..., :2]), state[..., 2:]), dim=-1)


class ReleasedDynamics(ChainedDynamics):
    """Part six's motion whose forecasts begin from the release."""

    class Config(Makes2["ReleasedDynamics"], ChainedDynamics.Config):
        pass

    @override
    def forecast(self, state: Tensor, *, coefficients: Tensor, steps: int) -> Tensor:
        """Release the observed mass, then roll out part six's motion."""
        return super().forecast(at_rest(state), coefficients=coefficients, steps=steps)


class ReleasedData(ChainedData):
    """Part six without its outage; only the scored futures contain the release."""

    class Config(Makes2["ReleasedData"], ChainedData.Config):
        dynamics: ForcedDynamics.Config = field(
            default_factory=lambda: ReleasedDynamics.Config(),  # noqa: PLW0108 -- Keep the concrete factory return type.
        )
        """Undisturbed motion inside the history; forecasts start from the release."""

        pred_len: int = 64
        """Later steps amplify fit errors, so the history no longer fixes them."""

        recent_steps: tuple[int, int] = (112, 176)
        """Inclusive range of states after the last change."""

        outage: tuple[int, int] = (0, 0)
        """No outage: the release already removes the motion a forecast could continue."""

    @override
    def sample(
        self,
        *,
        count: int,
        seed: int,
        domain: Makeable[Callable[[Tensor], Tensor]] | None = None,
    ) -> EvaluatorEpisodes:
        """Part six's draw with a released future in ``states``.

        ``label`` keeps the readings of the undisturbed future, so a training
        pool never shows a release.
        """
        episode = super().sample(count=count, seed=seed, domain=domain)
        steps = self.config.seq_len
        history = episode.states[:, :steps]
        # Release here too: the calibration swaps in dynamics that do not.
        future = self.dynamics.forecast(
            at_rest(history[:, -1]),
            coefficients=episode.after,
            steps=self.config.pred_len,
        )
        return replace(episode, states=torch.cat((history, future), dim=1))
