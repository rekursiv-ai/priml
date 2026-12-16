"""LPIPS perceptual loss for videos."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import warnings

from configgle import Fig
from torch import Tensor, nn

import torch


if TYPE_CHECKING:
    import lpips

    from priml.loss.custom_types import LossOutput
else:
    from wrapt import lazy_import

    lpips = lazy_import("lpips")


class LPIPSLoss(nn.Module):
    """LPIPS perceptual loss for videos."""

    class Config(Fig["LPIPSLoss"]):
        max_num_random_frames: int = 2
        """Maximum number of random frames to subsample per video."""

        net: str = "vgg"
        """Backbone network for LPIPS ("vgg", "alex", "squeeze")."""

    def __init__(self, config: Config):
        super().__init__()
        self.max_num_random_frames = config.max_num_random_frames
        self.lpips_criterion = _lpips(config.net, pretrained=True)

    @override
    def forward(
        self,
        model_output: Tensor,
        *,
        x: Tensor,
        xhat: Tensor,
        **batch: object,
    ) -> LossOutput:
        """Compute LPIPS on subsampled frames (pointwise).

        Args:
          model_output: Model output (ignored, use xhat instead).
          x: [B, C, T, H, W] video tensor.
          xhat: [B, C, T, H, W] reconstructed video tensor.
          **batch: Additional batch keys (ignored).

        Returns:
          loss: Dict with pointwise loss [B], one entry per input sample.

        """
        del model_output, batch
        if x.ndim != 5:
            raise ValueError(f"LPIPSLoss needs a 5D video, got shape {tuple(x.shape)}.")

        # Subsample unique random frames (at most max_num_random_frames or total frames)
        num_frames = x.shape[-3]
        num_sample_frames = min(self.max_num_random_frames, num_frames)
        rand_indices = torch.randperm(num_frames, device=x.device)[:num_sample_frames]

        x_sub = x[:, :, rand_indices, :, :]
        xhat_sub = xhat[:, :, rand_indices, :, :]

        # Reshape to [B*T, C, H, W] for LPIPS.
        b, c, t, h, w = x_sub.shape
        x_sub = x_sub.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        xhat_sub = xhat_sub.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)

        # LPIPS returns [B*T, 1, 1, 1].
        loss = self.lpips_criterion(x_sub, xhat_sub)

        # Reshape back to [B, T] and mean over frames → [B].
        loss = loss.reshape(b, t).mean(dim=1)

        return {"loss": loss}


def _lpips(net: str, *, pretrained: bool) -> lpips.LPIPS:
    """Build ``lpips.LPIPS``; ``pretrained=False`` gives a random trunk and head."""
    with warnings.catch_warnings():
        # `lpips` reaches torchvision through its legacy ``pretrained=`` argument,
        # which torchvision deprecation-warns on every construction. The call is
        # lpips's, not ours, so the filter sits at the one site that makes it.
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            module=r"torchvision\.models\._utils",
        )
        return lpips.LPIPS(
            net=net,
            pretrained=pretrained,
            pnet_rand=not pretrained,
            verbose=False,
        )
