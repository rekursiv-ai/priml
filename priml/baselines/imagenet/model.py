"""ResNet-50 as ffcv-imagenet trains it: torchvision's module, BlurPool'd.

The reference builds ``torchvision.models.resnet50`` and wraps every strided
convolution with at least 16 input channels in a fixed 3x3 binomial blur.
``exp000`` reproduces that module bit-for-bit, so the model is torchvision's
rather than a priml rewrite; a fork that wants priml's ``ResNet`` supplies it
in the same slot.

References:
  https://github.com/libffcv/ffcv-imagenet/blob/main/train_imagenet.py
    License: ``LICENSES/ffcv-imagenet``.
  https://arxiv.org/abs/1904.11486
    Zhang 2019. Making convolutional networks shift-invariant again.

"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from typing import TYPE_CHECKING, cast, override

from configgle import Fig, Makeable, PartialConfig
from torch import Tensor, nn
from torch.nn import functional

import torch


if TYPE_CHECKING:
    from torchvision.models import resnet
else:
    from wrapt import lazy_import

    # ~400 ms; only the builder needs it.
    resnet = lazy_import("torchvision.models.resnet")


class BlurPoolConv2d(nn.Module):
    """A convolution preceded by a fixed 3x3 binomial blur, per input channel."""

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__()
        kernel = torch.tensor([[[[1, 2, 1], [2, 4, 2], [1, 2, 1]]]]) / 16.0
        self.conv = conv
        self.blur_filter: Tensor
        self.register_buffer("blur_filter", kernel.repeat(conv.in_channels, 1, 1, 1))

    @override
    def forward(self, x: Tensor) -> Tensor:
        blurred = functional.conv2d(
            x,
            self.blur_filter,
            stride=1,
            padding=(1, 1),
            groups=self.conv.in_channels,
            bias=None,
        )
        return self.conv.forward(blurred)


def apply_blurpool(module: nn.Module) -> None:
    """Wrap every strided convolution with >= 16 input channels in a blur.

    ffcv-imagenet's rule, verbatim; a fork changing it changes the model.

    Args:
      module: Module rewritten in place.

    """
    for name, child in module.named_children():
        if (
            isinstance(child, nn.Conv2d)
            and max(child.stride) > 1
            and child.in_channels >= 16
        ):
            setattr(module, name, BlurPoolConv2d(child))
        else:
            apply_blurpool(child)


class TorchvisionResNet(nn.Module):
    """A torchvision ResNet, optionally BlurPool'd, called with ``media``."""

    class Config(Fig["TorchvisionResNet"]):
        arch: Makeable[Callable[..., nn.Module]] = field(
            default_factory=lambda: PartialConfig(resnet.resnet50),
        )
        """torchvision builder, called with ``num_classes``."""

        channels_out: int = 1_000
        """Classes; torchvision's ``num_classes``."""

        use_blurpool: bool = True
        """Blur before every strided convolution, as in ffcv-imagenet."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.net = config.arch.make()(num_classes=config.channels_out)
        if config.use_blurpool:
            apply_blurpool(self.net)

    @override
    def forward(self, media: Tensor) -> Tensor:
        return cast(Tensor, self.net(media))
