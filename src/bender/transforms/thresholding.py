"""Thresholding / quantization transforms."""

from __future__ import annotations

import torch

from .base import Transform, register_transform


@register_transform("threshold")
class Threshold(Transform):
    """Gate or binarize values relative to ``threshold``.

    Parameters
    ----------
    threshold : float
        The cut value.
    mode : {"zero_below", "binarize", "clamp_below"}
        * ``zero_below``  — set elements with ``abs(x) < threshold`` to 0
          (sparsifies the latent; classic network-bending gate).
        * ``binarize``    — map ``x`` to ``+1`` where ``x >= threshold`` else ``-1``.
        * ``clamp_below`` — raise elements below ``threshold`` up to ``threshold``.
    """

    def __init__(self, threshold: float = 0.0, mode: str = "zero_below") -> None:
        super().__init__(threshold=threshold, mode=mode)
        if mode not in ("zero_below", "binarize", "clamp_below"):
            raise ValueError(
                "mode must be one of 'zero_below', 'binarize', 'clamp_below'"
            )
        self.threshold = float(threshold)
        self.mode = mode

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.mode == "zero_below":
            mask = (tensor.abs() >= self.threshold).to(tensor.dtype)
            return tensor * mask
        if self.mode == "binarize":
            return torch.where(
                tensor >= self.threshold,
                torch.ones_like(tensor),
                -torch.ones_like(tensor),
            )
        # clamp_below
        return torch.clamp(tensor, min=self.threshold)


@register_transform("quantize")
class Quantize(Transform):
    """Quantize values into ``levels`` evenly-spaced bins across the tensor's range.

    Posterizes the latent; low level counts give a blocky, banded look.

    Parameters
    ----------
    levels : int
        Number of quantization levels (>= 2).
    """

    def __init__(self, levels: int = 8) -> None:
        super().__init__(levels=levels)
        if levels < 2:
            raise ValueError("levels must be >= 2")
        self.levels = int(levels)

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        lo = tensor.amin()
        hi = tensor.amax()
        span = (hi - lo).clamp_min(1e-8)
        norm = (tensor - lo) / span
        quant = torch.round(norm * (self.levels - 1)) / (self.levels - 1)
        return quant * span + lo
