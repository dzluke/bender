"""Arithmetic transforms: elementwise scalar operations on the tensor values."""

from __future__ import annotations

from typing import Optional

import torch

from .base import Transform, register_transform


@register_transform("scalar_add")
class ScalarAdd(Transform):
    """Add a constant ``value`` to every element.

    On a latent this shifts the whole representation — a strong, very visible
    bend at moderate-to-large values.
    """

    def __init__(self, value: float = 0.0) -> None:
        super().__init__(value=value)
        self.value = float(value)

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor + self.value


@register_transform("multiply")
class Multiply(Transform):
    """Scale every element by ``factor`` (contrast/energy of the latent)."""

    def __init__(self, factor: float = 1.0) -> None:
        super().__init__(factor=factor)
        self.factor = float(factor)

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor * self.factor


@register_transform("clamp")
class Clamp(Transform):
    """Clamp values to ``[min, max]``. Either bound may be ``None`` (one-sided)."""

    def __init__(self, min: Optional[float] = None, max: Optional[float] = None) -> None:
        super().__init__(min=min, max=max)
        if min is None and max is None:
            raise ValueError("clamp requires at least one of min/max")
        self.min = None if min is None else float(min)
        self.max = None if max is None else float(max)

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.clamp(tensor, min=self.min, max=self.max)
