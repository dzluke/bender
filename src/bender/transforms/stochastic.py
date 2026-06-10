"""Stochastic transforms: inject randomness in a reproducible way.

Stochastic transforms take an explicit ``seed`` so a bend is reproducible from
its recorded params. When ``seed`` is ``None`` the framework still works but the
exact noise is not reproducible — prefer setting a seed for experiments.
"""

from __future__ import annotations

from typing import Optional

import torch

from .base import Transform, register_transform


def _generator_for(tensor: torch.Tensor, seed: Optional[int]) -> Optional[torch.Generator]:
    if seed is None:
        return None
    gen = torch.Generator(device=tensor.device)
    gen.manual_seed(int(seed))
    return gen


@register_transform("gaussian_noise")
class GaussianNoise(Transform):
    """Add zero-mean Gaussian noise with standard deviation ``std``.

    Parameters
    ----------
    std : float
        Standard deviation of the added noise (in latent units).
    seed : int, optional
        Seed for the noise so the bend is reproducible.
    """

    def __init__(self, std: float = 1.0, seed: Optional[int] = None) -> None:
        super().__init__(std=std, seed=seed)
        self.std = float(std)
        self.seed = seed

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        gen = _generator_for(tensor, self.seed)
        # randn in fp32 then cast keeps the distribution well-formed in fp16.
        noise = torch.randn(
            tensor.shape, generator=gen, device=tensor.device, dtype=torch.float32
        )
        return tensor + (noise * self.std).to(tensor.dtype)


@register_transform("dropout")
class Dropout(Transform):
    """Randomly zero a fraction ``p`` of elements (no rescaling).

    Parameters
    ----------
    p : float
        Probability in [0, 1) that each element is zeroed.
    seed : int, optional
        Seed for the mask so the bend is reproducible.
    """

    def __init__(self, p: float = 0.5, seed: Optional[int] = None) -> None:
        super().__init__(p=p, seed=seed)
        if not 0.0 <= p < 1.0:
            raise ValueError("p must be in [0, 1)")
        self.p = float(p)
        self.seed = seed

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        gen = _generator_for(tensor, self.seed)
        probs = torch.rand(
            tensor.shape, generator=gen, device=tensor.device, dtype=torch.float32
        )
        mask = (probs >= self.p).to(tensor.dtype)
        return tensor * mask
