"""Geometric transforms: operate on the spatial layout of ``(B, C, H, W)`` tensors."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .base import Transform, register_transform


@register_transform("rotate")
class Rotate(Transform):
    """Rotate the spatial (H, W) plane by ``angle`` degrees about the center.

    Uses ``affine_grid`` + ``grid_sample`` so arbitrary angles work. The sample
    grid is computed in fp32 (grid_sample is unstable in fp16) and the result is
    cast back to the input dtype.

    Parameters
    ----------
    angle : float
        Rotation angle in degrees (counter-clockwise).
    padding_mode : {"zeros", "border", "reflection"}
        How to fill pixels that rotate in from outside the frame.
    """

    def __init__(self, angle: float = 0.0, padding_mode: str = "zeros") -> None:
        super().__init__(angle=angle, padding_mode=padding_mode)
        self.angle = float(angle)
        self.padding_mode = padding_mode

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() != 4:
            raise ValueError(
                f"rotate expects a (B, C, H, W) tensor, got shape {tuple(tensor.shape)}"
            )
        orig_dtype = tensor.dtype
        x = tensor.float()
        b = x.shape[0]
        theta = math.radians(self.angle)
        cos, sin = math.cos(theta), math.sin(theta)
        mat = torch.tensor(
            [[cos, -sin, 0.0], [sin, cos, 0.0]],
            dtype=torch.float32,
            device=x.device,
        ).unsqueeze(0).repeat(b, 1, 1)
        grid = F.affine_grid(mat, list(x.shape), align_corners=False)
        out = F.grid_sample(
            x, grid, mode="bilinear", padding_mode=self.padding_mode, align_corners=False
        )
        return out.to(orig_dtype)


@register_transform("flip")
class Flip(Transform):
    """Mirror the tensor along an axis.

    Parameters
    ----------
    axis : {"horizontal", "vertical"}
        ``horizontal`` flips left/right (W), ``vertical`` flips top/bottom (H).
    """

    def __init__(self, axis: str = "horizontal") -> None:
        super().__init__(axis=axis)
        if axis not in ("horizontal", "vertical"):
            raise ValueError("axis must be 'horizontal' or 'vertical'")
        self.axis = axis

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        dim = -1 if self.axis == "horizontal" else -2
        return torch.flip(tensor, dims=[dim])
