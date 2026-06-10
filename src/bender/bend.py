"""The ``Bend`` abstraction: bind a ``Transform`` to a target during generation.

A ``Bend`` is the unit the runner installs. It declares:

* **kind** — ``representation`` (transform the latent ``x_t`` between denoising
  steps) or ``activation`` (transform a UNet submodule's output via a forward
  hook). Only ``representation`` is implemented in Phase 1; ``activation`` is
  reserved and raises a clear "not yet implemented" error if used.
* **schedule** — which denoising steps it fires on (see :mod:`bender.schedule`).
* **transform** — the parameterized tensor->tensor operation to apply.
* **module_path** — for ``activation`` bends only: the UNet submodule to hook
  (e.g. ``"down_blocks.1.attentions.0"``). Must be ``None`` for representation
  bends.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch

from .schedule import Schedule, ScheduleSpec
from .transforms.base import Transform, build_transform


class BendKind(str, enum.Enum):
    """What a bend operates on. Keep these two concepts strictly separate."""

    REPRESENTATION = "representation"
    ACTIVATION = "activation"


@dataclass
class Bend:
    """Binds a :class:`Transform` to a generation target on a :class:`Schedule`."""

    transform: Transform
    schedule: Schedule = field(default_factory=Schedule.all)
    kind: BendKind = BendKind.REPRESENTATION
    module_path: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, BendKind):
            self.kind = BendKind(self.kind)
        if self.kind is BendKind.ACTIVATION and not self.module_path:
            raise ValueError(
                "activation bends require a 'module_path' naming the UNet submodule to hook"
            )
        if self.kind is BendKind.REPRESENTATION and self.module_path is not None:
            raise ValueError(
                "representation bends operate on the latent x_t; 'module_path' is not allowed"
            )

    def applies_at(self, step_index: int, total_steps: int) -> bool:
        return self.schedule.fires_on(step_index, total_steps)

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.transform(tensor)

    def describe(self) -> Dict[str, Any]:
        """JSON-serializable description for metadata sidecars."""
        return {
            "kind": self.kind.value,
            "transform": self.transform.describe(),
            "schedule": self.schedule.spec,
            "module_path": self.module_path,
        }


def make_bend(
    transform: str,
    *,
    schedule: ScheduleSpec = "all",
    kind: str | BendKind = BendKind.REPRESENTATION,
    module_path: Optional[str] = None,
    **params: Any,
) -> Bend:
    """Convenience factory used by the Python API and config parser.

    Example::

        make_bend("rotate", schedule=[10], angle=45)
        make_bend("gaussian_noise", schedule={"type": "range", "start": 5, "end": 15},
                  std=2.0, seed=0)

    ``transform`` is the registered transform name; ``**params`` are its
    keyword parameters; ``schedule`` is any spec accepted by
    :meth:`Schedule.parse`.
    """
    return Bend(
        transform=build_transform(transform, **params),
        schedule=Schedule.parse(schedule),
        kind=BendKind(kind) if not isinstance(kind, BendKind) else kind,
        module_path=module_path,
    )
