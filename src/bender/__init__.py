"""bender — a research framework for network bending of diffusion models.

Two distinct kinds of bending, kept separate throughout the codebase:

* **Representation bending** — transforms the latent ``x_t`` *between* denoising
  steps, via the diffusers pipeline's ``callback_on_step_end``. Model-agnostic.
  This is the primary, fully-supported path.
* **Activation bending** — transforms intermediate tensors *inside* the UNet
  during a forward pass, via ``register_forward_hook``. Reserved; not yet
  implemented (raises a clear error).

Public API (ad-hoc / Python usage)::

    import bender as nb

    bend = nb.make_bend("rotate", schedule=[10], angle=45)
    result = nb.generate(
        prompt="a photograph of an astronaut riding a horse",
        seed=0,
        bends=[bend],
    )
    result.save("outputs/demo")

See ``bender.runner`` for batch YAML sweeps and ``README.md`` for extension
points.
"""

from __future__ import annotations

# Defined before any submodule imports below: the adapters package imports it at
# module load time (``from .. import __version__``), and that import is triggered
# by the ``from .adapters.base import ...`` line further down.
__version__ = "0.1.0"

from .transforms.base import (
    Transform,
    register_transform,
    get_transform,
    build_transform,
    available_transforms,
)

# Importing the transforms package triggers registration of all built-in
# category modules (geometric, arithmetic, stochastic, thresholding).
from . import transforms as _transforms  # noqa: F401

from .schedule import Schedule
from .bend import Bend, BendKind, make_bend
from .adapters.base import ModelAdapter, GenerationResult, get_adapter, available_adapters
from . import adapters as _adapters  # noqa: F401  (registers built-in adapters)
from .api import generate

__all__ = [
    "Transform",
    "register_transform",
    "get_transform",
    "build_transform",
    "available_transforms",
    "Schedule",
    "Bend",
    "BendKind",
    "make_bend",
    "ModelAdapter",
    "GenerationResult",
    "get_adapter",
    "available_adapters",
    "generate",
]
