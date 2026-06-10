"""Transform category modules.

Importing this package imports every category module, which registers all the
built-in transforms via their ``@register_transform`` decorators. To add a new
transform, add a registered class to the relevant category module below; to add
a new *category*, create a new module and import it here.
"""

from __future__ import annotations

from .base import (  # noqa: F401
    Transform,
    register_transform,
    get_transform,
    build_transform,
    available_transforms,
)

# Category modules — importing them populates the transform registry.
from . import geometric  # noqa: F401
from . import arithmetic  # noqa: F401
from . import stochastic  # noqa: F401
from . import thresholding  # noqa: F401
