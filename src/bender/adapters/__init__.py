"""Model adapters. Importing this package registers all built-in adapters."""

from __future__ import annotations

from .base import (  # noqa: F401
    ModelAdapter,
    GenerationResult,
    register_adapter,
    get_adapter,
    available_adapters,
)

# Registering built-in adapters.
from . import sd15  # noqa: F401
