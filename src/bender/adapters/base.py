"""The ``ModelAdapter`` interface, its registry, and the ``GenerationResult`` type.

A ``ModelAdapter`` is the per-model translation layer. It absorbs differences in
loading, dtype/device, latent shape and module structure so the runner,
transforms and configs never special-case a model. Adding a new model means
writing a new adapter that conforms to this interface and registering it —
nothing else in the framework changes.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Sequence, Type

from ..bend import Bend


@dataclass
class GenerationResult:
    """A single generated image plus the full, reproducible metadata for it.

    ``image`` is a PIL image. ``metadata`` is the JSON-serializable sidecar
    (model, prompt, seed, full bend spec, generation params, library versions,
    timestamp). Use :meth:`save` to write the PNG + ``.json`` sidecar.
    """

    image: Any  # PIL.Image.Image (kept untyped to avoid a hard import here)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def save(self, path_no_ext: str, *, make_dirs: bool = True) -> Dict[str, str]:
        """Write ``<path>.png`` and ``<path>.json``. Returns the written paths."""
        from ..output import save_result  # local import avoids a circular dependency

        return save_result(self, path_no_ext, make_dirs=make_dirs)


# Callback signature used internally for representation bending.
StepEndCallback = Callable[[Any, int, Any, Dict[str, Any]], Dict[str, Any]]


class ModelAdapter(abc.ABC):
    """Uniform interface every model adapter must implement."""

    #: Human-facing identifier of the loaded checkpoint (set by ``load``).
    model_id: str = ""

    @abc.abstractmethod
    def load(self) -> "ModelAdapter":
        """Load the underlying pipeline onto the correct device/dtype. Returns self."""

    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        seed: int,
        bends: Sequence[Bend] = (),
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        height: int = 512,
        width: int = 512,
        negative_prompt: str | None = None,
    ) -> GenerationResult:
        """Run one generation with ``bends`` installed and return the result."""

    # --- Activation bending (Phase 2) — reserved interface ---------------- #
    def enumerate_modules(self) -> List[str]:
        """List hookable UNet submodule paths (for activation bends)."""
        raise NotImplementedError(
            "activation-bending module enumeration is a Phase 2 feature"
        )

    def install_activation_hooks(self, bends: Sequence[Bend]) -> None:
        raise NotImplementedError("activation bending is a Phase 2 feature")

    def remove_activation_hooks(self) -> None:
        raise NotImplementedError("activation bending is a Phase 2 feature")


# --------------------------------------------------------------------------- #
# Registry: string name -> ModelAdapter subclass
# --------------------------------------------------------------------------- #
_REGISTRY: Dict[str, Type[ModelAdapter]] = {}


def register_adapter(name: str) -> Callable[[Type[ModelAdapter]], Type[ModelAdapter]]:
    """Class decorator registering a :class:`ModelAdapter` under ``name``."""

    def decorator(cls: Type[ModelAdapter]) -> Type[ModelAdapter]:
        if not issubclass(cls, ModelAdapter):
            raise TypeError(f"{cls!r} must subclass ModelAdapter")
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"adapter name '{name}' already registered")
        _REGISTRY[name] = cls
        return cls

    return decorator


def get_adapter(name: str) -> Type[ModelAdapter]:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown adapter '{name}'. Registered adapters: {available_adapters()}"
        ) from None


def available_adapters() -> List[str]:
    return sorted(_REGISTRY)
