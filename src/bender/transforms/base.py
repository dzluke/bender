"""The ``Transform`` abstraction and its registry.

A ``Transform`` is a parameterized ``tensor -> tensor`` callable. It is the
smallest extension surface in the framework: adding a new transform means
adding one small ``@register_transform("name")`` class to the appropriate
*category module* (``geometric.py``, ``arithmetic.py``, ``stochastic.py``,
``thresholding.py``) — nothing else (no runner, config parser, or central list)
needs to change.

Design contract
---------------
* Parameters are named keyword arguments (``angle``, ``value``, ``threshold`` …)
  declared on the subclass ``__init__``. The subclass records them by calling
  ``super().__init__(**named_params)`` so they can be serialized into the
  metadata sidecar verbatim — this is what makes a run reproducible.
* ``apply(tensor) -> tensor`` must be a pure function of ``tensor`` and the
  recorded params (plus an explicit ``seed`` param for stochastic transforms).
  No hidden global state.
* Transforms are shape-agnostic where possible; they receive whatever tensor
  the caller hands them. For *representation* bends that is the latent ``x_t``
  of shape ``(batch, channels, H, W)``.
"""

from __future__ import annotations

import abc
from typing import Any, Callable, Dict, List, Type

import torch


class Transform(abc.ABC):
    """Base class for all transforms. See module docstring for the contract."""

    #: Registered string name, set by the ``@register_transform`` decorator.
    name: str = ""

    def __init__(self, **params: Any) -> None:
        # Recorded for the metadata sidecar; keep JSON-serializable values only.
        self.params: Dict[str, Any] = dict(params)

    @abc.abstractmethod
    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return a transformed copy/view of ``tensor``. Must not be a no-op
        unless that is genuinely intended (a bend that returns the input
        unchanged is almost always a silent failure)."""

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.apply(tensor)

    def describe(self) -> Dict[str, Any]:
        """JSON-serializable description for metadata sidecars."""
        return {"name": self.name, "params": self.params}

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        param_str = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"{type(self).__name__}({param_str})"


# --------------------------------------------------------------------------- #
# Registry: string name -> Transform subclass
# --------------------------------------------------------------------------- #
_REGISTRY: Dict[str, Type[Transform]] = {}


def register_transform(name: str) -> Callable[[Type[Transform]], Type[Transform]]:
    """Class decorator that registers a :class:`Transform` under ``name``.

    Example::

        @register_transform("scalar_add")
        class ScalarAdd(Transform):
            ...
    """

    def decorator(cls: Type[Transform]) -> Type[Transform]:
        if not issubclass(cls, Transform):
            raise TypeError(f"{cls!r} must subclass Transform to be registered")
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(
                f"transform name '{name}' is already registered to "
                f"{_REGISTRY[name].__name__}"
            )
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return decorator


def get_transform(name: str) -> Type[Transform]:
    """Look up a transform class by registered name."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown transform '{name}'. Registered transforms: "
            f"{available_transforms()}"
        ) from None


def build_transform(name: str, **params: Any) -> Transform:
    """Instantiate a registered transform by name with keyword parameters."""
    return get_transform(name)(**params)


def available_transforms() -> List[str]:
    """Sorted list of registered transform names."""
    return sorted(_REGISTRY)
