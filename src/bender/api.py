"""Clean programmatic API for ad-hoc single generations.

Example::

    import bender as nb

    result = nb.generate(
        prompt="a photograph of an astronaut riding a horse",
        seed=0,
        bends=[nb.make_bend("rotate", schedule=[10], angle=45)],
    )
    result.save("outputs/demo/astronaut_rot45")

The loaded model adapter is cached across calls (keyed by model + checkpoint +
device + dtype) so repeated calls in a script or notebook don't reload the
multi-GB pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from .adapters.base import GenerationResult, ModelAdapter, get_adapter
from .bend import Bend, make_bend

_ADAPTER_CACHE: Dict[Tuple[str, Optional[str]], ModelAdapter] = {}

BendLike = Union[Bend, Mapping[str, Any]]


def get_loaded_adapter(model: str = "sd15", model_id: Optional[str] = None) -> ModelAdapter:
    """Return a loaded adapter, loading + caching it on first use."""
    key = (model, model_id)
    adapter = _ADAPTER_CACHE.get(key)
    if adapter is None:
        adapter_cls = get_adapter(model)
        adapter = adapter_cls(model_id=model_id) if model_id else adapter_cls()
        adapter.load()
        _ADAPTER_CACHE[key] = adapter
    return adapter


def clear_adapter_cache() -> None:
    """Drop cached adapters (frees GPU memory if you also delete references)."""
    _ADAPTER_CACHE.clear()


def _coerce_bend(b: BendLike) -> Bend:
    if isinstance(b, Bend):
        return b
    if isinstance(b, Mapping):
        return make_bend(**b)
    raise TypeError(f"expected a Bend or a spec dict, got {type(b).__name__}")


def generate(
    prompt: str,
    *,
    seed: int = 0,
    bends: Sequence[BendLike] = (),
    model: str = "sd15",
    model_id: Optional[str] = None,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    height: int = 512,
    width: int = 512,
    negative_prompt: Optional[str] = None,
    adapter: Optional[ModelAdapter] = None,
) -> GenerationResult:
    """Run a single generation with the given representation bends.

    ``bends`` may contain :class:`Bend` objects or spec dicts (passed to
    :func:`bender.make_bend`). Pass an explicit ``adapter`` to bypass the cache.
    """
    adapter = adapter or get_loaded_adapter(model, model_id)
    coerced = [_coerce_bend(b) for b in bends]
    return adapter.generate(
        prompt,
        seed=seed,
        bends=coerced,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        height=height,
        width=width,
        negative_prompt=negative_prompt,
    )
