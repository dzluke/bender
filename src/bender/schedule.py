"""Schedules: decide *which denoising steps* a bend fires on.

Step indices are **0-based over the denoising loop**, matching the ``step_index``
that diffusers passes to ``callback_on_step_end``. Step 0 is the latent produced
by the first denoising step; for ``num_inference_steps=N`` valid indices are
``0 .. N-1``.

A schedule carries a JSON-serializable ``spec`` so it round-trips into metadata
sidecars and resolved-config snapshots.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Union

ScheduleSpec = Union[str, int, List[int], Dict[str, Any], "Schedule"]


class Schedule:
    """Predicate over ``(step_index, total_steps)`` with a serializable spec."""

    def __init__(self, predicate: Callable[[int, int], bool], spec: Dict[str, Any]) -> None:
        self._predicate = predicate
        self.spec = spec

    def fires_on(self, step_index: int, total_steps: int) -> bool:
        return self._predicate(step_index, total_steps)

    def steps_in(self, total_steps: int) -> List[int]:
        """Concrete list of step indices this schedule fires on for a run."""
        return [i for i in range(total_steps) if self._predicate(i, total_steps)]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Schedule({self.spec})"

    # --- constructors ----------------------------------------------------- #
    @classmethod
    def steps(cls, steps: Iterable[int]) -> "Schedule":
        chosen = {int(s) for s in steps}
        return cls(lambda i, total: i in chosen, {"type": "steps", "steps": sorted(chosen)})

    @classmethod
    def range(cls, start: int, end: int, step: int = 1) -> "Schedule":
        """Fire on ``start, start+step, ... < end`` (end exclusive)."""
        start, end, step = int(start), int(end), int(step)
        return cls(
            lambda i, total: start <= i < end and (i - start) % step == 0,
            {"type": "range", "start": start, "end": end, "step": step},
        )

    @classmethod
    def every_n(cls, n: int, offset: int = 0) -> "Schedule":
        n, offset = int(n), int(offset)
        if n < 1:
            raise ValueError("every_n requires n >= 1")
        return cls(
            lambda i, total: i >= offset and (i - offset) % n == 0,
            {"type": "every_n", "n": n, "offset": offset},
        )

    @classmethod
    def all(cls) -> "Schedule":
        return cls(lambda i, total: True, {"type": "all"})

    # --- parsing ---------------------------------------------------------- #
    @classmethod
    def parse(cls, spec: ScheduleSpec) -> "Schedule":
        """Build a Schedule from a flexible spec used by configs and the API.

        Accepted forms:
          * ``Schedule`` instance — returned as-is.
          * ``"all"`` — every step.
          * ``int`` (e.g. ``10``) — fire only on that step.
          * ``list[int]`` (e.g. ``[10, 11, 12]``) — fire on those steps.
          * ``dict``:
              ``{"type": "steps", "steps": [...]}``
              ``{"type": "range", "start": a, "end": b, "step": s}``
              ``{"type": "every_n", "n": k, "offset": o}``
              ``{"type": "all"}``
        """
        if isinstance(spec, Schedule):
            return spec
        if isinstance(spec, str):
            if spec == "all":
                return cls.all()
            raise ValueError(f"unknown schedule string '{spec}' (did you mean 'all'?)")
        if isinstance(spec, int):
            return cls.steps([spec])
        if isinstance(spec, (list, tuple)):
            return cls.steps(spec)
        if isinstance(spec, dict):
            kind = spec.get("type")
            if kind == "steps":
                return cls.steps(spec["steps"])
            if kind == "range":
                return cls.range(spec["start"], spec["end"], spec.get("step", 1))
            if kind == "every_n":
                return cls.every_n(spec["n"], spec.get("offset", 0))
            if kind == "all":
                return cls.all()
            raise ValueError(f"unknown schedule type '{kind}'")
        raise TypeError(f"cannot parse schedule from {spec!r}")
