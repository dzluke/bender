"""YAML experiment configs: schema, validation, and sweep expansion.

A config declares prompts, seeds, and a single-transform *sweep* — a cartesian
product over transform parameter values and *application-step schedules*. The
runner (:mod:`bender.runner`) expands it into individual generations and, if a
``grid`` is declared, assembles comparison grids.

Schema (see ``configs/example_rotate_sweep.yaml`` for a worked example)::

    experiment: rotate_step_sweep      # name -> output subfolder
    model: sd15                        # adapter name (default: sd15)
    model_id: null                     # optional checkpoint override
    prompts:
      - "a photograph of an astronaut riding a horse"
    seeds: [0]
    defaults:                          # generation params (all optional)
      num_inference_steps: 30
      guidance_scale: 7.5
      height: 512
      width: 512
      negative_prompt: null
    include_baseline: true             # also render a no-bend image per prompt/seed
    sweep:
      transform: rotate
      kind: representation             # only 'representation' implemented in Phase 1
      params:                          # each list is swept (cartesian product)
        angle: [0, 45, 90]
      steps: [5, 10, 20]               # application-step axis; each item is a
                                       # schedule spec (int | list | dict)
    grid:                              # optional; axes are 'step', a param name,
      rows: step                       # 'prompt', or 'seed'
      cols: angle
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

from .bend import Bend, BendKind, make_bend
from .schedule import Schedule
from .output import slugify, _schedule_tag

DEFAULT_GEN = {
    "num_inference_steps": 30,
    "guidance_scale": 7.5,
    "height": 512,
    "width": 512,
    "negative_prompt": None,
}


@dataclass
class RunSpec:
    """One concrete generation produced by expanding a sweep."""

    prompt: str
    seed: int
    bends: List[Bend]
    gen_kwargs: Dict[str, Any]
    axes: Dict[str, Any]  # axis_name -> hashable key (for grid placement)
    label: str  # short human label / filename hint


@dataclass
class ExpandedExperiment:
    name: str
    model: str
    model_id: Optional[str]
    runs: List[RunSpec]
    axis_domains: Dict[str, List[Any]]  # ordered unique keys per axis
    axis_labels: Dict[str, Dict[Any, str]]  # key -> display label
    grid: Optional[Dict[str, str]]
    raw: Dict[str, Any]  # original config, for snapshotting


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _step_key_and_label(step_spec: Any) -> tuple[str, str]:
    """Map a schedule spec to a stable hashable key + display label."""
    sched = Schedule.parse(step_spec)
    tag = _schedule_tag(sched.spec) or "all"
    return tag, tag


def expand(config: Dict[str, Any]) -> ExpandedExperiment:
    """Expand a parsed config dict into concrete :class:`RunSpec` objects."""
    name = config.get("experiment", "experiment")
    model = config.get("model", "sd15")
    model_id = config.get("model_id")
    prompts = config.get("prompts") or []
    seeds = config.get("seeds") or [0]
    if not prompts:
        raise ValueError("config must list at least one prompt under 'prompts'")

    gen_defaults = {**DEFAULT_GEN, **(config.get("defaults") or {})}
    include_baseline = bool(config.get("include_baseline", False))

    sweep = config.get("sweep") or {}
    transform = sweep.get("transform")
    if not transform:
        raise ValueError("config 'sweep' must name a 'transform'")
    kind = BendKind(sweep.get("kind", "representation"))

    # Activation bends target a UNet submodule. A 'modules' list becomes a swept
    # axis (one bend per module); a single 'module_path' is fixed. Representation
    # bends operate on the latent and use neither.
    module_specs = sweep.get("modules")
    single_module = sweep.get("module_path")
    has_module_axis = module_specs is not None
    if kind is BendKind.ACTIVATION:
        if not module_specs and not single_module:
            raise ValueError(
                "activation sweep requires 'module_path' (single) or 'modules' (list); "
                "list module paths with SD15Adapter.enumerate_modules()"
            )
        module_list = list(module_specs) if has_module_axis else [single_module]
    else:
        if module_specs or single_module:
            raise ValueError(
                "'module_path'/'modules' are only valid for sweep kind: activation"
            )
        module_list = [None]

    param_grid: Dict[str, List[Any]] = {}
    for key, val in (sweep.get("params") or {}).items():
        param_grid[key] = list(val) if isinstance(val, (list, tuple)) else [val]

    step_specs = sweep.get("steps")
    has_step_axis = step_specs is not None
    if not has_step_axis:
        step_specs = ["all"]  # single fixed schedule, no step axis

    # Build ordered axis domains + labels.
    axis_domains: Dict[str, List[Any]] = {}
    axis_labels: Dict[str, Dict[Any, str]] = {}

    for pname, values in param_grid.items():
        axis_domains[pname] = list(dict.fromkeys(values))
        axis_labels[pname] = {v: f"{pname}={v}" for v in axis_domains[pname]}

    step_keys: List[str] = []
    step_key_to_spec: Dict[str, Any] = {}
    step_labels: Dict[str, str] = {}
    for spec in step_specs:
        key, label = _step_key_and_label(spec)
        if key not in step_key_to_spec:
            step_keys.append(key)
            step_key_to_spec[key] = spec
            step_labels[key] = "step " + label
    if has_step_axis:
        axis_domains["step"] = step_keys
        axis_labels["step"] = step_labels

    if has_module_axis:
        module_keys = list(dict.fromkeys(module_list))
        axis_domains["module"] = module_keys
        # Label with the last two path segments to keep grid gutters compact.
        axis_labels["module"] = {m: ".".join(str(m).split(".")[-2:]) for m in module_keys}

    axis_domains["prompt"] = list(dict.fromkeys(prompts))
    axis_labels["prompt"] = {p: slugify(p, 24) for p in axis_domains["prompt"]}
    axis_domains["seed"] = list(dict.fromkeys(seeds))
    axis_labels["seed"] = {s: f"seed={s}" for s in axis_domains["seed"]}

    # Cartesian product over params x steps x prompts x seeds.
    param_names = list(param_grid.keys())
    param_value_lists = [param_grid[p] for p in param_names]

    runs: List[RunSpec] = []
    for prompt in prompts:
        for seed in seeds:
            # optional baseline (no bend) for this prompt/seed
            if include_baseline:
                runs.append(
                    RunSpec(
                        prompt=prompt,
                        seed=seed,
                        bends=[],
                        gen_kwargs=dict(gen_defaults),
                        axes={"prompt": prompt, "seed": seed, "_baseline": True},
                        label="baseline",
                    )
                )
            for combo in itertools.product(*param_value_lists) if param_value_lists else [()]:
                params = dict(zip(param_names, combo))
                for step_key in step_keys:
                    schedule_spec = step_key_to_spec[step_key]
                    for module in module_list:
                        bend = make_bend(
                            transform,
                            schedule=schedule_spec,
                            kind=kind,
                            module_path=module,
                            **params,
                        )
                        axes: Dict[str, Any] = {"prompt": prompt, "seed": seed}
                        axes.update(params)
                        if has_step_axis:
                            axes["step"] = step_key
                        if has_module_axis:
                            axes["module"] = module
                        label = "_".join(
                            [f"{k}{v}" for k, v in params.items()]
                            + ([step_key] if has_step_axis else [])
                            + ([str(module).split(".")[-1]] if has_module_axis else [])
                        )
                        runs.append(
                            RunSpec(
                                prompt=prompt,
                                seed=seed,
                                bends=[bend],
                                gen_kwargs=dict(gen_defaults),
                                axes=axes,
                                label=label or transform,
                            )
                        )

    grid = config.get("grid")
    if grid:
        for which in ("rows", "cols"):
            ax = grid.get(which)
            if ax is not None and ax not in axis_domains:
                raise ValueError(
                    f"grid {which} axis '{ax}' is not a swept axis; available: "
                    f"{sorted(axis_domains)}"
                )

    return ExpandedExperiment(
        name=name,
        model=model,
        model_id=model_id,
        runs=runs,
        axis_domains=axis_domains,
        axis_labels=axis_labels,
        grid=grid,
        raw=config,
    )
