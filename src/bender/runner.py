"""Batch experiment runner: expand a YAML config, generate, save, and grid.

CLI::

    uv run python -m bender.runner configs/example_rotate_sweep.yaml
    uv run python -m bender.runner configs/example_rotate_sweep.yaml --out outputs

For each run it writes ``<out>/<timestamp>_<experiment>/images/<NNN>_<name>.png``
plus a JSON sidecar, snapshots the resolved config, assembles any declared
comparison grid(s), and writes a static ``index.html`` results viewer.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import shutil
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .adapters.base import ModelAdapter
from .api import get_loaded_adapter
from .config import ExpandedExperiment, expand, load_config
from .grid import labeled_grid
from .output import default_filename, slugify, snapshot_config
from . import viewer


@dataclass
class _Record:
    axes: Dict[str, Any]
    image: Any
    metadata: Dict[str, Any]
    image_file: str  # relative to experiment dir


def run_config(
    config_path: str,
    output_root: str = "outputs",
    adapter: Optional[ModelAdapter] = None,
) -> Dict[str, Any]:
    """Run a YAML experiment config end-to-end. Returns a summary dict."""
    raw = load_config(config_path)
    exp = expand(raw)

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(output_root, f"{stamp}_{slugify(exp.name)}")
    images_dir = os.path.join(exp_dir, "images")
    grids_dir = os.path.join(exp_dir, "grids")
    os.makedirs(images_dir, exist_ok=True)

    # Snapshot the config two ways: a copy of the original YAML and the resolved
    # structure (prompts/seeds/axes) for reproducibility.
    shutil.copyfile(config_path, os.path.join(exp_dir, "config.yaml"))
    snapshot_config(
        {
            "experiment": exp.name,
            "model": exp.model,
            "model_id": exp.model_id,
            "num_runs": len(exp.runs),
            "axis_domains": {k: list(map(_jsonable, v)) for k, v in exp.axis_domains.items()},
            "grid": exp.grid,
            "raw": exp.raw,
        },
        os.path.join(exp_dir, "resolved_config.json"),
    )

    adapter = adapter or get_loaded_adapter(exp.model, exp.model_id)

    records: List[_Record] = []
    print(f"[bender] running {len(exp.runs)} generations -> {exp_dir}")
    for i, run in enumerate(exp.runs):
        result = adapter.generate(
            run.prompt, seed=run.seed, bends=run.bends, **run.gen_kwargs
        )
        base = f"{i:03d}_{default_filename(result.metadata)}"
        paths = result.save(os.path.join(images_dir, base))
        rel = os.path.relpath(paths["image"], exp_dir).replace(os.sep, "/")
        records.append(_Record(run.axes, result.image, result.metadata, rel))
        print(f"  [{i + 1}/{len(exp.runs)}] {run.label} -> {os.path.basename(paths['image'])}")

    grid_files: List[str] = []
    if exp.grid:
        os.makedirs(grids_dir, exist_ok=True)
        grid_files = _build_grids(exp, records, grids_dir, exp_dir)

    index_path = viewer.build_index(exp_dir)

    print(f"[bender] done. Open the viewer: {index_path}")
    return {
        "experiment_dir": exp_dir,
        "num_images": len(records),
        "grids": grid_files,
        "index": index_path,
    }


def _jsonable(v: Any) -> Any:
    return v if isinstance(v, (str, int, float, bool)) or v is None else str(v)


def _build_grids(
    exp: ExpandedExperiment,
    records: List[_Record],
    grids_dir: str,
    exp_dir: str,
) -> List[str]:
    rows_axis = exp.grid.get("rows")
    cols_axis = exp.grid.get("cols")
    recs = [r for r in records if not r.axes.get("_baseline")]
    if not recs:
        return []

    row_domain = exp.axis_domains.get(rows_axis, [None]) if rows_axis else [None]
    col_domain = exp.axis_domains.get(cols_axis, [None]) if cols_axis else [None]

    # "Page" axes: every swept axis except the two on the grid -> one grid each.
    page_axes = [
        a
        for a in exp.axis_domains
        if a not in (rows_axis, cols_axis) and a in recs[0].axes
    ]

    # Group records by their page-axis coordinate tuple.
    groups: Dict[tuple, List[_Record]] = {}
    for r in recs:
        key = tuple(r.axes.get(a) for a in page_axes)
        groups.setdefault(key, []).append(r)

    written: List[str] = []
    for page_key, group in groups.items():
        lookup = {
            (r.axes.get(rows_axis), r.axes.get(cols_axis)): r for r in group
        }
        matrix = [
            [
                (lookup.get((rv, cv)).image if lookup.get((rv, cv)) else None)
                for cv in col_domain
            ]
            for rv in row_domain
        ]
        row_labels = (
            [exp.axis_labels[rows_axis][rv] for rv in row_domain] if rows_axis else None
        )
        col_labels = (
            [exp.axis_labels[cols_axis][cv] for cv in col_domain] if cols_axis else None
        )
        page_desc = ", ".join(
            f"{a}={exp.axis_labels.get(a, {}).get(v, v)}" for a, v in zip(page_axes, page_key)
        )
        title = f"{exp.name}" + (f"  ({page_desc})" if page_desc else "")
        grid_img = labeled_grid(
            matrix, row_labels=row_labels, col_labels=col_labels, title=title
        )
        suffix = "_".join(slugify(str(v), 16) for v in page_key) or "grid"
        path = os.path.join(grids_dir, f"grid_{suffix}.png")
        grid_img.save(path)
        written.append(os.path.relpath(path, exp_dir).replace(os.sep, "/"))
    return written


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run a bender YAML experiment.")
    parser.add_argument("config", help="path to the experiment YAML")
    parser.add_argument("--out", default="outputs", help="output root directory")
    args = parser.parse_args(argv)
    run_config(args.config, output_root=args.out)


if __name__ == "__main__":
    main()
