"""Saving results: PNG + JSON metadata sidecars, filenames, and config snapshots.

Every generated image is written as ``<name>.png`` with a sibling
``<name>.json`` holding the full reproducible metadata. Filenames are
metadata-rich (prompt slug + seed + bend tag) so a directory listing is already
informative; the JSON sidecar is the source of truth.
"""

from __future__ import annotations

import json
import os
import re
from typing import TYPE_CHECKING, Any, Dict, List

if TYPE_CHECKING:  # avoid importing PIL/adapters at module import time
    from .adapters.base import GenerationResult

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str, max_len: int = 40) -> str:
    """Lowercase, hyphenate, and truncate text for safe filenames."""
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")
    return slug[:max_len].strip("-") or "untitled"


def bend_tag(metadata: Dict[str, Any]) -> str:
    """Short filename tag summarizing the bends, e.g. ``rotate-a45-s10`` or ``baseline``."""
    bends = metadata.get("bends") or []
    if not bends:
        return "baseline"
    parts: List[str] = []
    for b in bends:
        t = b.get("transform", {})
        name = t.get("name", "?")
        params = t.get("params", {})
        # include a couple of the most salient params compactly
        pstr = "".join(
            f"-{k[:1]}{_fmt_num(v)}" for k, v in list(params.items())[:2] if v is not None
        )
        # activation bends also carry a target module
        mp = b.get("module_path")
        mstr = ("-m" + slugify(".".join(str(mp).split(".")[-2:]), 16)) if mp else ""
        sched = b.get("schedule", {})
        sstr = _schedule_tag(sched)
        parts.append(f"{name}{pstr}{mstr}{('-' + sstr) if sstr else ''}")
    return "_".join(parts)[:90]


def _fmt_num(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}".replace("-", "m").replace(".", "p")
    return str(v).replace("-", "m")


def _schedule_tag(sched: Dict[str, Any]) -> str:
    kind = sched.get("type")
    if kind == "steps":
        steps = sched.get("steps", [])
        return "s" + "_".join(str(s) for s in steps[:4])
    if kind == "range":
        return f"r{sched.get('start')}-{sched.get('end')}"
    if kind == "every_n":
        return f"e{sched.get('n')}"
    if kind == "all":
        return "all"
    return ""


def default_filename(metadata: Dict[str, Any]) -> str:
    """Build a metadata-rich base filename (no extension)."""
    prompt_slug = slugify(metadata.get("prompt", "untitled"))
    seed = metadata.get("seed", "noseed")
    return f"{prompt_slug}_seed{seed}_{bend_tag(metadata)}"


def save_json(path: str, obj: Any, *, make_dirs: bool = True) -> str:
    if make_dirs:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    return path


def save_result(
    result: "GenerationResult", path_no_ext: str, *, make_dirs: bool = True
) -> Dict[str, str]:
    """Write ``<path>.png`` and ``<path>.json``. Returns the written file paths."""
    if make_dirs:
        os.makedirs(os.path.dirname(os.path.abspath(path_no_ext)) or ".", exist_ok=True)
    png_path = f"{path_no_ext}.png"
    json_path = f"{path_no_ext}.json"
    result.image.save(png_path)
    metadata = dict(result.metadata)
    metadata["image_file"] = os.path.basename(png_path)
    save_json(json_path, metadata, make_dirs=False)
    return {"image": png_path, "metadata": json_path}


def snapshot_config(config: Dict[str, Any], path: str) -> str:
    """Write a resolved-config snapshot (for reproducibility) to ``path``."""
    return save_json(path, config)
