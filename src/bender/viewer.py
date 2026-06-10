"""A lightweight, dependency-free results viewer.

:func:`build_index` writes a static ``index.html`` into an experiment directory
that shows any comparison grids at the top, then a gallery of every generated
image with its key metadata and a collapsible full JSON sidecar. Open the file
directly in a browser — no server required.
"""

from __future__ import annotations

import html
import json
import os
from typing import Any, Dict, List

_CSS = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { font-family: system-ui, -apple-system, Segoe UI, sans-serif; margin: 0; padding: 24px;
       background: #0f1115; color: #e8e8ea; }
h1 { font-size: 20px; margin: 0 0 4px; }
.sub { color: #9aa0aa; margin: 0 0 24px; font-size: 13px; }
h2 { font-size: 15px; margin: 28px 0 12px; color: #c7cdd6; border-bottom: 1px solid #2a2e37;
     padding-bottom: 6px; }
.grids img { max-width: 100%; border: 1px solid #2a2e37; border-radius: 8px; margin-bottom: 16px; }
.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 16px; }
.card { background: #171a21; border: 1px solid #2a2e37; border-radius: 10px; overflow: hidden; }
.card img { width: 100%; display: block; background: #000; }
.meta { padding: 10px 12px; font-size: 12px; line-height: 1.5; }
.meta .prompt { color: #e8e8ea; font-weight: 600; margin-bottom: 4px; }
.tag { display: inline-block; background: #232834; border: 1px solid #313847; border-radius: 6px;
       padding: 1px 6px; margin: 2px 4px 2px 0; font-size: 11px; color: #aeb7c4; }
.baseline { color: #7fd18a; }
details { margin-top: 6px; }
summary { cursor: pointer; color: #8aa0c0; font-size: 11px; }
pre { white-space: pre-wrap; word-break: break-word; background: #0b0d11; padding: 8px;
      border-radius: 6px; font-size: 11px; color: #b9c2cf; max-height: 280px; overflow: auto; }
"""


def _bend_tags(meta: Dict[str, Any]) -> str:
    bends = meta.get("bends") or []
    if not bends:
        return '<span class="tag baseline">baseline (no bend)</span>'
    out = []
    for b in bends:
        t = b.get("transform", {})
        params = ", ".join(f"{k}={v}" for k, v in (t.get("params") or {}).items())
        sched = b.get("schedule", {})
        out.append(
            f'<span class="tag">{html.escape(str(t.get("name")))}'
            f'{("(" + html.escape(params) + ")") if params else ""} '
            f'@ {html.escape(json.dumps(sched))}</span>'
        )
    return "".join(out)


def _card(meta: Dict[str, Any], img_rel: str) -> str:
    prompt = html.escape(str(meta.get("prompt", "")))
    seed = meta.get("seed")
    applied = meta.get("applied_steps")
    applied_str = (
        f'<span class="tag">fired on steps {applied}</span>' if applied else ""
    )
    full = html.escape(json.dumps(meta, indent=2))
    return f"""
    <div class="card">
      <a href="{html.escape(img_rel)}" target="_blank"><img src="{html.escape(img_rel)}" loading="lazy"></a>
      <div class="meta">
        <div class="prompt">{prompt}</div>
        <span class="tag">seed {seed}</span>{applied_str}
        <div>{_bend_tags(meta)}</div>
        <details><summary>metadata</summary><pre>{full}</pre></details>
      </div>
    </div>"""


def build_index(experiment_dir: str) -> str:
    """Scan ``experiment_dir`` for sidecars + grids and write ``index.html``."""
    images_dir = os.path.join(experiment_dir, "images")
    grids_dir = os.path.join(experiment_dir, "grids")

    cards: List[str] = []
    if os.path.isdir(images_dir):
        for fname in sorted(os.listdir(images_dir)):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(images_dir, fname), "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            img_file = meta.get("image_file") or fname.replace(".json", ".png")
            cards.append(_card(meta, f"images/{img_file}"))

    grid_html = ""
    if os.path.isdir(grids_dir):
        grids = [g for g in sorted(os.listdir(grids_dir)) if g.endswith(".png")]
        if grids:
            imgs = "".join(
                f'<a href="grids/{html.escape(g)}" target="_blank">'
                f'<img src="grids/{html.escape(g)}"></a>'
                for g in grids
            )
            grid_html = f'<h2>Comparison grids</h2><div class="grids">{imgs}</div>'

    name = html.escape(os.path.basename(experiment_dir.rstrip("/\\")))
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>bender — {name}</title><style>{_CSS}</style></head>
<body>
  <h1>bender results — {name}</h1>
  <p class="sub">{len(cards)} image(s). Static viewer; open in any browser.</p>
  {grid_html}
  <h2>Gallery</h2>
  <div class="gallery">{"".join(cards)}</div>
</body></html>"""

    out = os.path.join(experiment_dir, "index.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return out
