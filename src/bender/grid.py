"""Comparison grid assembly.

Grids are a primary deliverable: e.g. transform parameter value on one axis and
application-step on the other. Each cell is a generated image with an optional
caption; rows and columns carry header labels.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from PIL import Image, ImageDraw, ImageFont


def _font(size: int = 14):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:  # noqa: BLE001 - fall back to PIL's bitmap font
        return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    return r - l, b - t


def labeled_grid(
    images: Sequence[Sequence[Optional[Image.Image]]],
    *,
    row_labels: Optional[Sequence[str]] = None,
    col_labels: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    cell_pad: int = 6,
    label_size: int = 16,
    bg: str = "white",
    fg: str = "black",
) -> Image.Image:
    """Assemble a 2-D grid of images with optional row/column headers and title.

    ``images`` is a list of rows; each row is a list of PIL images (or ``None``
    for an empty cell). All non-empty cells are assumed the same size.
    """
    rows = len(images)
    cols = max((len(r) for r in images), default=0)
    if rows == 0 or cols == 0:
        raise ValueError("labeled_grid requires a non-empty 2-D image list")

    # Determine cell size from the first available image.
    cell_w = cell_h = None
    for r in images:
        for im in r:
            if im is not None:
                cell_w, cell_h = im.size
                break
        if cell_w is not None:
            break
    if cell_w is None:
        raise ValueError("labeled_grid requires at least one non-None image")

    font = _font(label_size)
    title_font = _font(label_size + 4)

    # Measure label gutters.
    probe = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(probe)
    left_gutter = 0
    if row_labels:
        left_gutter = max(_text_size(draw, str(s), font)[0] for s in row_labels) + 2 * cell_pad
    top_gutter = 0
    if col_labels:
        top_gutter = max(_text_size(draw, str(s), font)[1] for s in col_labels) + 2 * cell_pad
    title_h = (_text_size(draw, title, title_font)[1] + 2 * cell_pad) if title else 0

    grid_w = left_gutter + cols * (cell_w + cell_pad) + cell_pad
    grid_h = title_h + top_gutter + rows * (cell_h + cell_pad) + cell_pad

    canvas = Image.new("RGB", (grid_w, grid_h), bg)
    cdraw = ImageDraw.Draw(canvas)

    if title:
        cdraw.text((cell_pad, cell_pad), title, fill=fg, font=title_font)

    # Column headers.
    if col_labels:
        for c, label in enumerate(col_labels):
            x = left_gutter + cell_pad + c * (cell_w + cell_pad)
            tw, _ = _text_size(cdraw, str(label), font)
            cdraw.text(
                (x + (cell_w - tw) // 2, title_h + cell_pad), str(label), fill=fg, font=font
            )

    for r, row in enumerate(images):
        y = title_h + top_gutter + cell_pad + r * (cell_h + cell_pad)
        if row_labels and r < len(row_labels):
            label = str(row_labels[r])
            _, th = _text_size(cdraw, label, font)
            cdraw.text((cell_pad, y + (cell_h - th) // 2), label, fill=fg, font=font)
        for c in range(cols):
            im = row[c] if c < len(row) else None
            if im is None:
                continue
            x = left_gutter + cell_pad + c * (cell_w + cell_pad)
            canvas.paste(im, (x, y))

    return canvas
