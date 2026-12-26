"""P3-G2 release figures: PNG files drawn with PIL and numpy only (matplotlib is NOT in the release lock).

Every figure carries its run label in a banner (``GPU_FULL`` or ``CPU_MINI_DEV_ONLY``), so an image cannot be
separated from its label. Axis labels and tick values are drawn with ``PIL.ImageDraw``. A figure with no data is still
written, with the text ``NO DATA (NOT_MEASURED)``, so a missing curve is visible and never silently absent.

Functions (all write a PNG and return its path)::

    loss_curve(path, *, step_points, val_points, banner)          train loss per optimizer step, val loss per epoch
    iou_curve(path, *, epochs, drv, dyn, best_epoch, banner)     validation IoU (frame mean) per epoch
    predictions(path, *, blocks, banner)                         GT / learned / reference maps, drivable and dynamic
    confusion_matrix(path, *, tables, banner)                    2x2 normalised confusion per mask and layer
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = ["FIGURE_NAMES", "loss_curve", "iou_curve", "predictions", "confusion_matrix", "banner_text"]

FIGURE_NAMES = ("loss_curve.png", "iou_curve.png", "predictions.png", "confusion_matrix.png")
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREY = (110, 110, 110)
LIGHT = (222, 222, 222)
SERIES_COLORS = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14)]
MINI_BANNER_BG = (255, 226, 170)
FULL_BANNER_BG = (205, 230, 255)


def _font() -> Any:
    try:
        return ImageFont.load_default()
    except Exception:  # noqa: BLE001 - a font problem must not stop a figure
        return None


def banner_text(label: str) -> str:
    if label == "CPU_MINI_DEV_ONLY":
        return "CPU_MINI_DEV_ONLY - NOT A GPU RESULT - NO MODEL-QUALITY CLAIM"
    return str(label)


def _banner(draw: ImageDraw.ImageDraw, width: int, label: str, font: Any) -> None:
    bg = MINI_BANNER_BG if label == "CPU_MINI_DEV_ONLY" else FULL_BANNER_BG
    draw.rectangle([0, 0, width, 20], fill=bg)
    draw.text((6, 4), banner_text(label), fill=BLACK, font=font)


def _save(img: Image.Image, path: Union[str, Path]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    img.save(p, "PNG")
    return p


def _finite(v: Any) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _vtext(text: str, font: Any) -> Image.Image:
    """A horizontal text image rotated by 90 degrees (used for y-axis labels)."""
    probe = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    bbox = probe.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0] + 4, bbox[3] - bbox[1] + 4
    img = Image.new("RGB", (w, h), WHITE)
    ImageDraw.Draw(img).text((2, 2), text, fill=BLACK, font=font)
    return img.transpose(Image.Transpose.ROTATE_90)


def _line_plot(path: Union[str, Path], *, title: str, banner: str, series: Sequence[Tuple[str, List[Tuple[float, float]]]],
               xlabel: str, ylabel: str, note: str = "", vlines: Sequence[Tuple[float, str]] = (),
               size: Tuple[int, int] = (720, 460)) -> Path:
    W, H = size
    font = _font()
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    _banner(d, W, banner, font)
    d.text((8, 26), title, fill=BLACK, font=font)
    x0, y0, x1, y1 = 74, 56, W - 24, H - 62
    clean = [(name, [(float(x), float(y)) for x, y in pts if _finite(x) and _finite(y)]) for name, pts in series]
    allpts = [p for _, pts in clean for p in pts]
    if not allpts:
        d.text((x0, (y0 + y1) // 2), "NO DATA (NOT_MEASURED)" + (f": {note}" if note else ""), fill=GREY, font=font)
        _save(img, path)
        return Path(path)
    xs = [p[0] for p in allpts]
    ys = [p[1] for p in allpts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax == xmin:
        xmax = xmin + 1.0
    if ymax == ymin:
        ymax, ymin = ymax + 0.5, ymin - 0.5
    pad = 0.04 * (ymax - ymin)
    ymin, ymax = ymin - pad, ymax + pad

    def px(x: float) -> float:
        return x0 + (x - xmin) / (xmax - xmin) * (x1 - x0)

    def py(y: float) -> float:
        return y1 - (y - ymin) / (ymax - ymin) * (y1 - y0)

    for k in range(5):
        gy = ymin + k * (ymax - ymin) / 4.0
        d.line([(x0, py(gy)), (x1, py(gy))], fill=LIGHT)
        d.text((x0 - 46, py(gy) - 6), f"{gy:.3g}", fill=BLACK, font=font)
        gx = xmin + k * (xmax - xmin) / 4.0
        d.line([(px(gx), y0), (px(gx), y1)], fill=LIGHT)
        d.text((px(gx) - 10, y1 + 6), f"{gx:.3g}", fill=BLACK, font=font)
    d.rectangle([x0, y0, x1, y1], outline=BLACK)
    for xv, text in vlines:
        if xmin <= xv <= xmax:
            d.line([(px(xv), y0), (px(xv), y1)], fill=GREY)
            d.text((px(xv) + 3, y0 + 2), text, fill=GREY, font=font)
    for i, (name, pts) in enumerate(clean):
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        if len(pts) >= 2:
            d.line([(px(x), py(y)) for x, y in pts], fill=color, width=2)
        for x, y in pts:
            d.ellipse([px(x) - 3, py(y) - 3, px(x) + 3, py(y) + 3], fill=color)
        d.rectangle([x1 - 210, y0 + 6 + 16 * i, x1 - 196, y0 + 18 + 16 * i], fill=color)
        d.text((x1 - 190, y0 + 6 + 16 * i), name, fill=BLACK, font=font)
    d.text((x0 + (x1 - x0) // 2 - 40, y1 + 26), xlabel, fill=BLACK, font=font)
    yl = _vtext(ylabel, font)
    img.paste(yl, (6, (y0 + y1) // 2 - yl.size[1] // 2))
    _save(img, path)
    return Path(path)


def loss_curve(path: Union[str, Path], *, step_points: Sequence[Tuple[float, float]],
               val_points: Sequence[Tuple[float, float]], banner: str) -> Path:
    """Train loss per optimizer step (solid) and validation loss per epoch (x = last optimizer step of the epoch)."""
    return _line_plot(path, title="Loss: train per optimizer step, validation per epoch", banner=banner,
                      series=[("train loss (per step)", list(step_points)), ("val loss (per epoch)", list(val_points))],
                      xlabel="optimizer step", ylabel="loss", note="metrics/train.csv or validation.csv absent")


def iou_curve(path: Union[str, Path], *, epochs: Sequence[float], drv: Sequence[float], dyn: Sequence[float],
              best_epoch: Optional[float], banner: str) -> Path:
    """Validation IoU per epoch (per-frame mean, p3_val, selection mask). The best epoch is marked."""
    drv_pts = list(zip(epochs, drv))
    dyn_pts = list(zip(epochs, dyn))
    vlines = [(float(best_epoch), "best")] if best_epoch is not None else []
    return _line_plot(path, title="Validation IoU per epoch (p3_val, observable mask, frame mean)", banner=banner,
                      series=[("drivable IoU", drv_pts), ("dynamic IoU", dyn_pts)], xlabel="epoch (0-based)",
                      ylabel="IoU", note="metrics/validation.csv absent", vlines=vlines)


def _binary_tile(values: np.ndarray, valid: Optional[np.ndarray]) -> Image.Image:
    """(R, C) bool -> RGB tile. White = positive, dark = negative; blue tint outside the valid (eval) cells."""
    v = np.asarray(values, dtype=bool)
    rgb = np.zeros(v.shape + (3,), dtype=np.uint8)
    rgb[v] = (250, 250, 250)
    rgb[~v] = (35, 35, 35)
    if valid is not None:
        out = ~np.asarray(valid, dtype=bool)
        rgb[out] = (rgb[out] * 0.5 + np.array([0, 0, 150]) * 0.5).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def predictions(path: Union[str, Path], *, blocks: Sequence[Dict[str, Any]], banner: str) -> Path:
    """Per frame block: rows = layers (drivable, dynamic); columns = GT, learned (p > 0.5), reference (p > 0.5).

    ``blocks[i]``: {"title": str, "layers": [{"name", "gt", "learned", "reference" (or None), "valid", "reference_note"}]}
    Maps are stored as (R, C) with row 0 = largest x (forward) and column 0 = largest y (left), the grid convention
    of ``training.p3_eval.bev_cell_centres``. A blue tint marks cells outside the evaluation mask ``valid``.
    """
    font = _font()
    tile_w, tile_h, pad = 160, 240, 12
    col_titles = ["GT", "learned (p>0.5)", "reference (p>0.5)"]
    n_rows = sum(len(b["layers"]) for b in blocks) or 1
    W = 3 * (tile_w + pad) + 170
    H = 40 + sum(30 + len(b["layers"]) * (tile_h + pad) for b in blocks) + 40
    H = max(H, 120)
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    _banner(d, W, banner, font)
    y = 26
    if not blocks:
        d.text((8, y + 10), "NO FRAMES (NOT_MEASURED)", fill=GREY, font=font)
        _save(img, path)
        return Path(path)
    for b in blocks:
        d.text((8, y), str(b["title"]), fill=BLACK, font=font)
        y += 16
        for c, ct in enumerate(col_titles):
            d.text((90 + c * (tile_w + pad), y), ct, fill=GREY, font=font)
        y += 14
        for lay in b["layers"]:
            d.text((4, y + tile_h // 2), str(lay["name"])[:9], fill=BLACK, font=font)
            tiles = [lay["gt"], lay["learned"], lay["reference"]]
            for c, arr in enumerate(tiles):
                x = 90 + c * (tile_w + pad)
                if arr is None:
                    d.rectangle([x, y, x + tile_w, y + tile_h], outline=GREY)
                    note = str(lay.get("reference_note") or "NOT_AVAILABLE")
                    d.text((x + 4, y + 4), note[:40], fill=GREY, font=font)
                    continue
                t = _binary_tile(arr, lay.get("valid"))
                t = t.resize((tile_w, tile_h), Image.Resampling.NEAREST)
                img.paste(t, (x, y))
            y += tile_h + pad
        y += 6
    d.text((8, H - 16), "blue tint = outside the evaluation cells (reference eval_cells) | row 0 = forward (+x)",
           fill=GREY, font=font)
    _save(img, path)
    return Path(path)


def confusion_matrix(path: Union[str, Path], *, tables: Dict[str, Dict[str, Any]], banner: str) -> Path:
    """Rows = masks, columns = drivable and dynamic. Each cell: 2x2 row-normalised matrix (GT rows, prediction columns).

    ``tables[mask][layer]`` = {"normalized": [[TN, FP], [FN, TP]], "counts": [[..]]} or {"status": ..., "reason": ...}.
    """
    font = _font()
    cell_w, cell_h = 250, 230
    masks = list(tables.keys())
    W = 2 * cell_w + 110
    H = 40 + len(masks) * cell_h + 30
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    _banner(d, W, banner, font)
    layers = ["drivable", "dynamic"]
    for c, lay in enumerate(layers):
        d.text((110 + c * cell_w + 60, 26), lay, fill=BLACK, font=font)
    for r, mk in enumerate(masks):
        top = 44 + r * cell_h
        d.text((4, top + 60), mk[:14], fill=BLACK, font=font)
        for c, lay in enumerate(layers):
            x0 = 110 + c * cell_w
            tab = tables.get(mk, {}).get(lay, {})
            if "normalized" not in tab:
                d.rectangle([x0, top, x0 + cell_w - 16, top + cell_h - 30], outline=GREY)
                d.text((x0 + 6, top + 6), f"NOT_COMPUTABLE: {tab.get('reason', '')}"[:44], fill=GREY, font=font)
                continue
            norm = np.asarray(tab["normalized"], dtype=float)
            counts = np.asarray(tab["counts"], dtype=float)
            sq = 80
            for i in range(2):
                for j in range(2):
                    val = norm[i, j] if np.isfinite(norm[i, j]) else 0.0
                    shade = int(255 - 180 * val)
                    bx, by = x0 + 40 + j * sq, top + 30 + i * sq
                    d.rectangle([bx, by, bx + sq - 2, by + sq - 2], fill=(shade, shade, 255))
                    d.text((bx + 4, by + 6), f"{norm[i, j]:.3f}" if np.isfinite(norm[i, j]) else "nan",
                           fill=BLACK, font=font)
                    d.text((bx + 4, by + 22), f"n={int(counts[i, j])}", fill=BLACK, font=font)
            d.text((x0 + 40, top + 14), "pred 0        pred 1", fill=GREY, font=font)
            d.text((x0 + 4, top + 30 + 28), "GT 0", fill=GREY, font=font)
            d.text((x0 + 4, top + 30 + sq + 28), "GT 1", fill=GREY, font=font)
    d.text((8, H - 18), "row-normalised: each GT row sums to 1 (TN/FP over GT 0; FN/TP over GT 1)", fill=GREY, font=font)
    _save(img, path)
    return Path(path)
