"""Compute the image region occupied by our court (+ the airspace above it).

Used to crop frames before shuttle detection so the model (a) ignores adjacent
courts in a busy hall and (b) sees the shuttle at higher effective resolution.
The crop must include the vertical airspace the shuttle flies through, so we
project the court corners at a range of heights, not just the floor.
"""
from __future__ import annotations

import numpy as np

from .camera import CameraCalib
from .court_model import CourtModel


def court_image_bbox(
    calib: CameraCalib,
    court: CourtModel,
    z_max: float = 7.0,
    margin_frac: float = 0.04,
) -> tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) pixel bbox of the court volume, clamped to image.

    Projects the doubles corners and net posts at heights 0..z_max so high clears
    stay inside the crop. `margin_frac` pads the box by a fraction of its size.
    """
    dw = court.doubles_half_width
    L = court.half_length
    base = np.array([
        [-dw, -L, 0], [dw, -L, 0], [dw, L, 0], [-dw, L, 0],   # floor corners
        [-dw, 0, 0], [dw, 0, 0],                               # net-post bases
    ], float)
    pts = []
    for z in np.linspace(0.0, z_max, 4):
        p = base.copy()
        p[:, 2] = z
        pts.append(p)
    pts = np.vstack(pts)

    proj = calib.project(pts)
    w, h = calib.image_size
    x0, y0 = proj[:, 0].min(), proj[:, 1].min()
    x1, y1 = proj[:, 0].max(), proj[:, 1].max()
    mx = (x1 - x0) * margin_frac
    my = (y1 - y0) * margin_frac
    x0 = int(np.clip(x0 - mx, 0, w - 1))
    y0 = int(np.clip(y0 - my, 0, h - 1))
    x1 = int(np.clip(x1 + mx, 1, w))
    y1 = int(np.clip(y1 + my, 1, h))
    return x0, y0, x1, y1
