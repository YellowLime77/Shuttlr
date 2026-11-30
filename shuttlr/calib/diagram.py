"""Top-down schematic of the court, used to show the user which landmark to click."""
from __future__ import annotations

import cv2
import numpy as np

from .court_model import CourtModel


def render_court_diagram(
    court: CourtModel,
    highlight: str | None = None,
    placed: set[str] | None = None,
    size: tuple[int, int] = (360, 640),
) -> np.ndarray:
    """Render the court from above (BGR). +Y (north) points up.

    Placed landmarks are drawn green, the highlighted target red (larger), the rest
    grey. A small N/S/L/R compass orients the user.
    """
    placed = placed or set()
    w, h = size
    img = np.full((h, w, 3), 30, np.uint8)
    margin = 40
    dw = court.doubles_half_width
    L = court.half_length

    def to_px(x, y):
        u = margin + (x + dw) / (2 * dw) * (w - 2 * margin)
        v = margin + (L - y) / (2 * L) * (h - 2 * margin)   # +Y up
        return int(round(u)), int(round(v))

    # court lines
    for a, b in court.line_segments():
        pa, pb = court.point(a), court.point(b)
        if pa[2] != 0 or pb[2] != 0:
            continue  # skip net verticals in a flat diagram
        cv2.line(img, to_px(pa[0], pa[1]), to_px(pb[0], pb[1]), (90, 90, 90), 1)

    # landmarks
    for key, lm in court.landmarks.items():
        if lm.kind != "floor" and key not in ("post_L_top", "post_R_top", "net_C_top"):
            pass
        x, y, _ = lm.xyz
        p = to_px(x, y)
        if key == highlight:
            continue  # draw last, on top
        color = (80, 200, 80) if key in placed else (150, 150, 150)
        cv2.circle(img, p, 3, color, -1)

    if highlight and highlight in court.landmarks:
        x, y, _ = court.landmarks[highlight].xyz
        p = to_px(x, y)
        cv2.circle(img, p, 7, (0, 0, 255), 2)
        cv2.drawMarker(img, p, (0, 0, 255), cv2.MARKER_CROSS, 16, 1)

    # compass
    cv2.putText(img, "N", (w // 2 - 6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
    cv2.putText(img, "S", (w // 2 - 6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
    cv2.putText(img, "L", (6, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
    cv2.putText(img, "R", (w - 18, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
    return img
