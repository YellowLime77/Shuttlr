"""Shot-type classification and in/out calls from per-shot flight physics.

Badminton shot types are defined by *how* the shuttle was struck and *where* it
goes, both of which the fitted flight gives us directly: contact height and launch
velocity (speed + elevation angle), the apex, and the predicted landing zone. The
classifier is a transparent rule tree over those features - easy to inspect and
tune, and upgradeable to a learned model (or a pose-aware one) later.

Court zones (receiving side), by |landing y|:
  front  |y| < short service line (1.98 m)
  mid    up to ~4.7 m
  back   beyond, toward the back boundary (6.7 m)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..calib.court_model import CourtModel
from ..trajectory.segment import Shot


@dataclass
class ShotFeatures:
    contact_h: float          # height at contact (m)
    speed: float              # launch speed (m/s)
    elevation: float          # launch angle above horizontal (deg; <0 = hit down)
    apex: float               # arc apex height (m)
    land_depth: float         # |landing y| on receiving side (m)
    contact_depth: float      # |contact y| (m) - how deep the hitter was


@dataclass
class ClassifiedShot:
    shot: Shot
    shot_type: str
    features: ShotFeatures
    call: str                 # "in" / "out" / "" (unknown)
    call_margin: float        # metres inside(+)/outside(-) nearest boundary


def _features(shot: Shot) -> ShotFeatures | None:
    if shot.flight is None:
        return None
    v0 = shot.flight.v0
    speed = float(np.linalg.norm(v0))
    vh = float(np.linalg.norm(v0[:2]))
    elev = float(np.degrees(np.arctan2(v0[2], vh))) if vh > 1e-6 else 90.0
    land_depth = abs(shot.landing[1][1]) if shot.landing else float("nan")
    return ShotFeatures(
        contact_h=float(shot.flight.p0[2]),
        speed=speed, elevation=elev, apex=float(shot.apex_height),
        land_depth=land_depth, contact_depth=abs(float(shot.flight.p0[1])),
    )


def classify_shot(shot: Shot, is_serve: bool = False) -> tuple[str, ShotFeatures | None]:
    """Return (shot_type, features). `is_serve` marks the first shot of a rally."""
    f = _features(shot)
    if f is None:
        return "?", None
    # A legal serve is struck underhand below ~1.15 m; only trust the serve label
    # when the window genuinely starts at one (is_serve) AND the contact is low.
    if is_serve and f.contact_h < 1.3:
        return "serve", f

    ld = f.land_depth if np.isfinite(f.land_depth) else 3.0
    # rule tree (order matters: most specific first)
    if f.speed > 26 and f.elevation < 2 and f.contact_h > 1.9:
        return "smash", f
    if f.elevation > 24 and f.apex > 3.0 and ld > 4.3:
        return "clear", f
    if f.contact_h > 1.75 and f.speed < 15 and ld < 2.4:
        return "drop", f
    if f.contact_h < 1.4 and ld < 1.9 and f.speed < 12:
        return "net", f
    # slow, lofted shot from a low contact: a lift / defensive clear / push
    if f.speed < 16 and f.elevation > 16 and f.contact_h < 1.7:
        return "lift", f
    if f.apex < 2.4 and f.speed > 15 and -8 < f.elevation < 20:
        return "drive", f
    # fallbacks
    if f.apex > 3.0:
        return "clear", f
    return "drive", f


def landing_call(shot: Shot, court: CourtModel) -> tuple[str, float]:
    """In/out vs the singles court. Returns (call, signed margin metres).

    Positive margin = inside the nearest boundary; negative = past it. Meaningful
    as a real call only for the rally-ENDING shot (others are struck before landing);
    for mid-rally shots it is the 'would-have-landed' projection.
    """
    if shot.landing is None:
        return "", 0.0
    x, y = float(shot.landing[1][0]), float(shot.landing[1][1])
    sw, L = court.singles_half_width, court.half_length
    mx = sw - abs(x)      # + inside sideline
    my = L - abs(y)       # + inside back boundary
    margin = min(mx, my)
    return ("in" if margin >= 0 else "out"), float(margin)


def classify_rally(rally, court: CourtModel, mark_serve: bool = True) -> list[ClassifiedShot]:
    out: list[ClassifiedShot] = []
    for i, s in enumerate(rally.shots):
        stype, f = classify_shot(s, is_serve=(mark_serve and i == 0))
        call, margin = landing_call(s, court)
        out.append(ClassifiedShot(shot=s, shot_type=stype, features=f,
                                  call=call, call_margin=margin))
    return out
