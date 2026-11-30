"""Attribute each shot to the player who hit it.

The robust signal is the shuttle's travel direction, not the contact position: a
shot flying toward +Y *must* have been struck by the player on the -Y (south) half,
whatever the exact contact point — this holds even for a net shot played with the
racket right at the net, where the contact y is ~0 and its sign is meaningless.

If 3D pose is available we additionally confirm the attributed player was actually
near the contact point, and derive contact-relative features (overhead vs underarm)
that a trajectory alone can't give.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIDES = ("north", "south")


def other_side(side: str) -> str:
    return "south" if side == "north" else "north"


def hitter_side(shot) -> str:
    """Which half the player who struck this shot was standing on."""
    # travelling +Y => struck from the -Y (south) half
    return "south" if shot.direction == "+Y" else "north"


@dataclass
class ShotAttribution:
    hitter: str                 # "north" / "south"
    receiver: str
    contact_h: float            # contact height (m)
    stroke: str                 # "overhead" / "midcourt" / "underarm" / "?"
    player_dist: float          # m from attributed player to contact point (NaN if no pose)
    confirmed: bool             # pose put that player near the contact


def _pose_at(pose, side: str, t: float, max_dt: float = 0.15):
    """Player floor position (3,) at time t from a loaded pose npz, or None."""
    if pose is None:
        return None
    ts = pose["t"]
    if len(ts) == 0:
        return None
    i = int(np.argmin(np.abs(ts - t)))
    if abs(ts[i] - t) > max_dt:
        return None
    g = pose[f"{side}_ground"][i]
    return None if np.isnan(g).any() else g


def attribute_shot(shot, pose=None, near_m: float = 2.5) -> ShotAttribution:
    """Attribute one shot; `pose` is a loaded track_pose npz (or None)."""
    h = hitter_side(shot)
    r = other_side(h)
    contact_h = float(shot.flight.p0[2]) if shot.flight is not None else float("nan")

    # stroke class from contact height (shoulder ~1.4 m, overhead reach ~2.0 m)
    if not np.isfinite(contact_h):
        stroke = "?"
    elif contact_h >= 1.9:
        stroke = "overhead"
    elif contact_h >= 1.1:
        stroke = "midcourt"
    else:
        stroke = "underarm"

    dist, confirmed = float("nan"), False
    if pose is not None and shot.flight is not None:
        g = _pose_at(pose, h, shot.t0)
        if g is not None:
            dist = float(np.linalg.norm(g[:2] - shot.flight.p0[:2]))
            confirmed = dist <= near_m
    return ShotAttribution(hitter=h, receiver=r, contact_h=contact_h, stroke=stroke,
                           player_dist=dist, confirmed=confirmed)
