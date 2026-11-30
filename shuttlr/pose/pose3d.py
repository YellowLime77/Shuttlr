"""Assign detected people to court halves and triangulate their 3D skeletons.

Two problems solved here:

1. **Which detections are our players?** Each person's foot pixel is ray-cast to the
   court plane, giving a world position in metres. People on neighbouring courts or
   standing behind the baselines fall outside the court box and are dropped. In
   singles the survivor with the best score on each half of the net is that player.

2. **Which person in camera A is which in camera B?** Because step 1 already puts
   every candidate in *world* coordinates, association is free: the player on the
   +Y half in camera A is the player on the +Y half in camera B. No appearance
   matching, no epipolar search.

Keypoints confident in both views are then triangulated; the rest are left NaN.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..calib.camera import CameraCalib
from ..calib.court_model import CourtModel
from ..calib.triangulate import intersect_ground, triangulate_points
from .pose2d import Person, SKELETON


@dataclass
class PlayerAssignment:
    north: Person | None = None      # player on the +Y half
    south: Person | None = None      # player on the -Y half
    north_ground: np.ndarray | None = None
    south_ground: np.ndarray | None = None


def assign_players(
    persons: list[Person],
    calib: CameraCalib,
    court: CourtModel,
    margin: float = 1.5,
    min_score: float = 0.4,
) -> PlayerAssignment:
    """Keep the best-scoring person on each court half; drop everyone off-court."""
    xlim = court.singles_half_width + margin
    ylim = court.half_length + margin
    best: dict[str, tuple[float, Person, np.ndarray]] = {}
    for p in persons:
        if p.score < min_score:
            continue
        fp = p.foot_pixel()
        if fp is None:
            continue
        try:
            g = intersect_ground(calib, fp, z=0.0)
        except ValueError:
            continue
        if abs(g[0]) > xlim or abs(g[1]) > ylim:
            continue                      # another court, or a spectator
        half = "north" if g[1] >= 0 else "south"
        if half not in best or p.score > best[half][0]:
            best[half] = (p.score, p, g)
    a = PlayerAssignment()
    if "north" in best:
        a.north, a.north_ground = best["north"][1], best["north"][2]
    if "south" in best:
        a.south, a.south_ground = best["south"][1], best["south"][2]
    return a


@dataclass
class PoseFrame3D:
    t: float
    players: dict[str, np.ndarray] = field(default_factory=dict)   # half -> (17,3), NaN where missing
    ground: dict[str, np.ndarray] = field(default_factory=dict)    # half -> (3,) floor position


def triangulate_pose(
    pa: Person, pb: Person,
    calib_a: CameraCalib, calib_b: CameraCalib,
    kp_conf: float = 0.3, max_reproj: float = 40.0,
) -> np.ndarray:
    """Triangulate COCO-17 keypoints seen confidently in both views -> (17,3)."""
    out = np.full((17, 3), np.nan)
    idx = [i for i in range(17) if pa.kp[i, 2] >= kp_conf and pb.kp[i, 2] >= kp_conf]
    if not idx:
        return out
    A = np.array([pa.kp[i, :2] for i in idx], float)
    B = np.array([pb.kp[i, :2] for i in idx], float)
    X = triangulate_points(calib_a, calib_b, A, B)
    # reject keypoints whose rays don't really meet (one view mis-detected a limb)
    ra = np.linalg.norm(calib_a.project(X) - A, axis=1)
    rb = np.linalg.norm(calib_b.project(X) - B, axis=1)
    for j, i in enumerate(idx):
        if 0.5 * (ra[j] + rb[j]) <= max_reproj:
            out[i] = X[j]
    return out


def limb_lengths(kp3d: np.ndarray) -> dict[str, float]:
    """Limb lengths (m) for sanity-checking a 3D skeleton over time."""
    out = {}
    for a, b in SKELETON:
        if not (np.isnan(kp3d[a]).any() or np.isnan(kp3d[b]).any()):
            out[f"{a}-{b}"] = float(np.linalg.norm(kp3d[a] - kp3d[b]))
    return out
