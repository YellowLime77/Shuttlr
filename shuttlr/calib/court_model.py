"""Canonical 3D badminton court model: named landmarks, line segments, boundaries.

Landmarks are generated from the regulation dimensions in ``config/court.yaml`` so
the whole set is complete and internally consistent. Each landmark has a stable
string key (used to correspond a clicked pixel to its 3D point) and a 3D position
in the court world frame (metres, origin at net centre).

Naming: ``<line>_<x>_<y>`` where
  x in {L,C,R}  = left post / centre / right post side  (X < 0 / 0 / > 0)
  y in {N,C,S}  = north / centre / south                (Y > 0 / 0 / < 0)
Lines: back (back boundary), long (doubles long service), short (short service),
net (net-line floor points / posts).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

_DEFAULT_YAML = Path(__file__).resolve().parents[2] / "config" / "court.yaml"


@dataclass(frozen=True)
class Landmark:
    key: str
    xyz: tuple[float, float, float]
    kind: str            # 'floor' or 'net'
    description: str


@dataclass
class CourtModel:
    half_length: float
    doubles_half_width: float
    singles_half_width: float
    short_service: float
    doubles_long_service: float
    net_height_center: float
    net_height_post: float
    landmarks: dict[str, Landmark] = field(default_factory=dict)

    # -- construction -------------------------------------------------------
    def __post_init__(self):
        if not self.landmarks:
            self.landmarks = self._build_landmarks()

    def _build_landmarks(self) -> dict[str, Landmark]:
        L = self.half_length
        dw = self.doubles_half_width
        sw = self.singles_half_width
        ss = self.short_service
        ls = self.doubles_long_service

        xs = {"L": -dw, "R": dw, "l": -sw, "r": sw, "C": 0.0}  # width positions
        lm: dict[str, Landmark] = {}

        def add(key, x, y, z, kind, desc):
            lm[key] = Landmark(key, (float(x), float(y), float(z)), kind, desc)

        for ys, yv in (("N", L), ("S", -L)):
            add(f"back_L_{ys}", -dw, yv, 0, "floor", f"back boundary x doubles sideline ({ys})")
            add(f"back_l_{ys}", -sw, yv, 0, "floor", f"back boundary x singles sideline L ({ys})")
            add(f"back_C_{ys}", 0.0, yv, 0, "floor", f"back boundary x centre line ({ys})")
            add(f"back_r_{ys}", sw, yv, 0, "floor", f"back boundary x singles sideline R ({ys})")
            add(f"back_R_{ys}", dw, yv, 0, "floor", f"back boundary x doubles sideline ({ys})")

        for ys, yv in (("N", ls), ("S", -ls)):
            add(f"long_L_{ys}", -dw, yv, 0, "floor", f"doubles long service x doubles sideline ({ys})")
            add(f"long_l_{ys}", -sw, yv, 0, "floor", f"doubles long service x singles sideline L ({ys})")
            add(f"long_C_{ys}", 0.0, yv, 0, "floor", f"doubles long service x centre line ({ys})")
            add(f"long_r_{ys}", sw, yv, 0, "floor", f"doubles long service x singles sideline R ({ys})")
            add(f"long_R_{ys}", dw, yv, 0, "floor", f"doubles long service x doubles sideline ({ys})")

        for ys, yv in (("N", ss), ("S", -ss)):
            add(f"short_L_{ys}", -dw, yv, 0, "floor", f"short service x doubles sideline ({ys})")
            add(f"short_l_{ys}", -sw, yv, 0, "floor", f"short service x singles sideline L ({ys})")
            add(f"short_C_{ys}", 0.0, yv, 0, "floor", f"short service x centre line ({ys})")
            add(f"short_r_{ys}", sw, yv, 0, "floor", f"short service x singles sideline R ({ys})")
            add(f"short_R_{ys}", dw, yv, 0, "floor", f"short service x doubles sideline ({ys})")

        # Net posts: base (floor) and top (out-of-plane, fixes vertical scale).
        add("post_L_base", -dw, 0, 0, "floor", "left net post base")
        add("post_R_base", dw, 0, 0, "floor", "right net post base")
        add("post_L_top", -dw, 0, self.net_height_post, "net", "left net post top")
        add("post_R_top", dw, 0, self.net_height_post, "net", "right net post top")
        add("net_C_top", 0.0, 0, self.net_height_center, "net", "net centre top (tape)")
        return lm

    # -- accessors ----------------------------------------------------------
    def keys(self) -> list[str]:
        return list(self.landmarks.keys())

    def point(self, key: str) -> np.ndarray:
        return np.array(self.landmarks[key].xyz, float)

    def points(self, keys: list[str]) -> np.ndarray:
        return np.array([self.landmarks[k].xyz for k in keys], float)

    # -- geometry for masking / drawing ------------------------------------
    def singles_boundary(self) -> np.ndarray:
        """Singles court outline on the floor (closed loop), for region masking."""
        sw, L = self.singles_half_width, self.half_length
        return np.array([[-sw, -L, 0], [sw, -L, 0], [sw, L, 0], [-sw, L, 0]], float)

    def line_segments(self) -> list[tuple[str, str]]:
        """Landmark-key pairs describing paintable court lines (for overlays)."""
        segs = [
            # sidelines (doubles + singles), full length
            ("back_L_S", "back_L_N"), ("back_R_S", "back_R_N"),
            ("back_l_S", "back_l_N"), ("back_r_S", "back_r_N"),
            # baselines
            ("back_L_N", "back_R_N"), ("back_L_S", "back_R_S"),
            # short service lines
            ("short_L_N", "short_R_N"), ("short_L_S", "short_R_S"),
            # doubles long service lines
            ("long_L_N", "long_R_N"), ("long_L_S", "long_R_S"),
            # centre lines (short service -> back boundary), both halves
            ("short_C_N", "back_C_N"), ("short_C_S", "back_C_S"),
            # net posts
            ("post_L_base", "post_L_top"), ("post_R_base", "post_R_top"),
            ("post_L_top", "net_C_top"), ("post_R_top", "net_C_top"),
        ]
        return segs


def load_court(path: str | Path = _DEFAULT_YAML) -> CourtModel:
    with open(path) as f:
        d = yaml.safe_load(f)
    return CourtModel(
        half_length=d["half_length"],
        doubles_half_width=d["doubles_half_width"],
        singles_half_width=d["singles_half_width"],
        short_service=d["short_service"],
        doubles_long_service=d["doubles_long_service"],
        net_height_center=d["net_height_center"],
        net_height_post=d["net_height_post"],
    )
