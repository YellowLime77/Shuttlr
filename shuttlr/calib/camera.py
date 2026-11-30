"""Pinhole camera model (intrinsics + distortion + extrinsics) with I/O.

A calibrated camera maps a 3D world point (court metres) to a pixel. We use the
OpenCV convention throughout: ``x_pix = project(K, dist, rvec, tvec, X)``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class CameraCalib:
    K: np.ndarray            # 3x3 intrinsics
    dist: np.ndarray         # (5,) distortion [k1,k2,p1,p2,k3]
    rvec: np.ndarray         # (3,) Rodrigues rotation, world->camera
    tvec: np.ndarray         # (3,) translation, world->camera
    image_size: tuple[int, int]   # (width, height)
    reproj_rms: float = 0.0       # RMS reprojection error (pixels)
    reproj_max: float = 0.0

    # -- derived ------------------------------------------------------------
    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(self.rvec)[0]

    @property
    def t(self) -> np.ndarray:
        return self.tvec.reshape(3, 1)

    @property
    def P(self) -> np.ndarray:
        """3x4 projection matrix K[R|t] (for undistorted/normalized points)."""
        return self.K @ np.hstack([self.R, self.t])

    @property
    def center(self) -> np.ndarray:
        """Camera centre in world coordinates."""
        return (-self.R.T @ self.t).ravel()

    # -- projection ---------------------------------------------------------
    def project(self, pts3d: np.ndarray) -> np.ndarray:
        """Project Nx3 world points to Nx2 pixels (applies distortion)."""
        pts3d = np.asarray(pts3d, float).reshape(-1, 1, 3)
        px, _ = cv2.projectPoints(pts3d, self.rvec, self.tvec, self.K, self.dist)
        return px.reshape(-1, 2)

    def undistort_points(self, pts2d: np.ndarray) -> np.ndarray:
        """Return Nx2 normalized (calibrated) rays for distorted pixels.

        Output points are in normalized image coordinates (K^-1 applied, distortion
        removed) — suitable for triangulation with P = [R|t].
        """
        pts2d = np.asarray(pts2d, float).reshape(-1, 1, 2)
        out = cv2.undistortPoints(pts2d, self.K, self.dist)
        return out.reshape(-1, 2)

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "K": self.K.tolist(),
            "dist": self.dist.ravel().tolist(),
            "rvec": self.rvec.ravel().tolist(),
            "tvec": self.tvec.ravel().tolist(),
            "image_size": list(self.image_size),
            "reproj_rms": float(self.reproj_rms),
            "reproj_max": float(self.reproj_max),
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "CameraCalib":
        return cls(
            K=np.array(d["K"], float),
            dist=np.array(d["dist"], float),
            rvec=np.array(d["rvec"], float).reshape(3),
            tvec=np.array(d["tvec"], float).reshape(3),
            image_size=tuple(d["image_size"]),
            reproj_rms=d.get("reproj_rms", 0.0),
            reproj_max=d.get("reproj_max", 0.0),
        )

    @classmethod
    def load(cls, path: str | Path) -> "CameraCalib":
        with open(path) as f:
            return cls.from_dict(json.load(f))
