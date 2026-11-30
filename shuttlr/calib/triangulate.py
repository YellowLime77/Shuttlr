"""Two-view triangulation and single-ray back-projection.

Given two calibrated cameras and a corresponding pixel in each, recover the 3D
world point. Uses the linear DLT on normalized (undistorted) rays, then a nonlinear
refinement that minimizes total reprojection error in both distorted images.

For frames where the point is seen in only one camera, `back_project_ray` +
`intersect_ground` give the world ray / its floor intersection.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

from .camera import CameraCalib


def _normalized_P(calib: CameraCalib) -> np.ndarray:
    """Projection matrix for normalized (K^-1, undistorted) coordinates: [R|t]."""
    return np.hstack([calib.R, calib.t])


def triangulate_points(
    cam_a: CameraCalib,
    cam_b: CameraCalib,
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    refine: bool = True,
) -> np.ndarray:
    """Triangulate Nx2 / Nx2 correspondences -> Nx3 world points (metres)."""
    pts_a = np.asarray(pts_a, float).reshape(-1, 2)
    pts_b = np.asarray(pts_b, float).reshape(-1, 2)
    na = cam_a.undistort_points(pts_a).T   # 2xN normalized
    nb = cam_b.undistort_points(pts_b).T
    Pa, Pb = _normalized_P(cam_a), _normalized_P(cam_b)

    Xh = cv2.triangulatePoints(Pa, Pb, na, nb)   # 4xN homogeneous
    X = (Xh[:3] / Xh[3]).T                        # Nx3

    if refine:
        X = np.array([
            _refine_point(cam_a, cam_b, pa, pb, x0)
            for pa, pb, x0 in zip(pts_a, pts_b, X)
        ])
    return X


def triangulate_point(cam_a, cam_b, pt_a, pt_b, refine: bool = True) -> np.ndarray:
    return triangulate_points(cam_a, cam_b, [pt_a], [pt_b], refine=refine)[0]


def _refine_point(cam_a, cam_b, pa, pb, x0) -> np.ndarray:
    def resid(X):
        ea = cam_a.project(X.reshape(1, 3))[0] - pa
        eb = cam_b.project(X.reshape(1, 3))[0] - pb
        return np.concatenate([ea, eb])
    sol = least_squares(resid, x0, method="lm", max_nfev=100)
    return sol.x


def reprojection_error(
    cam_a, cam_b, pts_a, pts_b, X
) -> np.ndarray:
    """Per-point mean reprojection error across both views (pixels)."""
    pts_a = np.asarray(pts_a, float).reshape(-1, 2)
    pts_b = np.asarray(pts_b, float).reshape(-1, 2)
    X = np.asarray(X, float).reshape(-1, 3)
    ea = np.linalg.norm(cam_a.project(X) - pts_a, axis=1)
    eb = np.linalg.norm(cam_b.project(X) - pts_b, axis=1)
    return 0.5 * (ea + eb)


# -- single-view helpers ---------------------------------------------------
def back_project_ray(calib: CameraCalib, pt2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (origin, direction) of the world-space ray through a pixel.

    origin is the camera centre; direction is a unit vector in world coords.
    """
    n = calib.undistort_points(np.asarray(pt2d, float).reshape(1, 2))[0]
    ray_cam = np.array([n[0], n[1], 1.0])
    dir_world = calib.R.T @ ray_cam
    dir_world /= np.linalg.norm(dir_world)
    return calib.center, dir_world


def intersect_ground(calib: CameraCalib, pt2d: np.ndarray, z: float = 0.0) -> np.ndarray:
    """Intersect the back-projected ray with the plane Z=z (floor by default)."""
    origin, d = back_project_ray(calib, pt2d)
    if abs(d[2]) < 1e-9:
        raise ValueError("ray parallel to ground plane")
    s = (z - origin[2]) / d[2]
    return origin + s * d
