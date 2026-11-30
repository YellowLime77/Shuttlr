"""Single-view camera calibration from labeled court landmarks.

Phone intrinsics are unknown, so we:
  1. guess the focal length from the image width,
  2. solve extrinsics with PnP (needs the out-of-plane net-post tops to be
     well-conditioned — pure floor points are coplanar and can't fix focal length),
  3. jointly bundle-adjust focal length (+ optional principal point / radial
     distortion) and extrinsics to minimize reprojection error over all landmarks.

`calibrate_camera` returns a :class:`CameraCalib` plus per-point residuals so the
picking UI can flag a mis-clicked landmark.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from .camera import CameraCalib


@dataclass
class CalibResult:
    calib: CameraCalib
    keys: list[str]
    residuals: np.ndarray     # (N,) per-point reprojection error, pixels
    rms: float
    max: float


def _initial_focal(image_size: tuple[int, int], hfov_deg: float = 65.0) -> float:
    w = image_size[0]
    return 0.5 * w / np.tan(np.radians(hfov_deg) / 2.0)


def _pack(rvec, tvec, f, cx, cy, k1, k2, flags):
    p = [*rvec.ravel(), *tvec.ravel()]
    if flags["f"]:
        p.append(f)
    if flags["pp"]:
        p += [cx, cy]
    if flags["dist"]:
        p += [k1, k2]
    return np.array(p, float)


def _unpack(p, f0, cx0, cy0, k1_0, k2_0, flags):
    i = 6
    rvec = p[0:3]
    tvec = p[3:6]
    f = f0
    cx, cy = cx0, cy0
    k1, k2 = k1_0, k2_0
    if flags["f"]:
        f = p[i]; i += 1
    if flags["pp"]:
        cx, cy = p[i], p[i + 1]; i += 2
    if flags["dist"]:
        k1, k2 = p[i], p[i + 1]; i += 2
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], float)
    dist = np.array([k1, k2, 0.0, 0.0, 0.0], float)
    return rvec, tvec, K, dist


def calibrate_camera(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    image_size: tuple[int, int],
    keys: list[str] | None = None,
    init_focal: float | None = None,
    optimize_principal_point: bool = False,
    optimize_distortion: bool | None = None,
    robust_px: float | None = 3.0,
) -> CalibResult:
    """Calibrate one camera from >=6 landmark correspondences.

    `optimize_distortion` defaults to True when there are >=12 points (enough to
    avoid overfitting the two radial terms), else False.

    `robust_px`: soft-L1 loss scale in pixels. Residuals beyond this are
    down-weighted so a few imprecise/occluded clicks don't distort the whole
    solution (recommended). Set to None for a plain least-squares fit.
    """
    obj_pts = np.asarray(obj_pts, float).reshape(-1, 3)
    img_pts = np.asarray(img_pts, float).reshape(-1, 2)
    n = len(obj_pts)
    if n < 6:
        raise ValueError(f"need >=6 correspondences, got {n}")
    if keys is None:
        keys = [str(i) for i in range(n)]

    w, h = image_size
    f0 = init_focal if init_focal else _initial_focal(image_size)
    cx0, cy0 = w / 2.0, h / 2.0
    K0 = np.array([[f0, 0, cx0], [0, f0, cy0], [0, 0, 1]], float)
    dist0 = np.zeros(5)

    # --- initial extrinsics via PnP -------------------------------------
    ok, rvec, tvec = cv2.solvePnP(
        obj_pts, img_pts, K0, dist0, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        # fall back to a robust EPNP init
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K0, dist0, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            raise RuntimeError("PnP failed to initialize extrinsics")

    if optimize_distortion is None:
        optimize_distortion = n >= 12
    flags = {"f": True, "pp": optimize_principal_point, "dist": optimize_distortion}

    def residual(p):
        rv, tv, K, dist = _unpack(p, f0, cx0, cy0, 0.0, 0.0, flags)
        proj, _ = cv2.projectPoints(obj_pts, rv, tv, K, dist)
        return (proj.reshape(-1, 2) - img_pts).ravel()

    p0 = _pack(rvec, tvec, f0, cx0, cy0, 0.0, 0.0, flags)
    if robust_px is not None:
        sol = least_squares(residual, p0, method="trf", loss="soft_l1",
                            f_scale=robust_px, max_nfev=1000)
    else:
        sol = least_squares(residual, p0, method="lm", max_nfev=500)

    rv, tv, K, dist = _unpack(sol.x, f0, cx0, cy0, 0.0, 0.0, flags)
    proj = cv2.projectPoints(obj_pts, rv, tv, K, dist)[0].reshape(-1, 2)
    per_pt = np.linalg.norm(proj - img_pts, axis=1)
    rms = float(np.sqrt(np.mean(per_pt ** 2)))
    mx = float(np.max(per_pt))

    calib = CameraCalib(
        K=K, dist=dist, rvec=rv.ravel(), tvec=tv.ravel(),
        image_size=(w, h), reproj_rms=rms, reproj_max=mx,
    )
    return CalibResult(calib=calib, keys=list(keys), residuals=per_pt, rms=rms, max=mx)
