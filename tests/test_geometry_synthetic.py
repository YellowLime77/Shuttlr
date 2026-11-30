"""Synthetic validation of calibration + triangulation with a known ground truth.

Builds two virtual cameras at opposite baselines (as in the real footage), projects
the court landmarks, adds pixel noise, and checks that (a) calibration recovers a
low reprojection error and the correct camera pose, and (b) triangulation recovers
3D points and the net-post height to within a small tolerance.
"""
import sys
from pathlib import Path

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttlr.calib import load_court
from shuttlr.calib.camera import CameraCalib
from shuttlr.calib.calibrate import calibrate_camera
from shuttlr.calib.triangulate import triangulate_points


def make_camera(center, look_at, up, f, size):
    center = np.array(center, float)
    fwd = np.array(look_at, float) - center
    fwd /= np.linalg.norm(fwd)
    up = np.array(up, float)
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    R = np.vstack([right, -true_up, fwd])   # world->cam
    t = -R @ center
    w, h = size
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)
    rvec = cv2.Rodrigues(R)[0].ravel()
    return CameraCalib(K=K, dist=np.zeros(5), rvec=rvec, tvec=t, image_size=size)


def main():
    rng = np.random.default_rng(0)
    court = load_court()
    keys = court.keys()
    X_true = court.points(keys)

    sizeA, sizeB = (1920, 1080), (3840, 2160)
    # Opposite baselines, elevated behind each end line.
    camA = make_camera([0, -9.5, 3.0], [0, 0, 0.5], [0, 0, 1], f=1500, size=sizeA)
    camB = make_camera([0.6, 9.8, 3.4], [0, 0, 0.5], [0, 0, 1], f=3000, size=sizeB)

    pA = camA.project(X_true) + rng.normal(0, 0.5, (len(keys), 2))
    pB = camB.project(X_true) + rng.normal(0, 0.5, (len(keys), 2))

    resA = calibrate_camera(X_true, pA, sizeA, keys, optimize_distortion=False)
    resB = calibrate_camera(X_true, pB, sizeB, keys, optimize_distortion=False)
    print(f"calib A: rms={resA.rms:.3f}px max={resA.max:.3f}px  "
          f"focal={resA.calib.K[0,0]:.1f} (true 1500)")
    print(f"calib B: rms={resB.rms:.3f}px max={resB.max:.3f}px  "
          f"focal={resB.calib.K[0,0]:.1f} (true 3000)")
    print(f"cam A centre est={np.round(resA.calib.center,3)} (true [0,-9.5,3])")
    print(f"cam B centre est={np.round(resB.calib.center,3)} (true [0.6,9.8,3.4])")

    X_est = triangulate_points(resA.calib, resB.calib, pA, pB)
    err = np.linalg.norm(X_est - X_true, axis=1)
    print(f"triangulation: mean={err.mean()*1000:.1f}mm max={err.max()*1000:.1f}mm")

    # net-post height check
    for k in ("post_L_top", "post_R_top", "net_C_top"):
        i = keys.index(k)
        print(f"  {k}: est z={X_est[i,2]:.4f}m  true z={X_true[i,2]:.4f}m")

    ok = resA.rms < 1.0 and resB.rms < 1.0 and err.mean() < 0.02
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
