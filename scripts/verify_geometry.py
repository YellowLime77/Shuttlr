"""Verify calibration (reprojection overlay) and triangulation (3D court error).

Single camera -> saves an overlay image of the reprojected court on the frame.
Both cameras   -> also triangulates every shared landmark and reports 3D error
                  against the known court model (this needs NO time sync because
                  the court is static).

Usage:
    python scripts/verify_geometry.py \
        --calib-a config/calib_cam1.json --points-a config/points_cam1.json --video-a cam1.mp4 \
        --calib-b config/calib_cam2.json --points-b config/points_cam2.json --video-b cam2.mp4
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttlr.io import VideoReader                       # noqa: E402
from shuttlr.calib import load_court                     # noqa: E402
from shuttlr.calib.camera import CameraCalib             # noqa: E402
from shuttlr.calib.triangulate import triangulate_points, reprojection_error  # noqa: E402

OUT = ROOT / "data" / "cache"


def overlay(court, calib, points_json, video, tag):
    d = json.load(open(points_json))
    r = VideoReader(video)
    frame = r.frame_at_index(int(d["frame"]))
    r.close()
    for a, b in court.line_segments():
        pa = calib.project(court.point(a).reshape(1, 3))[0]
        pb = calib.project(court.point(b).reshape(1, 3))[0]
        cv2.line(frame, tuple(pa.astype(int)), tuple(pb.astype(int)),
                 (0, 200, 255), 2, cv2.LINE_AA)
    # clicked vs reprojected landmark
    for k, xy in d["points"].items():
        xy = np.array(xy)
        rp = calib.project(court.point(k).reshape(1, 3))[0]
        cv2.circle(frame, tuple(xy.astype(int)), 6, (0, 255, 0), 1)     # clicked
        cv2.drawMarker(frame, tuple(rp.astype(int)), (255, 0, 255),
                       cv2.MARKER_CROSS, 14, 2)                         # reprojected
    out = OUT / f"verify_overlay_{tag}.jpg"
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    print(f"[{tag}] overlay -> {out}  (rms={calib.reproj_rms:.2f}px)")


def triangulate_check(court, calib_a, calib_b, pa_json, pb_json):
    da = json.load(open(pa_json))["points"]
    db = json.load(open(pb_json))["points"]
    shared = [k for k in da if k in db]
    if len(shared) < 2:
        print("triangulation check: <2 shared landmarks, skipping")
        return
    pa = np.array([da[k] for k in shared], float)
    pb = np.array([db[k] for k in shared], float)
    X = triangulate_points(calib_a, calib_b, pa, pb)
    Xt = court.points(shared)
    err = np.linalg.norm(X - Xt, axis=1)
    reproj = reprojection_error(calib_a, calib_b, pa, pb, X)
    print(f"\ntriangulation over {len(shared)} shared landmarks:")
    print(f"  3D error  mean={err.mean()*1000:6.1f}mm  max={err.max()*1000:6.1f}mm")
    print(f"  reproj    mean={reproj.mean():6.2f}px  max={reproj.max():6.2f}px")
    for k in ("post_L_top", "post_R_top", "net_C_top"):
        if k in shared:
            i = shared.index(k)
            print(f"  {k}: est z={X[i,2]:.4f}m (true {Xt[i,2]:.4f}m)  err={err[i]*1000:.1f}mm")
    order = np.argsort(err)[::-1][:5]
    print("  worst points:", ", ".join(f"{shared[i]}={err[i]*1000:.0f}mm" for i in order))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib-a"); ap.add_argument("--points-a"); ap.add_argument("--video-a")
    ap.add_argument("--calib-b"); ap.add_argument("--points-b"); ap.add_argument("--video-b")
    args = ap.parse_args()
    court = load_court()

    calib_a = CameraCalib.load(args.calib_a) if args.calib_a else None
    calib_b = CameraCalib.load(args.calib_b) if args.calib_b else None
    if calib_a and args.points_a and args.video_a:
        overlay(court, calib_a, args.points_a, args.video_a, "a")
    if calib_b and args.points_b and args.video_b:
        overlay(court, calib_b, args.points_b, args.video_b, "b")
    if calib_a and calib_b and args.points_a and args.points_b:
        triangulate_check(court, calib_a, calib_b, args.points_a, args.points_b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
