"""Calibrate one camera from a picked-points json; write calib json + report.

Usage:
    python scripts/calibrate.py config/points_cam1.json --out config/calib_cam1.json
    # optionally record the path into the session:
    python scripts/calibrate.py config/points_cam1.json --session config/session.yaml --cam a
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttlr.calib import load_court                     # noqa: E402
from shuttlr.calib.calibrate import calibrate_camera     # noqa: E402
from shuttlr.session import Session                       # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("points")
    ap.add_argument("--out", default=None)
    ap.add_argument("--session", default=None)
    ap.add_argument("--cam", choices=["a", "b"], default=None)
    ap.add_argument("--principal-point", action="store_true",
                    help="also optimize principal point (needs many well-spread points)")
    ap.add_argument("--distortion", action="store_true",
                    help="force radial distortion optimization")
    args = ap.parse_args()

    d = json.load(open(args.points))
    court = load_court()
    keys = list(d["points"].keys())
    obj = court.points(keys)
    img = np.array([d["points"][k] for k in keys], float)
    size = tuple(d["image_size"])

    res = calibrate_camera(
        obj, img, size, keys,
        optimize_principal_point=args.principal_point,
        optimize_distortion=(True if args.distortion else None),
    )
    print(f"calibrated from {len(keys)} points  ->  rms={res.rms:.3f}px  max={res.max:.3f}px")
    print(f"  focal={res.calib.K[0,0]:.1f}px   centre(world)={np.round(res.calib.center,3)}")
    order = np.argsort(res.residuals)[::-1]
    print("  per-point residuals (worst first):")
    for i in order:
        flag = "  <-- check" if res.residuals[i] > 3 * res.rms and res.residuals[i] > 2 else ""
        print(f"    {res.keys[i]:14s} {res.residuals[i]:6.2f}px{flag}")

    out = args.out or str(Path(args.points).with_name(
        Path(args.points).stem.replace("points", "calib") + ".json"))
    res.calib.save(out)
    print(f"wrote {out}")

    if args.session and args.cam:
        sess = Session.load(args.session)
        (sess.cam_a if args.cam == "a" else sess.cam_b).calib = str(out)
        sess.save(args.session)
        print(f"recorded calib path in {args.session} (cam {args.cam})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
