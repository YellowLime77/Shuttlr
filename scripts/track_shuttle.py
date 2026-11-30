"""Run TrackNetV3 shuttle detection over a time window of one camera.

Saves a per-frame 2D track (NPZ + CSV) and, optionally, an overlay video. If a
calibration is given, frames are cropped to the court region first (excludes
adjacent courts, boosts shuttle resolution).

Usage:
    python scripts/track_shuttle.py cam1.mp4 --start 400 --end 406 \
        --ckpt models/ckpts/TrackNet_best.pt --out data/cache/track_cam1 \
        [--calib config/calib_cam1.json] [--video]
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttlr.io import VideoReader                       # noqa: E402
from shuttlr.shuttle import ShuttleTracker               # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0.0, help="window start (seconds)")
    ap.add_argument("--end", type=float, default=None, help="window end (seconds)")
    ap.add_argument("--ckpt", default=str(ROOT / "models" / "ckpts" / "TrackNet_best.pt"))
    ap.add_argument("--calib", default=None, help="calib json -> crop to court")
    ap.add_argument("--out", required=True, help="output path prefix")
    ap.add_argument("--overlay", action="store_true", help="also write overlay mp4")
    args = ap.parse_args()

    reader = VideoReader(args.video)
    fps = reader.info.fps
    frames, times = [], []
    for t, f in reader.iter_window(args.start, args.end):
        frames.append(f); times.append(t)
    reader.close()
    print(f"loaded {len(frames)} frames [{args.start}, {args.end}] @ {fps:.2f}fps")

    crop = None
    if args.calib:
        from shuttlr.calib.camera import CameraCalib
        from shuttlr.calib.region import court_image_bbox
        from shuttlr.calib import load_court
        calib = CameraCalib.load(args.calib)
        crop = court_image_bbox(calib, load_court())
        print(f"court crop: {crop}")

    tracker = ShuttleTracker(args.ckpt)
    dets = tracker.infer(frames, crop=crop)
    nvis = sum(d.visible for d in dets)
    print(f"detected shuttle in {nvis}/{len(dets)} frames")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr_t = np.array(times)
    arr_x = np.array([d.x if d.visible else np.nan for d in dets])
    arr_y = np.array([d.y if d.visible else np.nan for d in dets])
    arr_c = np.array([d.confidence for d in dets])
    np.savez(out.with_suffix(".npz"), time=arr_t, x=arr_x, y=arr_y, conf=arr_c,
             fps=fps, source=args.video)
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame_in_window", "time", "x", "y", "visible", "conf"])
        for i, d in enumerate(dets):
            wr.writerow([i, f"{times[i]:.4f}",
                         f"{d.x:.2f}" if d.visible else "",
                         f"{d.y:.2f}" if d.visible else "",
                         int(d.visible), f"{d.confidence:.3f}"])
    print(f"wrote {out.with_suffix('.npz')} and .csv")

    if args.overlay:
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(str(out.with_suffix(".mp4")),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        trail = []
        for i, f in enumerate(frames):
            if crop is not None:
                cv2.rectangle(f, (crop[0], crop[1]), (crop[2], crop[3]), (80, 80, 80), 1)
            if dets[i].visible:
                trail.append((int(dets[i].x), int(dets[i].y)))
            for j in range(1, len(trail)):
                cv2.line(f, trail[j - 1], trail[j], (0, 255, 255), 2)
            if dets[i].visible:
                cv2.circle(f, (int(dets[i].x), int(dets[i].y)), 6, (0, 0, 255), -1)
            trail = trail[-30:]
            vw.write(f)
        vw.release()
        print(f"wrote {out.with_suffix('.mp4')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
