"""Track both players' 3D pose over a time window from the two cameras.

Runs YOLO11-pose on each camera (cropped to our court), keeps the one player per
court half, triangulates the COCO-17 keypoints, and saves 3D skeletons + a
verification figure (skeleton snapshots, limb-length stability, court positions).

Usage:
    python scripts/track_pose.py --session config/session.yaml \
        --start 404 --end 406 --out data/cache/pose_404
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttlr.io import VideoReader                        # noqa: E402
from shuttlr.session import Session                        # noqa: E402
from shuttlr.calib.camera import CameraCalib               # noqa: E402
from shuttlr.calib import load_court                       # noqa: E402
from shuttlr.calib.region import court_image_bbox          # noqa: E402
from shuttlr.pose import PoseDetector, assign_players, triangulate_pose, SKELETON  # noqa: E402
from shuttlr.pose.pose3d import limb_lengths               # noqa: E402


def detect_window(reader, t0, t1, det, crop, calib, court, step=1):
    """Return {frame_index: (time, PlayerAssignment)} over a window."""
    out = {}
    for i, (t, f) in enumerate(reader.iter_window(t0, t1)):
        if i % step:
            continue
        persons = det.detect(f, crop=crop)
        out[reader.time_to_index(t)] = (t, assign_players(persons, calib, court))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=str(ROOT / "config" / "session.yaml"))
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--model", default="yolo11m-pose.pt")
    ap.add_argument("--step", type=int, default=2, help="process every Nth cam-A frame")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sess = Session.load(args.session)
    sync = sess.sync_model()
    court = load_court()
    ca = CameraCalib.load(sess.cam_a.calib)
    cb = CameraCalib.load(sess.cam_b.calib)
    crop_a = court_image_bbox(ca, court)
    crop_b = court_image_bbox(cb, court)

    det = PoseDetector(args.model)
    ra = VideoReader(sess.cam_a.path)
    print("pose cam-A...")
    A = detect_window(ra, args.start, args.end, det, crop_a, ca, court, args.step)
    ra.close()
    rb = VideoReader(sess.cam_b.path)
    print("pose cam-B...")
    B = detect_window(rb, sync.a_time_to_b_time(args.start) - 0.1,
                      sync.a_time_to_b_time(args.end) + 0.1, det, crop_b, cb, court, 1)
    rb.close()
    print(f"  cam-A frames {len(A)}, cam-B frames {len(B)}")

    b_keys = np.array(sorted(B.keys()))
    times, poses = [], {"north": [], "south": []}
    grounds = {"north": [], "south": []}
    for ia in sorted(A.keys()):
        t, asg_a = A[ia]
        ib = int(round(sync.b_frac_index_for_a_frame(ia)))
        if len(b_keys) == 0:
            continue
        nearest = int(b_keys[np.argmin(np.abs(b_keys - ib))])
        if abs(nearest - ib) > 2:
            continue
        _, asg_b = B[nearest]
        times.append(t)
        for half in ("north", "south"):
            pa, pb = getattr(asg_a, half), getattr(asg_b, half)
            if pa is not None and pb is not None:
                poses[half].append(triangulate_pose(pa, pb, ca, cb))
            else:
                poses[half].append(np.full((17, 3), np.nan))
            g = getattr(asg_a, f"{half}_ground")
            grounds[half].append(g if g is not None else np.full(3, np.nan))

    times = np.array(times)
    P = {h: np.array(v) for h, v in poses.items()}          # (T,17,3)
    G = {h: np.array(v) for h, v in grounds.items()}
    for h in ("north", "south"):
        got = np.mean(~np.isnan(P[h][:, :, 0]), axis=0)
        print(f"  {h}: frames with any 3D kp = "
              f"{np.mean(np.any(~np.isnan(P[h][:,:,0]),axis=1))*100:.0f}%, "
              f"mean kp coverage {got.mean()*100:.0f}%")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".npz"), t=times,
             north=P["north"], south=P["south"],
             north_ground=G["north"], south_ground=G["south"])

    # ---- verification figure ----
    fig = plt.figure(figsize=(15, 5))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    for a, b in court.line_segments():
        pa, pb = court.point(a), court.point(b)
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]], color="0.7", lw=1)
    mid = len(times) // 2
    for h, col in (("north", "tab:blue"), ("south", "tab:red")):
        k = P[h][mid]
        for a, b in SKELETON:
            if not (np.isnan(k[a]).any() or np.isnan(k[b]).any()):
                ax.plot([k[a, 0], k[b, 0]], [k[a, 1], k[b, 1]], [k[a, 2], k[b, 2]], color=col, lw=2)
        ax.scatter(k[:, 0], k[:, 1], k[:, 2], color=col, s=8)
    ax.set_title(f"3D skeletons @ t={times[mid]:.2f}s"); ax.set_zlim(0, 2.5)
    ax.set_box_aspect((6, 13, 4))

    ax2 = fig.add_subplot(1, 3, 2)
    for h, col in (("north", "tab:blue"), ("south", "tab:red")):
        g = G[h]
        ax2.plot(g[:, 0], g[:, 1], ".-", color=col, ms=3, lw=.7, label=h)
    for a, b in court.line_segments():
        pa, pb = court.point(a), court.point(b)
        if pa[2] == 0 and pb[2] == 0:
            ax2.plot([pa[0], pb[0]], [pa[1], pb[1]], color="0.8", lw=1, zorder=0)
    ax2.set_aspect("equal"); ax2.legend(fontsize=8); ax2.set_title("court positions (top-down)")

    ax3 = fig.add_subplot(1, 3, 3)
    for h, col in (("north", "tab:blue"), ("south", "tab:red")):
        lens = []
        for k in P[h]:
            d = limb_lengths(k)
            lens.append(d.get("5-7", np.nan))     # left upper arm
        ax3.plot(times, lens, ".", color=col, ms=3, label=f"{h} upper arm")
    ax3.set_title("limb length stability (should be flat)")
    ax3.set_xlabel("time (s)"); ax3.set_ylabel("length (m)"); ax3.set_ylim(0, .6); ax3.legend(fontsize=8)

    fig.tight_layout(); fig.savefig(out.with_suffix(".png"), dpi=110)
    print(f"wrote {out.with_suffix('.npz')} and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
