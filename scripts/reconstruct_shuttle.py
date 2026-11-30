"""Reconstruct the 3D shuttle track for a time window from both cameras.

Runs TrackNetV3 on each camera (cropped to the court), fuses the two 2D tracks into
a metric 3D trajectory via the calibration + sync, optionally fits the drag-physics
model to the arc, and renders 3D / top / side views.

Usage:
    python scripts/reconstruct_shuttle.py --session config/session.yaml \
        --start 400 --end 405 --out data/cache/shuttle3d_400 [--fit]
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

from shuttlr.io import VideoReader                       # noqa: E402
from shuttlr.session import Session                       # noqa: E402
from shuttlr.calib.camera import CameraCalib              # noqa: E402
from shuttlr.calib import load_court                      # noqa: E402
from shuttlr.calib.region import court_image_bbox         # noqa: E402
from shuttlr.shuttle import ShuttleTracker                # noqa: E402
from shuttlr.shuttle.fuse3d import (                     # noqa: E402
    fuse_candidates, fuse_linked, merge_tracks,
)
from shuttlr.shuttle.link import link_candidates          # noqa: E402
from shuttlr.shuttle.tracknet import WIDTH, HEIGHT         # noqa: E402


def pad_cands(cands, k=3):
    """Ragged candidate lists -> (N,k,3) array with NaN padding, for caching."""
    a = np.full((len(cands), k, 3), np.nan)
    for i, cs in enumerate(cands):
        for j, c in enumerate(cs[:k]):
            a[i, j] = c
    return a


def stream_candidates(reader, t0, t1, tracker, crop, k=3, stride=None):
    """Decode a window once, preprocessing each frame to the tiny model input so
    4K frames aren't held in RAM, then run candidate detection. Returns
    (candidates, times, i0)."""
    x0, y0, x1, y1 = crop
    sx, sy = (x1 - x0) / WIDTH, (y1 - y0) / HEIGHT
    chw, times, i0 = [], [], None
    for t, f in reader.iter_window(t0, t1):
        if i0 is None:
            i0 = reader.time_to_index(t)
        times.append(t)
        chw.append(tracker.preprocess(f, crop))
    bg = np.median(np.stack(chw[:: max(1, len(chw) // 200 or 1)], 0), axis=0).astype(np.float32)
    cands = tracker.candidates_from_chw(chw, bg, x0, y0, sx, sy, k=k, stride=stride)
    return cands, np.array(times), i0


def draw_court(ax, court, plane_only=False):
    for a, b in court.line_segments():
        pa, pb = court.point(a), court.point(b)
        if plane_only and (pa[2] != 0 or pb[2] != 0):
            continue
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], *([] if plane_only else [[pa[2], pb[2]]]),
                color="0.6", lw=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=str(ROOT / "config" / "session.yaml"))
    ap.add_argument("--start", type=float, required=True, help="cam-A window start (s)")
    ap.add_argument("--end", type=float, required=True, help="cam-A window end (s)")
    ap.add_argument("--ckpt", default=str(ROOT / "models" / "ckpts" / "TrackNet_best.pt"))
    ap.add_argument("--out", required=True)
    # Measured on the reference rally: stride=4 (2x compute) gave no coverage gain
    # (64% vs 65% in-play) and slightly worse fits, because the frames we miss are
    # genuine occlusions, not detection failures. Left tunable, defaulted to
    # non-overlapping windows.
    ap.add_argument("--stride", type=int, default=8,
                    help="temporal-ensemble stride (<8 overlaps windows; costs more, no measured gain)")
    ap.add_argument("--fit", action="store_true", help="fit drag physics + classify shots")
    ap.add_argument("--serve-start", action="store_true",
                    help="the window starts at a serve (label shot 0 as serve)")
    args = ap.parse_args()

    sess = Session.load(args.session)
    sync = sess.sync_model()
    court = load_court()
    calib_a = CameraCalib.load(sess.cam_a.calib)
    calib_b = CameraCalib.load(sess.cam_b.calib)
    crop_a = court_image_bbox(calib_a, court)
    crop_b = court_image_bbox(calib_b, court)

    tracker = ShuttleTracker(args.ckpt)
    ra = VideoReader(sess.cam_a.path)
    print("tracking cam-A...")
    ca, ta, ia0 = stream_candidates(ra, args.start, args.end, tracker, crop_a,
                                    stride=args.stride)
    ra.close()
    # cam-B window covering the same real time span, with margin for interpolation
    tb0 = sync.a_time_to_b_time(args.start) - 0.2
    tb1 = sync.a_time_to_b_time(args.end) + 0.2
    rb = VideoReader(sess.cam_b.path)
    print("tracking cam-B...")
    cb, tb, ib0 = stream_candidates(rb, tb0, tb1, tracker, crop_b, stride=args.stride)
    rb.close()
    print(f"cam-A {len(ca)} frames from idx {ia0}; cam-B {len(cb)} frames from idx {ib0}")
    print(f"  cam-A frames with candidates {sum(1 for c in ca if c)}/{len(ca)}, "
          f"cam-B {sum(1 for c in cb if c)}/{len(cb)}")

    # link each camera into one coherent track, fuse those, then fill any remaining
    # gaps with the per-frame geometric matcher
    la = link_candidates(ca)
    lb = link_candidates(cb)
    print(f"  linked: cam-A {np.sum(~np.isnan(la[:,0]))}/{len(la)}, "
          f"cam-B {np.sum(~np.isnan(lb[:,0]))}/{len(lb)}")
    t_link = fuse_linked(la, ta, ia0, lb, ib0, calib_a, calib_b, sync)
    t_cand = fuse_candidates(ca, ta, ia0, cb, ib0, calib_a, calib_b, sync)
    track = merge_tracks(t_link, t_cand)
    v = track.valid
    print(f"3D points: {v.sum()}/{len(v)} ({100*v.mean():.0f}%)  "
          f"[linked {np.sum(t_link.valid)}, +matcher {v.sum()-np.sum(t_link.valid)}]  "
          f"(reproj mean={np.nanmean(track.reproj):.1f}px)")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".npz"), t=track.t, X=track.X, conf=track.conf,
             reproj=track.reproj, xy_a=track.xy_a, xy_b=track.xy_b,
             cand_a=pad_cands(ca), cand_b=pad_cands(cb), ia0=ia0, ib0=ib0)

    rally = None
    classified = None
    if args.fit and v.sum() >= 6:
        from shuttlr.trajectory import analyze_rally
        from shuttlr.analysis import classify_rally
        rally = analyze_rally(track.t, track.X)
        classified = classify_rally(rally, court, mark_serve=args.serve_start)
        print(f"\nrally: {len(rally.shots)} shots, hits at "
              f"{[round(h - args.start, 2) for h in rally.hit_times]}s (rel):")
        print(f"  {'#':>2} {'type':>6} {'t0-t1(rel)':>12} {'dir':>4} {'speed':>7} "
              f"{'apex':>6} {'land(x,y)':>14} {'call':>4} {'fit':>4}")
        for i, c in enumerate(classified):
            s = c.shot
            ld = (f"({s.landing[1][0]:+.2f},{s.landing[1][1]:+.2f})"
                  if s.landing else "   -")
            print(f"  {i:>2} {c.shot_type:>6} {s.t0-args.start:5.2f}-{s.t1-args.start:5.2f} "
                  f"{s.direction:>4} {s.launch_speed:5.1f}m/s {s.apex_height:5.2f}m "
                  f"{ld:>14} {c.call:>4} {'OK' if s.reliable else 'low':>4}")

    # ---- render ----
    X = track.X[v]; tv = track.t[v]
    fig = plt.figure(figsize=(16, 5))
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    draw_court(ax1, court)
    p = ax1.scatter(X[:, 0], X[:, 1], X[:, 2], c=tv, cmap="viridis", s=12)
    ax1.set_title("3D shuttle track"); ax1.set_xlabel("x"); ax1.set_ylabel("y")
    ax1.set_zlim(0, 6); ax1.set_box_aspect((6, 13, 6))

    ax2 = fig.add_subplot(1, 3, 2)
    draw_court(ax2, court, plane_only=True)
    ax2.scatter(X[:, 0], X[:, 1], c=tv, cmap="viridis", s=12)
    ax2.set_title("top-down (x,y)"); ax2.set_aspect("equal"); ax2.set_xlabel("x"); ax2.set_ylabel("y")

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.scatter(X[:, 1], X[:, 2], c=tv, cmap="viridis", s=12)
    ax3.axhline(0, color="0.6", lw=1)
    ax3.set_title("side (y,z height)"); ax3.set_xlabel("y (court length)"); ax3.set_ylabel("z height")
    ax3.set_ylim(0, 6)

    if classified is not None:
        for i, c in enumerate(classified):
            s = c.shot
            if s.flight is None:
                continue
            tt = np.linspace(s.flight.t0, s.t1, 120)
            C = s.flight.integrate(tt)
            style = "-" if s.reliable else "--"
            col = "r" if s.reliable else "0.5"
            ax1.plot(C[:, 0], C[:, 1], C[:, 2], style, color=col, lw=1)
            ax2.plot(C[:, 0], C[:, 1], style, color=col, lw=1)
            ax3.plot(C[:, 1], C[:, 2], style, color=col, lw=1)
            ai = np.argmax(C[:, 2])
            lbl = f"{i}:{c.shot_type}" + (f"({c.call})" if c.call == "out" else "")
            ax3.text(C[ai, 1], C[ai, 2] + 0.12, lbl, color=col, fontsize=8, ha="center")

    fig.colorbar(p, ax=ax1, shrink=0.5, label="time (s)")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=110)
    print(f"wrote {out.with_suffix('.npz')} and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
