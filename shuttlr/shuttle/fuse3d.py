"""Fuse two per-camera 2D shuttle tracks into a metric 3D track.

For each cam-A frame with a detection, find the simultaneous cam-B position (via the
affine sync model, linearly interpolated between B's bracketing frames for sub-frame
accuracy on a fast shuttle) and triangulate. Two gates reject bad correspondences:
  * a reprojection gate - if the two rays don't meet (the cameras detected different
    objects, e.g. another court's shuttle), the 3D point reprojects poorly -> drop it;
  * a court-volume gate - keep only points within a generous box around the court.

Returns a time-indexed 3D track with NaN gaps where the shuttle was seen in <2 views;
those gaps are later filled by the physics fit (Stage 5).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..calib.camera import CameraCalib
from ..calib.triangulate import triangulate_points, reprojection_error
from ..sync.model import SyncModel


@dataclass
class Track3D:
    t: np.ndarray          # (N,) cam-A time (s)
    X: np.ndarray          # (N,3) world metres, NaN where unavailable
    conf: np.ndarray       # (N,) min per-view confidence
    reproj: np.ndarray     # (N,) reprojection error px, NaN where unavailable
    xy_a: np.ndarray       # (N,2) cam-A pixel (NaN if not seen)
    xy_b: np.ndarray       # (N,2) cam-B pixel used (NaN if not seen)

    @property
    def valid(self) -> np.ndarray:
        return ~np.isnan(self.X[:, 0])


def _dense_from_dets(dets, n):
    """Detections list -> dense (x,y,vis,conf) arrays indexed by window frame."""
    x = np.full(n, np.nan); y = np.full(n, np.nan)
    vis = np.zeros(n, bool); conf = np.zeros(n)
    for d in dets:
        if 0 <= d.frame < n:
            conf[d.frame] = d.confidence
            if d.visible:
                x[d.frame], y[d.frame], vis[d.frame] = d.x, d.y, True
    return x, y, vis, conf


def fuse_tracks(
    dets_a, times_a: np.ndarray, ia0: int,
    dets_b, ib0: int, n_b_window: int,
    calib_a: CameraCalib, calib_b: CameraCalib, sync: SyncModel,
    reproj_gate: float = 25.0,
    court_bounds=(-4.5, 4.5, -8.0, 8.0, -0.3, 9.0),
) -> Track3D:
    """Fuse per-window detections (A indexed from frame ia0, B from ib0)."""
    na = len(times_a)
    xa, ya, visa, ca = _dense_from_dets(dets_a, na)
    xb, yb, visb, cb = _dense_from_dets(dets_b, n_b_window)

    X = np.full((na, 3), np.nan)
    conf = np.zeros(na)
    reproj = np.full(na, np.nan)
    xy_a = np.full((na, 2), np.nan)
    xy_b = np.full((na, 2), np.nan)

    xmin, xmax, ymin, ymax, zmin, zmax = court_bounds
    pa_list, pb_list, idx_list = [], [], []
    for i in range(na):
        if not visa[i]:
            continue
        xy_a[i] = (xa[i], ya[i])
        ia = ia0 + i
        fracB = sync.b_frac_index_for_a_frame(ia) - ib0     # window-local B index
        lo = int(np.floor(fracB)); hi = lo + 1; alpha = fracB - lo
        if 0 <= lo and hi < n_b_window and visb[lo] and visb[hi]:
            bx = (1 - alpha) * xb[lo] + alpha * xb[hi]
            by = (1 - alpha) * yb[lo] + alpha * yb[hi]
            bc = min(cb[lo], cb[hi])
        elif 0 <= lo < n_b_window and visb[lo] and alpha < 0.5:
            bx, by, bc = xb[lo], yb[lo], cb[lo]
        elif 0 <= hi < n_b_window and visb[hi]:
            bx, by, bc = xb[hi], yb[hi], cb[hi]
        else:
            continue
        xy_b[i] = (bx, by)
        pa_list.append((xa[i], ya[i])); pb_list.append((bx, by))
        idx_list.append((i, min(ca[i], bc)))

    if idx_list:
        pa = np.array(pa_list); pb = np.array(pb_list)
        Xs = triangulate_points(calib_a, calib_b, pa, pb)
        errs = reprojection_error(calib_a, calib_b, pa, pb, Xs)
        for (i, c), x3, e in zip(idx_list, Xs, errs):
            in_box = (xmin <= x3[0] <= xmax and ymin <= x3[1] <= ymax and zmin <= x3[2] <= zmax)
            if e <= reproj_gate and in_box:
                X[i] = x3; conf[i] = c; reproj[i] = e

    return Track3D(t=times_a, X=X, conf=conf, reproj=reproj, xy_a=xy_a, xy_b=xy_b)


def _in_box(x3, b):
    return (b[0] <= x3[0] <= b[1] and b[2] <= x3[1] <= b[3] and b[4] <= x3[2] <= b[5])


def fuse_linked(
    link_a: np.ndarray, times_a: np.ndarray, ia0: int,
    link_b: np.ndarray, ib0: int,
    calib_a: CameraCalib, calib_b: CameraCalib, sync: SyncModel,
    reproj_gate: float = 8.0,
    court_bounds=(-4.5, 4.5, -8.0, 8.0, -0.3, 9.0),
) -> Track3D:
    """Fuse two *linked* single-object 2D tracks (from shuttle.link).

    Because each track now follows one object, interpolating cam-B between its
    bracketing frames is meaningful, which recovers the sub-frame accuracy a fast
    shuttle needs — with independent per-frame candidates the two bracketing blobs
    might have been different objects entirely.
    """
    na = len(times_a)
    n_b = len(link_b)
    X = np.full((na, 3), np.nan)
    conf = np.zeros(na)
    reproj = np.full(na, np.nan)
    xy_a = np.full((na, 2), np.nan)
    xy_b = np.full((na, 2), np.nan)

    pa_list, pb_list, idx = [], [], []
    for i in range(na):
        if np.isnan(link_a[i, 0]):
            continue
        xy_a[i] = link_a[i, :2]
        f = sync.b_frac_index_for_a_frame(ia0 + i) - ib0
        lo = int(np.floor(f)); hi = lo + 1; alpha = f - lo
        if 0 <= lo and hi < n_b and not np.isnan(link_b[lo, 0]) and not np.isnan(link_b[hi, 0]):
            b_xy = (1 - alpha) * link_b[lo, :2] + alpha * link_b[hi, :2]
            bc = min(link_b[lo, 2], link_b[hi, 2])
        elif 0 <= lo < n_b and not np.isnan(link_b[lo, 0]):
            b_xy, bc = link_b[lo, :2], link_b[lo, 2]
        elif 0 <= hi < n_b and not np.isnan(link_b[hi, 0]):
            b_xy, bc = link_b[hi, :2], link_b[hi, 2]
        else:
            continue
        pa_list.append(link_a[i, :2]); pb_list.append(b_xy)
        idx.append((i, min(link_a[i, 2], bc)))

    if idx:
        pa = np.array(pa_list); pb = np.array(pb_list)
        Xs = triangulate_points(calib_a, calib_b, pa, pb)
        errs = reprojection_error(calib_a, calib_b, pa, pb, Xs)
        for (i, c), x3, e, b in zip(idx, Xs, errs, pb):
            if e <= reproj_gate and _in_box(x3, court_bounds):
                X[i], conf[i], reproj[i], xy_b[i] = x3, c, e, b

    return Track3D(t=times_a, X=X, conf=conf, reproj=reproj, xy_a=xy_a, xy_b=xy_b)


def merge_tracks(primary: Track3D, secondary: Track3D) -> Track3D:
    """Fill gaps in `primary` with points from `secondary` (same time base)."""
    X = primary.X.copy()
    conf = primary.conf.copy()
    reproj = primary.reproj.copy()
    xy_a = primary.xy_a.copy()
    xy_b = primary.xy_b.copy()
    fill = np.isnan(X[:, 0]) & ~np.isnan(secondary.X[:, 0])
    X[fill] = secondary.X[fill]
    conf[fill] = secondary.conf[fill]
    reproj[fill] = secondary.reproj[fill]
    xy_a[fill] = secondary.xy_a[fill]
    xy_b[fill] = secondary.xy_b[fill]
    return Track3D(t=primary.t, X=X, conf=conf, reproj=reproj, xy_a=xy_a, xy_b=xy_b)


def fuse_candidates(
    cands_a: list, times_a: np.ndarray, ia0: int,
    cands_b: list, ib0: int,
    calib_a: CameraCalib, calib_b: CameraCalib, sync: SyncModel,
    reproj_gate: float = 6.0,
    court_bounds=(-4.5, 4.5, -8.0, 8.0, -0.3, 9.0),
) -> Track3D:
    """Fuse multi-candidate detections by picking, per cam-A frame, the A/B blob
    pair whose rays actually intersect (low reprojection) inside the court.

    `cands_a[i]` / `cands_b[j]` are lists of (x, y, conf). This resolves the
    multi-court ambiguity: the geometrically consistent pair is our shuttle.
    """
    na = len(times_a)
    n_b = len(cands_b)
    X = np.full((na, 3), np.nan)
    conf = np.zeros(na)
    reproj = np.full(na, np.nan)
    xy_a = np.full((na, 2), np.nan)
    xy_b = np.full((na, 2), np.nan)

    def try_pair(a_xy, b_xy):
        X3 = triangulate_points(calib_a, calib_b, [a_xy], [b_xy])[0]
        if not _in_box(X3, court_bounds):
            return None
        e = reprojection_error(calib_a, calib_b, [a_xy], [b_xy], [X3])[0]
        return (e, X3)

    for i in range(na):
        ca = cands_a[i]
        if not ca:
            continue
        fracB = sync.b_frac_index_for_a_frame(ia0 + i) - ib0
        lo = int(np.floor(fracB)); hi = lo + 1; alpha = fracB - lo
        b_lo = cands_b[lo] if 0 <= lo < n_b else []
        b_hi = cands_b[hi] if 0 <= hi < n_b else []

        best = None  # (err, X3, a_xy, b_xy, conf)
        for (ax, ay, ac) in ca:
            a_xy = (ax, ay)
            # interpolated pairs (sub-frame accurate): match each b_lo blob to its
            # nearest b_hi blob and interpolate
            for (blx, bly, blc) in b_lo:
                if b_hi:
                    bhx, bhy, bhc = min(b_hi, key=lambda c: (c[0]-blx)**2 + (c[1]-bly)**2)
                    b_xy = ((1-alpha)*blx + alpha*bhx, (1-alpha)*bly + alpha*bhy)
                    bc = min(blc, bhc)
                else:
                    b_xy, bc = (blx, bly), blc
                r = try_pair(a_xy, b_xy)
                if r and r[0] <= reproj_gate and (best is None or r[0] < best[0]):
                    best = (r[0], r[1], a_xy, b_xy, min(ac, bc))
            # fallback: nearest single B frame candidates (if no b_lo)
            if not b_lo:
                for (bx, by, bcf) in b_hi:
                    r = try_pair(a_xy, (bx, by))
                    if r and r[0] <= reproj_gate and (best is None or r[0] < best[0]):
                        best = (r[0], r[1], a_xy, (bx, by), min(ac, bcf))

        if best is not None:
            reproj[i], X[i], xy_a[i], xy_b[i], conf[i] = best[0], best[1], best[2], best[3], best[4]
        elif ca:
            xy_a[i] = ca[0][:2]

    return Track3D(t=times_a, X=X, conf=conf, reproj=reproj, xy_a=xy_a, xy_b=xy_b)
