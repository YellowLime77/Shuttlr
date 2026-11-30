"""Split a 3D shuttle track into per-shot flight segments (hit detection).

In singles the two players stand at opposite ends, so every racket contact reverses
the shuttle's travel along the court-length axis (Y): it flies away from one player,
gets hit, flies back. The **local extrema of Y(t) are therefore the hits**, and the
span between consecutive hits is one shot's flight. (The apex of a high clear is a Z
extremum, not a Y one, so it is correctly not treated as a hit.)

Each segment is fit with the drag-physics model to yield smooth speed/apex/landing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .physics import ShuttleFlight, fit_flight


@dataclass
class Shot:
    i0: int; i1: int              # index range (into the valid-point arrays)
    t0: float; t1: float
    flight: ShuttleFlight | None
    rms: float
    launch_speed: float           # m/s at segment start
    apex_height: float            # max Z on the fitted arc (m)
    direction: str                # "+Y" or "-Y" (which way down court)
    landing: tuple[float, np.ndarray] | None   # (t, xyz) integrating to floor
    n_pts: int = 0                # points supporting the fit
    reliable: bool = False        # low RMS and enough points


@dataclass
class RallyAnalysis:
    hit_times: list[float]
    shots: list[Shot]


def clean_track(
    t: np.ndarray, X: np.ndarray,
    max_speed: float = 60.0, dev_tol: float = 0.4,
) -> np.ndarray:
    """Return a copy of X with kinematically implausible points set to NaN.

    A point is an outlier if it sits far (`dev_tol` m) off the straight line
    between its temporal neighbours *and* implies an unrealistic speed. Removes
    the isolated bad triangulations that would otherwise wreck a segment fit.
    """
    X = X.copy()
    for _ in range(2):
        valid = np.where(~np.isnan(X[:, 0]))[0]
        if len(valid) < 3:
            break
        drop = []
        for a, b, c in zip(valid[:-2], valid[1:-1], valid[2:]):
            dt = t[c] - t[a]
            if dt <= 0:
                continue
            w = (t[b] - t[a]) / dt
            expect = X[a] * (1 - w) + X[c] * w
            dev = np.linalg.norm(X[b] - expect)
            speed = np.linalg.norm(X[b] - X[a]) / max(t[b] - t[a], 1e-3)
            if dev > dev_tol and speed > max_speed:
                drop.append(b)
        if not drop:
            break
        X[drop] = np.nan
    return X


def detect_hits(
    t: np.ndarray, X: np.ndarray,
    grid_hz: float = 120.0,
    smooth_s: float = 0.05,
    min_gap_s: float = 0.15,
    min_travel_m: float = 0.6,
) -> tuple[list[float], np.ndarray, np.ndarray]:
    """Find hit times from Y-reversals. Returns (hit_times, grid_t, grid_y)."""
    valid = ~np.isnan(X[:, 0])
    tv, yv = t[valid], X[valid, 1]
    if len(tv) < 4:
        return [], tv, yv

    gt = np.arange(tv[0], tv[-1], 1.0 / grid_hz)
    gy = np.interp(gt, tv, yv)
    # smooth
    win = max(1, int(smooth_s * grid_hz))
    if win > 1:
        k = np.ones(win) / win
        gy = np.convolve(gy, k, mode="same")

    dist = int(min_gap_s * grid_hz)
    prom = min_travel_m / 2
    hi_pk, hi_p = find_peaks(gy, distance=dist, prominence=prom)
    lo_pk, lo_p = find_peaks(-gy, distance=dist, prominence=prom)
    # combine both peak families, then enforce the min gap ACROSS them (a high and
    # a low peak can otherwise land a few ms apart -> spurious double hit)
    peaks = list(zip(hi_pk, hi_p["prominences"])) + list(zip(lo_pk, lo_p["prominences"]))
    peaks.sort()
    kept: list[int] = []
    for pk, prm in peaks:
        if kept and pk - kept[-1] < dist:
            # keep the more prominent of the two
            prev_prm = dict(peaks).get(kept[-1], 0)
            if prm > prev_prm:
                kept[-1] = pk
        else:
            kept.append(pk)
    return [float(gt[i]) for i in kept], gt, gy


def _make_shot(tv: np.ndarray, Xv: np.ndarray, a: int, b: int, min_seg_pts: int) -> Shot:
    """Fit one segment [a,b) of the valid-point arrays into a Shot."""
    seg_t, seg_X = tv[a:b], Xv[a:b]
    try:
        flight, rms = fit_flight(seg_t, seg_X)
    except Exception:
        flight, rms = None, float("nan")
    if flight is not None:
        speed = float(np.linalg.norm(flight.v0))
        tt = np.linspace(flight.t0, seg_t[-1], 50)
        apex = float(flight.integrate(tt)[:, 2].max())
        direction = "+Y" if flight.v0[1] >= 0 else "-Y"
        landing = flight.landing()
    else:
        speed = apex = float("nan"); direction = "?"; landing = None
    reliable = (flight is not None and np.isfinite(rms) and rms < 0.15
                and (b - a) >= min_seg_pts)
    return Shot(a, b, float(seg_t[0]), float(seg_t[-1]), flight, rms,
                speed, apex, direction, landing, n_pts=b - a, reliable=reliable)


def _merge_same_direction(tv, Xv, shots: list[Shot], min_seg_pts: int) -> list[Shot]:
    """Merge adjacent segments that travel the same way down the court.

    In singles the players stand at opposite ends, so consecutive shots MUST
    alternate direction. Two neighbouring segments both flying +Y therefore can't
    be two shots - the hit detector over-split one flight (which happens in fast
    exchanges where 3D points are sparse). Merging and refitting repairs it.
    """
    refused: set[tuple[int, int]] = set()
    changed = True
    while changed and len(shots) > 1:
        changed = False
        for i in range(len(shots) - 1):
            d0, d1 = shots[i].direction, shots[i + 1].direction
            if d0 != d1 or d0 not in ("+Y", "-Y"):
                continue
            key = (shots[i].i0, shots[i + 1].i1)
            if key in refused:
                continue
            merged = _make_shot(tv, Xv, key[0], key[1], min_seg_pts)
            # only accept the repair if the combined flight is actually plausible;
            # otherwise keep both and let the alternation check flag the rally
            if _is_physical(merged):
                shots = shots[:i] + [merged] + shots[i + 2:]
                changed = True
                break
            refused.add(key)
    return shots


def analyze_rally(
    t: np.ndarray, X: np.ndarray,
    min_seg_pts: int = 5,
    clean: bool = True,
    enforce_alternation: bool = True,
) -> RallyAnalysis:
    """Segment the track at hits and fit each shot's flight."""
    if clean:
        X = clean_track(t, X)
    hit_times, _, _ = detect_hits(t, X)
    valid = ~np.isnan(X[:, 0])
    tv, Xv = t[valid], X[valid]

    # boundaries in valid-index space: start, each hit, end
    bounds = [0]
    for ht in hit_times:
        bounds.append(int(np.searchsorted(tv, ht)))
    bounds.append(len(tv))
    bounds = sorted(set(b for b in bounds if 0 <= b <= len(tv)))

    shots: list[Shot] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < min_seg_pts:
            continue
        s = _make_shot(tv, Xv, a, b, min_seg_pts)
        if _is_physical(s):
            shots.append(s)

    if enforce_alternation:
        shots = _merge_same_direction(tv, Xv, shots, min_seg_pts)
    return RallyAnalysis(hit_times=hit_times, shots=shots)


# fastest recorded smash is ~137 m/s; anything beyond this is a diverged fit on a
# garbage segment (sparse points between rallies), not a shot.
MAX_LAUNCH_SPEED = 120.0
MAX_SEG_RMS = 1.0


def _is_physical(s: Shot) -> bool:
    """Reject segments whose fit is not a plausible shuttle flight at all."""
    if s.flight is None or s.direction == "?":
        return False
    if not np.isfinite(s.launch_speed) or s.launch_speed > MAX_LAUNCH_SPEED:
        return False
    if not np.isfinite(s.rms) or s.rms > MAX_SEG_RMS:
        return False
    if not np.isfinite(s.apex_height) or s.apex_height > 15.0:
        return False
    return True
