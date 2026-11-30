"""Shuttlecock flight model with aerodynamic drag.

A shuttlecock is NOT a projectile in vacuum: it has a very high drag-to-mass ratio,
so its path curves sharply and approaches a near-vertical asymptote. We model it as
a point mass under gravity plus quadratic drag opposing the velocity vector:

    dv/dt = -g*z_hat - k * |v| * v

`k = ½ ρ C_d A / m` (1/metre) is the single drag parameter; the terminal speed is
`v_t = sqrt(g / k)`. Crucially `k` is **fit per shot** (each rally segment gets the
value that best matches its observed path) rather than fixed — a smash, a high clear
and a net drop present different effective drag. A physical prior (v_t ~ 6.8 m/s,
k ~ 0.21) only seeds and loosely bounds the optimizer.

Fitting recovers initial position, initial velocity and k from the observed 3D
points of one flight segment, which then supports:
  * interpolation across occlusion gaps (evaluate the model at any time),
  * extrapolation to the landing point (integrate until it crosses the floor),
    even when the real landing is off-screen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

GRAVITY = 9.81
K_PRIOR = GRAVITY / (6.8 ** 2)     # ~0.212 /m, terminal speed ~6.8 m/s


def _deriv(t, s, k):
    v = s[3:]
    speed = np.linalg.norm(v)
    a = -k * speed * v
    a[2] -= GRAVITY
    return np.concatenate([v, a])


@dataclass
class ShuttleFlight:
    """A fitted shuttle flight segment (single contact-to-contact arc)."""
    p0: np.ndarray        # (3,) position at t0 (metres)
    v0: np.ndarray        # (3,) velocity at t0 (m/s)
    k: float              # drag parameter (1/m)
    t0: float             # start time (seconds, cam-A clock)

    @property
    def terminal_speed(self) -> float:
        return float(np.sqrt(GRAVITY / self.k)) if self.k > 0 else float("inf")

    def integrate(self, times: np.ndarray) -> np.ndarray:
        """Positions (len(times) x 3) at the given absolute times."""
        times = np.atleast_1d(np.asarray(times, float))
        order = np.argsort(times)
        ts = times[order]
        s0 = np.concatenate([self.p0, self.v0])
        # integrate from t0 across the (sorted) requested span, both directions
        t_lo = min(self.t0, ts[0])
        t_hi = max(self.t0, ts[-1])
        # solve forward from t0 to t_hi and backward to t_lo, then sample
        sol = solve_ivp(_deriv, (self.t0, t_hi), s0, args=(self.k,),
                        t_eval=None, dense_output=True, rtol=1e-7, atol=1e-9)
        dense_fwd = sol.sol
        if t_lo < self.t0:
            solb = solve_ivp(_deriv, (self.t0, t_lo), s0, args=(self.k,),
                             dense_output=True, rtol=1e-7, atol=1e-9)
            dense_bwd = solb.sol
        else:
            dense_bwd = None
        out = np.empty((len(ts), 3))
        for i, t in enumerate(ts):
            s = dense_fwd(t) if t >= self.t0 or dense_bwd is None else dense_bwd(t)
            out[i] = s[:3]
        inv = np.empty_like(out)
        inv[order] = out
        return inv

    def position(self, t: float) -> np.ndarray:
        return self.integrate(np.array([t]))[0]

    def landing(self, z: float = 0.0, t_max: float = 6.0, dt: float = 1e-3
                ) -> tuple[float, np.ndarray] | None:
        """Integrate forward until the path descends through plane Z=z.

        Returns (t_land, xyz) or None if it doesn't land within `t_max` seconds.
        """
        s0 = np.concatenate([self.p0, self.v0])

        def event_floor(t, s, k):
            return s[2] - z
        event_floor.terminal = True
        event_floor.direction = -1     # only when descending
        sol = solve_ivp(_deriv, (self.t0, self.t0 + t_max), s0, args=(self.k,),
                        events=event_floor, rtol=1e-7, atol=1e-9, max_step=dt * 50)
        if sol.t_events[0].size == 0:
            return None
        t_land = float(sol.t_events[0][0])
        xyz = sol.y_events[0][0][:3]
        return t_land, xyz


def fit_flight(
    times: np.ndarray,
    points: np.ndarray,
    k_init: float = K_PRIOR,
    fit_k: bool = True,
    weights: np.ndarray | None = None,
    robust_m: float | None = 0.15,
) -> tuple[ShuttleFlight, float]:
    """Fit a ShuttleFlight to observed (times, 3D points) of one segment.

    `robust_m`: soft-L1 loss scale in metres so a few outlier 3D points (bad
    triangulations) don't distort the arc. None -> plain least squares.

    Returns (flight, rms_metres). Requires >=4 points spanning a little time.
    """
    times = np.asarray(times, float).ravel()
    points = np.asarray(points, float).reshape(-1, 3)
    if len(times) < 4:
        raise ValueError(f"need >=4 points to fit a flight, got {len(times)}")
    t0 = float(times[0])
    if weights is None:
        weights = np.ones(len(times))
    w = np.repeat(weights, 3)

    # initial guess: p0 = first point; v0 from first finite difference
    p0 = points[0].copy()
    dt = times[1] - times[0]
    v0 = (points[1] - points[0]) / dt if dt > 0 else np.zeros(3)

    def unpack(params):
        p0 = params[0:3]
        v0 = params[3:6]
        k = params[6] if fit_k else k_init
        return p0, v0, k

    def residual(params):
        p0, v0, k = unpack(params)
        k = max(k, 1e-4)
        flight = ShuttleFlight(p0=p0, v0=v0, k=k, t0=t0)
        model = flight.integrate(times)
        return ((model - points).ravel()) * w

    x0 = np.concatenate([p0, v0, [k_init]]) if fit_k else np.concatenate([p0, v0])
    lo = np.concatenate([[-np.inf] * 6, [0.03]]) if fit_k else np.array([-np.inf] * 6)
    hi = np.concatenate([[np.inf] * 6, [1.5]]) if fit_k else np.array([np.inf] * 6)
    kw = dict(bounds=(lo, hi), method="trf", max_nfev=300)
    if robust_m is not None:
        kw.update(loss="soft_l1", f_scale=robust_m)
    sol = least_squares(residual, x0, **kw)

    p0, v0, k = unpack(sol.x)
    flight = ShuttleFlight(p0=np.asarray(p0), v0=np.asarray(v0),
                           k=float(max(k, 1e-4)), t0=t0)
    model = flight.integrate(times)
    rms = float(np.sqrt(np.mean(np.sum((model - points) ** 2, axis=1))))
    return flight, rms
