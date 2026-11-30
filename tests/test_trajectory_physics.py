"""Validate the shuttle drag model: fit recovers a known arc, interpolates a gap,
and predicts the landing point."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttlr.trajectory.physics import ShuttleFlight, fit_flight, GRAVITY


def main():
    rng = np.random.default_rng(0)

    # ground-truth: a clear from the back court, k for terminal ~6.5 m/s
    k_true = GRAVITY / (6.5 ** 2)
    truth = ShuttleFlight(p0=np.array([0.0, -5.0, 2.5]),
                          v0=np.array([0.2, 12.0, 7.0]), k=k_true, t0=0.0)

    # sample 0..1.0s at 60 fps, drop a middle chunk (occlusion), add 1cm noise
    t_full = np.arange(0, 1.0, 1 / 60)
    X_full = truth.integrate(t_full)
    keep = (t_full < 0.4) | (t_full > 0.65)          # gap in [0.4, 0.65]
    t_obs = t_full[keep]
    X_obs = X_full[keep] + rng.normal(0, 0.01, (keep.sum(), 3))

    flight, rms = fit_flight(t_obs, X_obs)
    print(f"fit rms={rms*1000:.1f}mm  k={flight.k:.4f} (true {k_true:.4f})  "
          f"v_t={flight.terminal_speed:.2f} (true 6.50)")
    print(f"  p0 est={np.round(flight.p0,3)} (true {truth.p0})")
    print(f"  v0 est={np.round(flight.v0,3)} (true {truth.v0})")

    # interpolation across the gap
    t_gap = t_full[(t_full >= 0.4) & (t_full <= 0.65)]
    interp_err = np.linalg.norm(flight.integrate(t_gap) - truth.integrate(t_gap), axis=1)
    print(f"  gap interpolation error: mean={interp_err.mean()*1000:.1f}mm "
          f"max={interp_err.max()*1000:.1f}mm")

    # landing extrapolation (truth vs fit), floor z=0
    tl_true, xyz_true = truth.landing()
    tl_fit, xyz_fit = flight.landing()
    land_err = np.linalg.norm(xyz_true[:2] - xyz_fit[:2])
    print(f"  landing truth=({xyz_true[0]:.2f},{xyz_true[1]:.2f}) @ {tl_true:.3f}s")
    print(f"  landing fit  =({xyz_fit[0]:.2f},{xyz_fit[1]:.2f}) @ {tl_fit:.3f}s  "
          f"err={land_err*1000:.0f}mm")

    ok = rms < 0.03 and interp_err.max() < 0.05 and land_err < 0.10
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
