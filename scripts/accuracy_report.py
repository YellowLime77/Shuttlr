"""Evaluate the accuracy of every pipeline stage, with pass/fail thresholds.

Each stage is checked against something independently known — regulation court
geometry, the physics of a shuttlecock, human anatomy, or the rules of singles —
so the report says how much to trust the output rather than just describing it.

Usage:
    python scripts/accuracy_report.py --session config/session.yaml \
        [--track data/cache/rally_398.npz] [--pose data/cache/pose_404.npz]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttlr.session import Session                        # noqa: E402
from shuttlr.calib import load_court                       # noqa: E402
from shuttlr.calib.camera import CameraCalib               # noqa: E402
from shuttlr.calib.triangulate import triangulate_points   # noqa: E402
from shuttlr.sync import fit_affine                        # noqa: E402
from shuttlr.trajectory import analyze_rally               # noqa: E402
from shuttlr.analysis import (                             # noqa: E402
    classify_rally, detect_rallies, decide_rally, hitter_side,
)

OK, WARN, BAD = "PASS", "WARN", "FAIL"


def verdict(value, good, warn, lower_is_better=True):
    if lower_is_better:
        return OK if value <= good else (WARN if value <= warn else BAD)
    return OK if value >= good else (WARN if value >= warn else BAD)


def line(label, value, v, detail=""):
    print(f"  [{v:4}] {label:<34} {value:<22} {detail}")


def section(t):
    print(f"\n{t}\n" + "-" * 72)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=str(ROOT / "config" / "session.yaml"))
    ap.add_argument("--track", default=None, help="3D shuttle track npz")
    ap.add_argument("--pose", default=None, help="pose npz")
    args = ap.parse_args()

    sess = Session.load(args.session)
    court = load_court()

    # ---------------- calibration ----------------
    section("CALIBRATION  (checked against regulation court geometry)")
    calibs = {}
    for tag, cam in (("cam1", sess.cam_a), ("cam2", sess.cam_b)):
        if not cam.calib or not Path(cam.calib).exists():
            line(f"{tag} calibration", "missing", BAD); continue
        c = CameraCalib.load(cam.calib); calibs[tag] = c
        line(f"{tag} reprojection RMS", f"{c.reproj_rms:.2f} px",
             verdict(c.reproj_rms, 2.0, 6.0), f"max {c.reproj_max:.1f} px")

    if len(calibs) == 2:
        pa = Path(sess.cam_a.calib).with_name(Path(sess.cam_a.calib).name.replace("calib", "points"))
        pb = Path(sess.cam_b.calib).with_name(Path(sess.cam_b.calib).name.replace("calib", "points"))
        if pa.exists() and pb.exists():
            da = json.load(open(pa))["points"]; db = json.load(open(pb))["points"]
            shared = [k for k in da if k in db]
            X = triangulate_points(calibs["cam1"], calibs["cam2"],
                                   np.array([da[k] for k in shared]),
                                   np.array([db[k] for k in shared]))
            err = np.linalg.norm(X - court.points(shared), axis=1)
            line("court landmark 3D error", f"{err.mean()*1000:.0f} mm mean",
                 verdict(err.mean(), 0.05, 0.15), f"max {err.max()*1000:.0f} mm")
            # the decisive off-plane check
            for k in ("post_L_top", "post_R_top"):
                if k in shared:
                    z = X[shared.index(k)][2]
                    line(f"{k} height (true 1.550)", f"{z:.3f} m",
                         verdict(abs(z - 1.55), 0.03, 0.08),
                         "off-plane check: validates height accuracy")

    # ---------------- sync ----------------
    section("TIME SYNC  (checked against manually matched events)")
    if sess.anchors and len(sess.anchors) >= 2:
        fit = fit_affine([tuple(a) for a in sess.anchors])
        line("anchor residual RMS", f"{fit.residual_ms:.1f} ms",
             verdict(fit.residual_ms, 16.7, 50), f"{len(sess.anchors)} anchors, max {fit.max_ms:.0f} ms")
        line("clock drift", f"{(fit.rate-1)*100:+.4f} %", OK,
             f"offset {fit.offset:+.3f}s")
        line("sub-frame accuracy", f"{fit.residual_ms/16.7:.2f} frames",
             verdict(fit.residual_ms / 16.7, 1.0, 3.0), "at ~60 fps")
    else:
        line("sync anchors", f"{len(sess.anchors)}", WARN, "need >=2 for drift")

    # ---------------- shuttle track ----------------
    if args.track and Path(args.track).exists():
        section("SHUTTLE TRACK & FLIGHT PHYSICS  (checked against shuttlecock aerodynamics)")
        d = np.load(args.track); t, X = d["t"], d["X"]
        v = ~np.isnan(X[:, 0])
        analysis = analyze_rally(t, X)
        shots = analysis.shots
        if shots:
            t0, t1 = shots[0].t0, shots[-1].t1
            inplay = (t >= t0) & (t <= t1)
            cov = v[inplay].mean() if inplay.sum() else 0
            line("in-play track coverage", f"{100*cov:.0f}%",
                 verdict(cov, 0.55, 0.35, lower_is_better=False),
                 f"{v[inplay].sum()}/{inplay.sum()} frames (gaps = occlusion)")
            line("triangulation reprojection", f"{np.nanmean(d['reproj']):.1f} px",
                 verdict(np.nanmean(d["reproj"]), 3, 8))
            rms = np.array([s.rms for s in shots if np.isfinite(s.rms)])
            line("flight fit RMS (median)", f"{np.median(rms)*1000:.0f} mm",
                 verdict(np.median(rms), 0.10, 0.20), "how well drag physics explains it")
            nrel = sum(s.reliable for s in shots)
            line("shots with reliable fit", f"{nrel}/{len(shots)}",
                 verdict(nrel / len(shots), 0.7, 0.4, lower_is_better=False))
            vt = np.array([s.flight.terminal_speed for s in shots
                           if s.flight is not None and s.reliable])
            if len(vt):
                line("fitted terminal speed", f"{np.median(vt):.1f} m/s",
                     verdict(abs(np.median(vt) - 6.8), 1.5, 3.0),
                     "real shuttlecock ~6.7 m/s (independent physical check)")
            spd = np.array([s.launch_speed for s in shots if s.reliable])
            if len(spd):
                line("shot speed range", f"{spd.min():.0f}-{spd.max():.0f} m/s",
                     verdict(spd.max(), 137, 160), "record smash is 137 m/s")

            # ---------------- rules consistency ----------------
            section("RULES CONSISTENCY  (checked against the rules of singles)")
            classified = classify_rally(analysis, court, mark_serve=False)
            rallies = [decide_rally(r, court) for r in detect_rallies(classified, 2.0, t=t, X=X)]
            bad_alt = 0
            for r in rallies:
                sides = [hitter_side(c.shot) for c in r.shots]
                bad_alt += sum(1 for a, b in zip(sides, sides[1:]) if a == b)
            line("hitter-alternation violations", f"{bad_alt}",
                 verdict(bad_alt, 0, 1), "in singles players MUST alternate")
            hi = sum(1 for r in rallies if r.confidence == "high")
            line("rallies decided confidently", f"{hi}/{len(rallies)}",
                 verdict(hi / max(len(rallies), 1), 0.7, 0.4, lower_is_better=False),
                 "others flagged !review with a reason")

    # ---------------- pose ----------------
    if args.pose and Path(args.pose).exists():
        section("PLAYER POSE  (checked against human anatomy)")
        p = np.load(args.pose)
        for half in ("north", "south"):
            P = p[half]
            if P.size == 0:
                continue
            cov = np.mean(~np.isnan(P[:, :, 0]))
            line(f"{half} keypoint coverage", f"{100*cov:.0f}%",
                 verdict(cov, 0.6, 0.4, lower_is_better=False))
            ua = np.nanmedian(np.linalg.norm(P[:, 5, :] - P[:, 7, :], axis=1))
            sh = np.nanmedian(np.linalg.norm(P[:, 13, :] - P[:, 15, :], axis=1))
            if np.isfinite(ua):
                line(f"{half} upper-arm length", f"{ua:.2f} m",
                     verdict(abs(ua - 0.30), 0.06, 0.12), "adult ~0.28-0.33 m")
            if np.isfinite(sh):
                line(f"{half} shin length", f"{sh:.2f} m",
                     verdict(abs(sh - 0.42), 0.07, 0.14), "adult ~0.40-0.43 m")

    print("\n" + "=" * 72)
    print("Interpreting this: PASS = trust it. WARN = usable, check the detail.")
    print("FAIL = fix that stage before trusting anything downstream of it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
