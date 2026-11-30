"""Build a self-contained interactive 3D rally viewer (HTML) from a reconstruction.

Reads a rally .npz (from reconstruct_shuttle.py), recomputes shots + classification,
and emits a single HTML file with the data inlined and a canvas 3D viewer. No
external assets (CSP-safe).

Usage:
    python scripts/build_rally_demo.py --npz data/cache/rally_398.npz \
        --out <path>.html --title "Rally 1" [--serve-start]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttlr.trajectory import analyze_rally               # noqa: E402
from shuttlr.trajectory.segment import clean_track          # noqa: E402
from shuttlr.calib import load_court                        # noqa: E402
from shuttlr.analysis import classify_rally                 # noqa: E402

TEMPLATE = (ROOT / "shuttlr" / "viz" / "rally_viewer.html")


def build_data(npz, title, serve_start):
    d = np.load(npz)
    t, X = d["t"], d["X"]
    t0 = float(t[0])
    court = load_court()
    rally = analyze_rally(t, X)
    cs = classify_rally(rally, court, mark_serve=serve_start)
    Xc = clean_track(t, X)
    v = ~np.isnan(Xc[:, 0])

    track = [[round(float(t[i] - t0), 3),
              round(float(Xc[i, 0]), 3), round(float(Xc[i, 1]), 3), round(float(Xc[i, 2]), 3)]
             for i in range(len(t)) if v[i]]

    shots = []
    for i, c in enumerate(cs):
        s = c.shot
        curve = []
        if s.flight is not None:
            tt = np.linspace(s.flight.t0, s.t1, 60)
            C = s.flight.integrate(tt)
            curve = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in C]
        shots.append(dict(
            i=i, type=c.shot_type, dir=s.direction,
            speed=round(float(s.launch_speed), 1), apex=round(float(s.apex_height), 2),
            land=[round(float(s.landing[1][0]), 2), round(float(s.landing[1][1]), 2)] if s.landing else None,
            call=c.call, reliable=bool(s.reliable),
            t0=round(float(s.t0 - t0), 3), t1=round(float(s.t1 - t0), 3), curve=curve,
        ))

    lines = [[court.point(a).tolist(), court.point(b).tolist()] for a, b in court.line_segments()]
    courtdata = dict(
        lines=lines, singles=court.singles_boundary().tolist(),
        doubles_w=court.doubles_half_width, singles_w=court.singles_half_width,
        half_len=court.half_length, short=court.short_service,
        net_post=court.net_height_post, net_c=court.net_height_center,
    )
    meta = dict(
        title=title, duration=round(float(t[-1] - t0), 2), n_shots=len(shots),
        max_speed=round(max((s["speed"] for s in shots), default=0.0), 1),
        n_in=sum(1 for c in cs if c.call == "in"),
        n_out=sum(1 for c in cs if c.call == "out"),
        n_reliable=sum(1 for s in shots if s["reliable"]),
    )
    return dict(meta=meta, court=courtdata, track=track, shots=shots)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Badminton Rally")
    ap.add_argument("--serve-start", action="store_true")
    args = ap.parse_args()

    data = build_data(args.npz, args.title, args.serve_start)
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", json.dumps(data))
    Path(args.out).write_text(html, encoding="utf-8")
    m = data["meta"]
    print(f"wrote {args.out}: {m['n_shots']} shots, {m['duration']}s, "
          f"max {m['max_speed']} m/s, {m['n_reliable']} reliable")


if __name__ == "__main__":
    raise SystemExit(main())
