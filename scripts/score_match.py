"""Detect rallies and count the score over a span, with a reviewable timeline.

Takes a reconstructed 3D shuttle track (.npz from reconstruct_shuttle.py), segments
it into shots, groups shots into rallies, decides each rally from its deciding shot,
and runs the badminton rally-scoring state machine. Rallies whose outcome rests on a
poor fit or a near-line landing are flagged for review rather than silently trusted.

Usage:
    python scripts/score_match.py --npz data/cache/rally_398.npz \
        [--pose data/cache/pose_404.npz] [--first-server south] [--csv out.csv]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttlr.calib import load_court                       # noqa: E402
from shuttlr.trajectory import analyze_rally               # noqa: E402
from shuttlr.analysis import (                             # noqa: E402
    classify_rally, detect_rallies, decide_rally, score_rallies, format_table,
    attribute_shot,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True, help="3D track from reconstruct_shuttle.py")
    ap.add_argument("--pose", default=None, help="optional pose npz to confirm hitters")
    ap.add_argument("--first-server", choices=["north", "south"], default=None)
    ap.add_argument("--max-gap", type=float, default=2.0,
                    help="seconds of shuttle-dead time that ends a rally")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    d = np.load(args.npz)
    t, X = d["t"], d["X"]
    court = load_court()
    pose = np.load(args.pose) if args.pose else None

    analysis = analyze_rally(t, X)
    classified = classify_rally(analysis, court, mark_serve=False)
    if not classified:
        print("no shots found in this track")
        return 1

    rallies = [decide_rally(r, court)
               for r in detect_rallies(classified, args.max_gap, t=t, X=X)]
    rows = score_rallies(rallies, args.first_server)

    print(f"{len(classified)} shots -> {len(rallies)} rallies\n")
    print(format_table(rows))

    final = rows[-1]
    print(f"\nscore: north {final.north} - {final.south} south"
          + ("   (PROVISIONAL - some rallies need review)" if final.provisional else ""))
    n_rev = sum(1 for r in rows if r.confidence == "review")
    if n_rev:
        print(f"{n_rev}/{len(rows)} rallies flagged for review (marked '!').")

    # per-rally shot detail with hitter attribution
    print("\nshots by rally:")
    for r in rallies:
        print(f"  rally {r.index} ({r.t0:.1f}-{r.t1:.1f}s, {r.n_shots} shots) "
              f"-> {r.winner or '?'} [{r.reason}]")
        for c in r.shots:
            at = attribute_shot(c.shot, pose)
            conf = "" if at.confirmed else ("" if pose is None else " (pose unconfirmed)")
            print(f"      {at.hitter:>5} {at.stroke:>9} {c.shot_type:>6} "
                  f"{c.shot.launch_speed:5.1f}m/s -> {c.call or '-':<3}"
                  f"{'' if c.shot.reliable else '  low-conf'}{conf}")

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["rally", "t0", "t1", "shots", "winner", "reason",
                        "north", "south", "server", "court", "confidence", "note"])
            for r in rows:
                w.writerow([r.rally, f"{r.t0:.2f}", f"{r.t1:.2f}", r.n_shots,
                            r.winner or "", r.reason, r.north, r.south,
                            r.server or "", r.service_court, r.confidence, r.note])
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
