"""Group shots into rallies and decide who won each one.

A rally is a run of shots separated by short gaps; a gap longer than `max_gap`
means the shuttle was dead and someone walked back to serve. The rally's *last*
shot decides the point:

  * it doesn't reach the other side  -> the hitter went into the net, receiver wins
  * it lands in-bounds               -> the receiver failed to return it, hitter wins
  * it lands out                     -> the hitter put it out, receiver wins

Every outcome carries a confidence so a human can review the doubtful ones - the
landing of the deciding shot is an extrapolation, so a shot that lands within a few
centimetres of a line, or whose flight fit was poor, is flagged rather than trusted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np  # noqa: F401  (used by dead_intervals)

from ..calib.court_model import CourtModel
from .players import hitter_side, other_side


@dataclass
class Rally:
    index: int
    t0: float
    t1: float
    shots: list = field(default_factory=list)      # ClassifiedShot
    winner: str | None = None
    reason: str = ""
    confidence: str = "low"        # "high" / "review"
    note: str = ""

    @property
    def n_shots(self) -> int:
        return len(self.shots)


def dead_intervals(t: np.ndarray, X: np.ndarray, max_gap: float) -> list[float]:
    """Times where the shuttle went untracked for longer than `max_gap`.

    Between rallies nobody is hitting, so the shuttle simply stops being tracked -
    a long hole in the 3D track is a far more reliable rally boundary than the gap
    between two fitted shots (spurious segments can bridge those).
    """
    tv = t[~np.isnan(X[:, 0])]
    if len(tv) < 2:
        return []
    d = np.diff(tv)
    return [float(tv[i] + d[i] / 2.0) for i in np.where(d > max_gap)[0]]


def detect_rallies(classified, max_gap: float = 2.0, min_shots: int = 1,
                   t: np.ndarray | None = None, X: np.ndarray | None = None) -> list[Rally]:
    """Group shots into rallies.

    When the 3D track (`t`, `X`) is supplied, boundaries come from holes in the
    track; otherwise they fall back to gaps between consecutive shots.
    """
    bounds = dead_intervals(t, X, max_gap) if (t is not None and X is not None) else None

    rallies: list[Rally] = []
    cur: list = []
    for c in classified:
        if cur:
            if bounds is not None:
                split = any(cur[-1].shot.t1 <= b <= c.shot.t0 for b in bounds)
            else:
                split = (c.shot.t0 - cur[-1].shot.t1) > max_gap
            if split:
                rallies.append(Rally(len(rallies), cur[0].shot.t0, cur[-1].shot.t1, cur))
                cur = []
        cur.append(c)
    if cur:
        rallies.append(Rally(len(rallies), cur[0].shot.t0, cur[-1].shot.t1, cur))

    kept = [r for r in rallies if r.n_shots >= min_shots]
    for i, r in enumerate(kept):
        r.index = i
    return kept


def decide_rally(rally: Rally, court: CourtModel, line_margin: float = 0.20) -> Rally:
    """Determine the winner of a rally from its deciding (last) shot."""
    last = rally.shots[-1]
    s = last.shot
    h = hitter_side(s)
    r = other_side(h)

    if s.landing is None:
        rally.winner, rally.reason, rally.confidence = None, "no landing", "review"
        rally.note = "deciding shot never reached the floor in the model"
        return rally

    x, y = float(s.landing[1][0]), float(s.landing[1][1])
    sw, L = court.singles_half_width, court.half_length
    # did it cross to the receiver's half?
    crossed = (y > 0) if h == "south" else (y < 0)
    in_bounds = abs(x) <= sw and abs(y) <= L
    margin = min(sw - abs(x), L - abs(y))          # + inside, - outside

    if not crossed:
        rally.winner, rally.reason = r, "into the net"
    elif in_bounds:
        rally.winner, rally.reason = h, "winner - not returned"
    else:
        rally.winner, rally.reason = r, "hit out"

    # confidence: trust only a well-fit deciding shot that isn't a line call
    doubts = []
    if not s.reliable:
        doubts.append("deciding shot fit unreliable")
    if crossed and abs(margin) < line_margin:
        doubts.append(f"line call ({margin*100:+.0f} cm)")
    # singles hitters must alternate; if they don't, a hit was missed or invented
    sides = [hitter_side(c.shot) for c in rally.shots]
    if any(a == b for a, b in zip(sides, sides[1:])):
        doubts.append("hitters don't alternate")
    if rally.n_shots < 2:
        doubts.append("single-shot rally (likely a tracking fragment)")
    rally.confidence = "review" if doubts else "high"
    rally.note = "; ".join(doubts)
    return rally
