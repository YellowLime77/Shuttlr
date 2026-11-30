"""Link per-frame candidate blobs into one temporally coherent 2D shuttle track.

Detection returns up to k blobs per frame and the true shuttle is not always the
biggest one — in a busy hall a neighbouring court's shuttle or a player's hand can
outrank it. Choosing per frame independently therefore produces a track that jumps
between objects, and those frames are then thrown away by the geometric gate in
fusion.

Instead we choose the whole path at once with a second-order Viterbi: the state is
the (previous, current) candidate pair, and a transition is charged the
**acceleration** it implies. A shuttle in flight has almost constant velocity, so
the true path is nearly free while jumping to another court is very expensive. A
"missing" state lets the track skip frames where the shuttle genuinely isn't seen.
"""
from __future__ import annotations

import numpy as np

MISS = -1


def link_candidates(
    cands: list[list[tuple[float, float, float]]],
    accel_scale: float = 60.0,
    miss_cost: float = 2.5,
    max_accel: float = 400.0,
    conf_weight: float = 1.0,
) -> np.ndarray:
    """Select one candidate per frame; returns (N,3) x, y, conf with NaN where missing.

    `accel_scale` is the per-frame acceleration (pixels/frame^2) that costs ~1 unit;
    `max_accel` clamps the penalty so a genuine racket hit doesn't break the track.
    """
    n = len(cands)
    out = np.full((n, 3), np.nan)
    if n == 0:
        return out

    # states per frame: candidate indices + MISS
    states = [list(range(len(c))) + [MISS] for c in cands]

    def pos(f, s):
        return None if s == MISS else np.array(cands[f][s][:2], float)

    def emit(f, s):
        if s == MISS:
            return miss_cost
        return conf_weight * (1.0 - float(cands[f][s][2]))

    if n == 1:
        best = min(states[0], key=lambda s: emit(0, s))
        if best != MISS:
            out[0] = cands[0][best]
        return out

    # cost[(prev_state, cur_state)] over frames; back-pointers for reconstruction
    cost = {}
    back = [{} for _ in range(n)]
    for a in states[0]:
        for b in states[1]:
            cost[(a, b)] = emit(0, a) + emit(1, b)

    for f in range(2, n):
        new = {}
        for c in states[f]:
            pc = pos(f, c)
            for (a, b), prev_cost in cost.items():
                pa, pb = pos(f - 1 - 1, a), pos(f - 1, b)
                if pc is None or pb is None or pa is None:
                    # any missing link: no smoothness information, flat penalty
                    tcost = 0.6
                else:
                    predicted = 2 * pb - pa          # constant-velocity extrapolation
                    accel = np.linalg.norm(pc - predicted)
                    tcost = min(accel, max_accel) / accel_scale
                tot = prev_cost + tcost + emit(f, c)
                key = (b, c)
                if key not in new or tot < new[key][0]:
                    new[key] = (tot, a)
        cost = {k: v[0] for k, v in new.items()}
        back[f] = {k: v[1] for k, v in new.items()}

    # backtrack
    (bp, bc) = min(cost, key=lambda k: cost[k])
    path = [None] * n
    path[n - 1], path[n - 2] = bc, bp
    for f in range(n - 1, 1, -1):
        path[f - 2] = back[f][(path[f - 1], path[f])]

    for f, s in enumerate(path):
        if s is not None and s != MISS:
            out[f] = cands[f][s]
    return out
