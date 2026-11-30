"""Time/frame mapping between two cameras.

Sync model is **affine** to absorb clock drift between two phones::

    t_b = offset + rate * t_a

`rate` is ~1.0 (a 0.1% clock difference over 11 min is ~0.6 s, enough to matter for
frame-accurate triangulation of a fast shuttle), `offset` is the start difference.
With `rate == 1` this reduces to a constant offset.

The two cameras have different fps, so a fixed frame-index offset does NOT work; we
always go via real time. `b_bracket_for_a_frame` returns the fractional cam-B frame
position, which downstream code uses to linearly interpolate a fast shuttle's 2D
position between B's bracketing frames (sub-frame accuracy).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SyncModel:
    offset: float           # seconds; t_b = offset + rate * t_a
    fps_a: float
    fps_b: float
    n_a: int
    n_b: int
    rate: float = 1.0       # drift/clock-rate term (t_b per t_a); ~1.0

    # -- time mapping -------------------------------------------------------
    def a_time_to_b_time(self, t_a: float) -> float:
        return self.offset + self.rate * t_a

    def b_time_to_a_time(self, t_b: float) -> float:
        return (t_b - self.offset) / self.rate

    # -- frame mapping ------------------------------------------------------
    def a_index_to_time(self, i_a: int) -> float:
        return i_a / self.fps_a

    def b_index_to_time(self, i_b: int) -> float:
        return i_b / self.fps_b

    def b_frac_index_for_a_frame(self, i_a: float) -> float:
        """Fractional cam-B frame index simultaneous with cam-A frame `i_a`."""
        t_b = self.a_time_to_b_time(self.a_index_to_time(i_a))
        return t_b * self.fps_b

    def a_frac_index_for_b_frame(self, i_b: float) -> float:
        """Fractional cam-A frame index simultaneous with cam-B frame `i_b`."""
        t_a = self.b_time_to_a_time(self.b_index_to_time(i_b))
        return t_a * self.fps_a

    def b_bracket_for_a_frame(self, i_a: int) -> tuple[int, int, float]:
        """Return (i_b_low, i_b_high, alpha) bracketing cam-B frames for cam-A `i_a`.

        The simultaneous B position is ``(1-alpha)*i_b_low + alpha*i_b_high``; use
        alpha to lerp a 2D detection between the two B frames.
        """
        f = self.b_frac_index_for_a_frame(i_a)
        lo = int(f)
        lo = max(0, min(lo, self.n_b - 1))
        hi = min(lo + 1, self.n_b - 1)
        alpha = f - lo
        return lo, hi, float(max(0.0, min(1.0, alpha)))

    # -- overlap ------------------------------------------------------------
    def overlap_a(self) -> tuple[float, float]:
        """Time window (in cam-A's clock) where both cameras are recording."""
        dur_a = self.n_a / self.fps_a
        dur_b = self.n_b / self.fps_b
        start = max(0.0, self.b_time_to_a_time(0.0))
        end = min(dur_a, self.b_time_to_a_time(dur_b))
        return start, max(start, end)
