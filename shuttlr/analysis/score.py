"""Badminton rally-scoring state machine.

Modern (post-2006) rally scoring: every rally scores a point for its winner, and the
winner serves the next rally. A game is to 21, win by 2, capped at 30. The serving
side's score decides which service court is used (even = right), which we surface as
a cross-check: if our rally winners were wrong, the serve side would drift out of
step with what's visible in the video.

Scoring is only as good as the rally outcomes feeding it, so each rally's confidence
is propagated and the running score after any "review" rally is marked provisional.
"""
from __future__ import annotations

from dataclasses import dataclass

GAME_POINT = 21
GAME_CAP = 30


@dataclass
class ScoreRow:
    rally: int
    t0: float
    t1: float
    n_shots: int
    winner: str | None
    reason: str
    north: int
    south: int
    server: str | None
    service_court: str        # "right" / "left" (from server's own score parity)
    confidence: str
    note: str
    provisional: bool         # a preceding rally needed review


@dataclass
class GameState:
    north: int = 0
    south: int = 0
    server: str | None = None
    finished: bool = False
    winner: str | None = None

    def point(self, side: str):
        if side == "north":
            self.north += 1
        else:
            self.south += 1
        self.server = side
        hi, lo = max(self.north, self.south), min(self.north, self.south)
        if (hi >= GAME_POINT and hi - lo >= 2) or hi >= GAME_CAP:
            self.finished = True
            self.winner = "north" if self.north > self.south else "south"


def score_rallies(rallies, first_server: str | None = None) -> list[ScoreRow]:
    """Run the state machine over decided rallies, returning a reviewable timeline."""
    st = GameState(server=first_server)
    rows: list[ScoreRow] = []
    seen_review = False
    for r in rallies:
        if r.confidence == "review":
            seen_review = True
        if r.winner is not None:
            st.point(r.winner)
        srv_score = st.north if st.server == "north" else st.south
        rows.append(ScoreRow(
            rally=r.index, t0=r.t0, t1=r.t1, n_shots=r.n_shots,
            winner=r.winner, reason=r.reason,
            north=st.north, south=st.south, server=st.server,
            service_court=("right" if srv_score % 2 == 0 else "left") if st.server else "",
            confidence=r.confidence, note=r.note,
            provisional=seen_review,
        ))
        if st.finished:
            break
    return rows


def format_table(rows: list[ScoreRow]) -> str:
    out = [f"{'#':>2} {'time':>13} {'shots':>5} {'winner':>6} {'score':>7} "
           f"{'srv':>5} {'crt':>5}  {'conf':>6}  reason"]
    for r in rows:
        score = f"{r.north}-{r.south}"
        flag = "!" if r.confidence == "review" else " "
        out.append(f"{r.rally:>2} {r.t0:6.1f}-{r.t1:5.1f} {r.n_shots:>5} "
                   f"{(r.winner or '?'):>6} {score:>7} {(r.server or '?'):>5} "
                   f"{r.service_court:>5} {flag}{r.confidence:>6}  {r.reason}"
                   + (f" [{r.note}]" if r.note else ""))
    return "\n".join(out)
