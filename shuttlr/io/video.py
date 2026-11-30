"""Timestamp- and index-accurate video reader.

Everything downstream addresses frames by **real time (seconds)**, never by raw
frame index, because the two cameras have different fps and start offsets. This
module is the single place that knows how to turn a wall-clock time into a decoded
frame for an arbitrary file (any resolution / fps / codec), using PyAV (ffmpeg).

Frames are returned as HxWx3 uint8 arrays in **BGR** order to match OpenCV.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator, Optional

import av
import numpy as np


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float                 # average frames per second (float, may be ~59.94)
    fps_exact: Fraction        # exact rational fps when known
    duration: float            # seconds
    n_frames: int              # best-effort frame count
    codec: str
    time_base: Fraction        # stream time_base (pts units -> seconds)

    @property
    def aspect(self) -> float:
        return self.width / self.height


def _stream_fps(stream) -> Fraction:
    for cand in (stream.average_rate, stream.guessed_rate, stream.base_rate):
        if cand and cand > 0:
            return Fraction(cand)
    return Fraction(30, 1)


def probe(path: str | Path) -> VideoInfo:
    """Read metadata without decoding pixel data."""
    path = str(path)
    with av.open(path) as container:
        stream = container.streams.video[0]
        fps_exact = _stream_fps(stream)
        tb = Fraction(stream.time_base) if stream.time_base else Fraction(1, 1000)

        # Duration: prefer stream, fall back to container.
        if stream.duration is not None:
            duration = float(stream.duration * tb)
        elif container.duration is not None:
            duration = container.duration / av.time_base
        else:
            duration = 0.0

        n_frames = stream.frames or 0
        if n_frames == 0 and duration > 0:
            n_frames = int(round(duration * float(fps_exact)))

        return VideoInfo(
            path=path,
            width=stream.codec_context.width,
            height=stream.codec_context.height,
            fps=float(fps_exact),
            fps_exact=fps_exact,
            duration=duration,
            n_frames=n_frames,
            codec=stream.codec_context.name,
            time_base=tb,
        )


class VideoReader:
    """Random-access frame reader keyed by time or index.

    Seeking strategy: PyAV seeks to the keyframe at/just-before the requested pts,
    then we decode forward to the exact target frame. A tiny internal cache avoids
    re-seeking for sequential access (the common case when iterating a window).
    """

    def __init__(self, path: str | Path):
        self.info = probe(path)
        self._container = av.open(str(path))
        self._stream = self._container.streams.video[0]
        # Let PyAV thread the decoder for speed on 4K HEVC.
        self._stream.thread_type = "AUTO"
        self._last_decoded_index: int = -1

    # -- context management -------------------------------------------------
    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._container.close()
        except Exception:
            pass

    # -- time <-> index helpers --------------------------------------------
    def time_to_index(self, t: float) -> int:
        idx = int(round(t * self.info.fps))
        return max(0, min(idx, self.info.n_frames - 1))

    def index_to_time(self, index: int) -> float:
        return index / self.info.fps

    def _index_to_pts(self, index: int) -> int:
        # seconds -> stream pts units
        t = self.index_to_time(index)
        return int(round(t / float(self.info.time_base)))

    # -- core access --------------------------------------------------------
    def frame_at_index(self, index: int) -> np.ndarray:
        """Return the frame at the given 0-based index as BGR uint8."""
        index = max(0, min(index, self.info.n_frames - 1))

        # Fast path: next sequential frame, no seek needed.
        if index != self._last_decoded_index + 1:
            target_pts = self._index_to_pts(index)
            self._container.seek(
                target_pts, stream=self._stream, any_frame=False, backward=True
            )

        target_pts = self._index_to_pts(index)
        for frame in self._container.decode(self._stream):
            fpts = frame.pts if frame.pts is not None else 0
            # Decode forward until we reach (or pass) the target pts.
            cur_index = int(round(float(fpts * self.info.time_base) * self.info.fps))
            if cur_index >= index or fpts >= target_pts:
                self._last_decoded_index = index
                return frame.to_ndarray(format="bgr24")
        raise IndexError(f"Could not decode frame index {index}")

    def frame_at_time(self, t: float) -> np.ndarray:
        """Return the frame nearest to time `t` seconds as BGR uint8."""
        return self.frame_at_index(self.time_to_index(t))

    def iter_window(
        self, start_t: float = 0.0, end_t: Optional[float] = None, step: int = 1
    ) -> Iterator[tuple[float, np.ndarray]]:
        """Yield (time, frame) pairs across a time window.

        `step` decimates frames (step=2 -> every other frame). Efficient: decodes
        sequentially rather than re-seeking per frame.
        """
        start_idx = self.time_to_index(start_t)
        end_idx = self.time_to_index(end_t) if end_t is not None else self.info.n_frames - 1

        self._container.seek(
            self._index_to_pts(start_idx), stream=self._stream, backward=True
        )
        want = start_idx
        for frame in self._container.decode(self._stream):
            fpts = frame.pts if frame.pts is not None else 0
            cur_index = int(round(float(fpts * self.info.time_base) * self.info.fps))
            if cur_index < want:
                continue
            if cur_index > end_idx:
                break
            self._last_decoded_index = cur_index
            yield self.index_to_time(cur_index), frame.to_ndarray(format="bgr24")
            want = cur_index + step

    def __len__(self) -> int:
        return self.info.n_frames
