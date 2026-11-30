"""Per-footage session configuration.

Holds everything that ties a specific pair of videos together: their probed
metadata, the audio-sync offset, the stable analysis window (the cameras may be
repositioned at the very start/end), and paths to the calibration files. Persisted
to a YAML so every stage can reload the same alignment without recomputing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .io import probe
from .sync.model import SyncModel


@dataclass
class CamMeta:
    path: str
    width: int
    height: int
    fps: float
    n_frames: int
    calib: str = ""   # path to calib json (produced in Stage 2)

    @classmethod
    def from_probe(cls, path: str | Path) -> "CamMeta":
        i = probe(path)
        return cls(path=str(path), width=i.width, height=i.height,
                   fps=i.fps, n_frames=i.n_frames)


@dataclass
class Session:
    cam_a: CamMeta
    cam_b: CamMeta
    offset: float = 0.0                    # seconds; t_b = offset + rate * t_a
    rate: float = 1.0                      # clock-drift term (~1.0)
    sync_confidence: float = 0.0
    # Manually matched (t_a, t_b) anchor events the sync model is fit from.
    anchors: list[list[float]] = field(default_factory=list)
    # Stable analysis window in cam-A time (seconds). None -> use full overlap.
    stable_a: list[float] | None = None
    notes: str = ""

    # -- derived ------------------------------------------------------------
    def sync_model(self) -> SyncModel:
        return SyncModel(
            offset=self.offset, rate=self.rate,
            fps_a=self.cam_a.fps, fps_b=self.cam_b.fps,
            n_a=self.cam_a.n_frames, n_b=self.cam_b.n_frames,
        )

    def analysis_window_a(self) -> tuple[float, float]:
        if self.stable_a is not None:
            return float(self.stable_a[0]), float(self.stable_a[1])
        return self.sync_model().overlap_a()

    # -- persistence --------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> "Session":
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(
            cam_a=CamMeta(**d["cam_a"]),
            cam_b=CamMeta(**d["cam_b"]),
            offset=d.get("offset", 0.0),
            rate=d.get("rate", 1.0),
            sync_confidence=d.get("sync_confidence", 0.0),
            anchors=d.get("anchors", []) or [],
            stable_a=d.get("stable_a"),
            notes=d.get("notes", ""),
        )
