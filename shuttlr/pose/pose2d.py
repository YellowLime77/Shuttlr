"""2D human pose per camera (YOLO11-pose), restricted to our court.

As with the shuttle, detection runs on a crop of our court: in a busy multi-court
hall the full frame contains players from neighbouring courts, and cropping both
excludes most of them and raises the effective resolution of the (often distant)
far player. Coordinates are mapped back to full-frame pixels so they can be
triangulated against the other camera's calibration.

Keypoints are the standard COCO-17 set.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
KP = {n: i for i, n in enumerate(KEYPOINTS)}

# limb connections for drawing / limb-length checks
SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),          # arms
    (11, 13), (13, 15), (12, 14), (14, 16),   # legs
    (5, 6), (11, 12), (5, 11), (6, 12),       # torso
    (0, 5), (0, 6),                            # head-shoulders
]


@dataclass
class Person:
    kp: np.ndarray        # (17,3) x, y (full-frame px), confidence
    box: np.ndarray       # (4,) x0,y0,x1,y1 full-frame
    score: float

    def foot_pixel(self, conf: float = 0.3) -> np.ndarray | None:
        """Best estimate of the pixel where the player meets the floor.

        Prefers the ankles (mean of whichever are confident); falls back to the
        bottom-centre of the box. This pixel is ray-cast to the court plane to
        localize the player in world metres.
        """
        la, ra = self.kp[KP["left_ankle"]], self.kp[KP["right_ankle"]]
        good = [a for a in (la, ra) if a[2] >= conf]
        if good:
            return np.mean([g[:2] for g in good], axis=0)
        return np.array([(self.box[0] + self.box[2]) / 2.0, self.box[3]])


class PoseDetector:
    def __init__(self, model: str = "yolo11m-pose.pt", device: str | None = None,
                 imgsz: int = 1280, conf: float = 0.35):
        from ultralytics import YOLO
        self.model = YOLO(model)
        self.imgsz = imgsz
        self.conf = conf
        self.device = device

    def detect(self, frame: np.ndarray,
               crop: tuple[int, int, int, int] | None = None) -> list[Person]:
        """Detect people in (optionally cropped) frame; return full-frame coords."""
        if crop is not None:
            x0, y0, x1, y1 = crop
            sub = frame[y0:y1, x0:x1]
        else:
            x0, y0 = 0, 0
            sub = frame
        kw = dict(imgsz=self.imgsz, conf=self.conf, verbose=False)
        if self.device:
            kw["device"] = self.device
        res = self.model.predict(sub, **kw)[0]
        out: list[Person] = []
        if res.keypoints is None or len(res.boxes) == 0:
            return out
        kps = res.keypoints.data.cpu().numpy()      # (N,17,3)
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        off = np.array([x0, y0, 0.0])
        for k, b, s in zip(kps, boxes, scores):
            out.append(Person(kp=k + off, box=b + np.array([x0, y0, x0, y0]),
                              score=float(s)))
        return out
