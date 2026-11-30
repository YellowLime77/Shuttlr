"""TrackNetV3 wrapper: per-frame shuttle detection on our own frames.

Wraps the pretrained TrackNetV3 (qaz812345/TrackNetV3, vendored in
``third_party/TrackNetV3``) so we can run it on frames WE decode - in particular a
crop of just our court. Cropping matters twice over for this footage: it excludes
the other courts in a busy hall, and it raises the shuttle's effective resolution
(a 4K frame squashed to 512px makes the shuttle sub-pixel; a court crop does not).

Only ``get_model`` is imported from the repo (its ``test.py`` pulls in pycocotools,
which we don't need); the tiny heatmap->coordinate decoder is reimplemented here.

Model I/O (from the pretrained checkpoint): seq_len=8, bg_mode='concat'. Input is
27 channels = [median(3), frame0..frame7(24)] each RGB resized to 512x288, /255.
Output is 8 sigmoid heatmaps (one per frame in the window).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2] / "third_party" / "TrackNetV3"
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from utils.general import get_model, HEIGHT, WIDTH  # noqa: E402


@dataclass
class Detection:
    frame: int          # index into the frame list passed to infer()
    x: float            # full-frame pixel x (None-> not visible => x=y=nan)
    y: float
    visible: bool
    confidence: float


def _decode_heatmap(prob: np.ndarray, thresh: float = 0.5) -> tuple[float, float, float]:
    """Largest-blob centre of a single HxW probability heatmap (input resolution)."""
    conf = float(prob.max())
    binary = (prob > thresh).astype(np.uint8)
    if binary.max() == 0:
        return float("nan"), float("nan"), conf
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [cv2.boundingRect(c) for c in cnts]
    x, y, w, h = max(rects, key=lambda r: r[2] * r[3])
    return x + w / 2.0, y + h / 2.0, conf


def _decode_heatmap_topk(prob: np.ndarray, k: int, thresh: float = 0.5
                         ) -> list[tuple[float, float, float]]:
    """Up to k blob centres (largest area first) with per-blob peak confidence."""
    binary = (prob > thresh).astype(np.uint8)
    if binary.max() == 0:
        return []
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        mask = np.zeros_like(binary)
        cv2.drawContours(mask, [c], -1, 1, -1)
        peak = float(prob[mask.astype(bool)].max())
        blobs.append((x + w / 2.0, y + h / 2.0, peak, w * h))
    blobs.sort(key=lambda b: b[3], reverse=True)
    return [(b[0], b[1], b[2]) for b in blobs[:k]]


class ShuttleTracker:
    def __init__(self, ckpt_path: str | Path, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.seq_len = ckpt["param_dict"]["seq_len"]
        self.bg_mode = ckpt["param_dict"]["bg_mode"]
        self.model = get_model("TrackNet", self.seq_len, self.bg_mode)
        self.model.load_state_dict(ckpt["model"])
        self.model = self.model.to(self.device).eval()

    # -- preprocessing ------------------------------------------------------
    @staticmethod
    def _to_chw(bgr: np.ndarray) -> np.ndarray:
        """(3,H,W) uint8 model input. Kept uint8 (not float32) so long windows can
        be buffered in RAM at a quarter the cost; cast to float per batch."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        return np.moveaxis(rgb, -1, 0).copy()              # (3,H,W) uint8

    def compute_background(self, frames: list[np.ndarray], max_sample: int = 200) -> np.ndarray:
        """Median background (3,H,W) at model resolution from sampled frames."""
        idx = np.linspace(0, len(frames) - 1, min(max_sample, len(frames))).astype(int)
        stack = np.stack([self._to_chw(frames[i]) for i in idx], 0)
        return np.median(stack, axis=0)

    # -- inference ----------------------------------------------------------
    @torch.no_grad()
    def infer(
        self,
        frames: list[np.ndarray],
        crop: tuple[int, int, int, int] | None = None,
        background: np.ndarray | None = None,
        batch_windows: int = 8,
        thresh: float = 0.5,
    ) -> list[Detection]:
        """Detect the shuttle in each frame.

        `frames`: consecutive BGR frames (full resolution).
        `crop`: (x0, y0, x1, y1) court region; detection is run inside it and
            coordinates are mapped back to full-frame pixels.
        Returns one Detection per input frame (non-overlap 8-frame windows).
        """
        if crop is not None:
            x0, y0, x1, y1 = crop
            work = [f[y0:y1, x0:x1] for f in frames]
        else:
            x0, y0, x1, y1 = 0, 0, frames[0].shape[1], frames[0].shape[0]
            work = frames
        crop_w, crop_h = (x1 - x0), (y1 - y0)
        sx, sy = crop_w / WIDTH, crop_h / HEIGHT

        chw = [self._to_chw(f) for f in work]
        n = len(chw)
        if background is None:
            background = np.median(np.stack(chw[:: max(1, n // 200 or 1)], 0), axis=0).astype(np.float32)

        L = self.seq_len
        # pad to a multiple of L (repeat last frame)
        pad = (-n) % L
        if pad:
            chw = chw + [chw[-1]] * pad
        n_pad = len(chw)
        starts = list(range(0, n_pad, L))

        dets: list[Detection] = [None] * n_pad  # type: ignore
        for bstart in range(0, len(starts), batch_windows):
            batch_starts = starts[bstart:bstart + batch_windows]
            batch = []
            for s in batch_starts:
                seq = np.concatenate([background] + chw[s:s + L], axis=0)  # (27,H,W)
                batch.append(seq)
            x = torch.from_numpy(np.stack(batch, 0)).float().to(self.device) / 255.0
            y = self.model(x).cpu().numpy()      # (B, L, H, W)
            for wi, s in enumerate(batch_starts):
                for j in range(L):
                    fi = s + j
                    cx, cy, conf = _decode_heatmap(y[wi, j], thresh)
                    if np.isnan(cx):
                        dets[fi] = Detection(fi, float("nan"), float("nan"), False, conf)
                    else:
                        fx = x0 + cx * sx
                        fy = y0 + cy * sy
                        dets[fi] = Detection(fi, float(fx), float(fy), True, conf)
        return dets[:n]

    def preprocess(self, frame: np.ndarray,
                   crop: tuple[int, int, int, int] | None = None) -> np.ndarray:
        """Crop + RGB-resize a full frame to the model's (3,H,W) input (uint8-scale).

        Returns the tiny 512x288 tensor so callers can stream 4K video without
        holding the full-resolution frames in memory.
        """
        if crop is not None:
            x0, y0, x1, y1 = crop
            frame = frame[y0:y1, x0:x1]
        return self._to_chw(frame)

    @torch.no_grad()
    def candidates_from_chw(
        self, chw: list[np.ndarray], background: np.ndarray,
        x0: int, y0: int, sx: float, sy: float,
        batch_windows: int = 8, thresh: float = 0.5, k: int = 3,
        stride: int | None = None,
    ) -> list[list[tuple[float, float, float]]]:
        """Top-k candidates per frame from pre-processed (3,H,W) inputs.

        `stride` controls temporal ensembling. With stride == seq_len (default) each
        frame is predicted exactly once. With a smaller stride the sliding windows
        overlap and every frame gets several predictions, which are averaged before
        decoding — markedly more reliable near window edges, at ~seq_len/stride the
        compute. Heatmaps are finalized as soon as no future window can cover the
        frame, so memory stays bounded regardless of clip length.
        """
        n = len(chw)
        L = self.seq_len
        stride = stride or L
        pad = (-n) % L
        if pad:
            chw = chw + [chw[-1]] * pad
        n_pad = len(chw)
        starts = list(range(0, max(1, n_pad - L + 1), stride))
        if starts[-1] != n_pad - L:
            starts.append(n_pad - L)

        out: list[list] = [[] for _ in range(n_pad)]
        acc: dict[int, np.ndarray] = {}
        cnt: dict[int, int] = {}

        def finalize(before: int):
            for f in [f for f in acc if f < before]:
                cands = _decode_heatmap_topk(acc.pop(f) / cnt.pop(f), k, thresh)
                out[f] = [(x0 + cx * sx, y0 + cy * sy, c) for cx, cy, c in cands]

        for bstart in range(0, len(starts), batch_windows):
            batch_starts = starts[bstart:bstart + batch_windows]
            batch = [np.concatenate([background] + chw[s:s + L], axis=0, dtype=np.float32)
                     for s in batch_starts]
            x = torch.from_numpy(np.stack(batch, 0)).float().to(self.device) / 255.0
            y = self.model(x).cpu().numpy()
            for wi, s in enumerate(batch_starts):
                for j in range(L):
                    f = s + j
                    if f in acc:
                        acc[f] += y[wi, j]; cnt[f] += 1
                    else:
                        acc[f] = y[wi, j].copy(); cnt[f] = 1
            nxt = starts[bstart + batch_windows] if bstart + batch_windows < len(starts) else n_pad
            finalize(nxt)
        finalize(n_pad)
        return out[:n]

    def infer_candidates(
        self,
        frames: list[np.ndarray],
        crop: tuple[int, int, int, int] | None = None,
        background: np.ndarray | None = None,
        batch_windows: int = 8,
        thresh: float = 0.5,
        k: int = 3,
    ) -> list[list[tuple[float, float, float]]]:
        """Like infer(), but returns up to `k` candidate (x, y, conf) per frame in
        full-frame pixels. Used for geometry-based A/B matching in a busy hall,
        where the single top detection is often the wrong court's shuttle."""
        if crop is not None:
            x0, y0, x1, y1 = crop
        else:
            x0, y0, x1, y1 = 0, 0, frames[0].shape[1], frames[0].shape[0]
        sx, sy = (x1 - x0) / WIDTH, (y1 - y0) / HEIGHT
        chw = [self.preprocess(f, crop) for f in frames]
        if background is None:
            n = len(chw)
            background = np.median(np.stack(chw[:: max(1, n // 200 or 1)], 0), axis=0).astype(np.float32)
        return self.candidates_from_chw(chw, background, x0, y0, sx, sy,
                                        batch_windows, thresh, k)
