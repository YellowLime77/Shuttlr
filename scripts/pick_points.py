"""Precise court-landmark picker with live calibration feedback.

Place regulation court landmarks on one camera frame as **draggable handles**, then
drag / arrow-nudge them to pixel-perfection while a live overlay shows the whole
court reprojected from the current fit and each handle is coloured by its
reprojection residual (green good -> red bad). Zoom with the wheel and use the
magnifier loupe for sub-pixel accuracy.

Run:
    python scripts/pick_points.py cam1.mp4 --time 400 --out config/points_cam1.json
    python scripts/pick_points.py cam1.mp4 --frame 24000 --out config/points_cam1.json

The court diagram (right panel) highlights which landmark you're about to place.
Only the landmarks you actually place are used; skip any that aren't visible.

Controls
--------
  left-click empty   place the ACTIVE landmark (red on the diagram) here
  left-click handle  select & drag an existing handle
  drag               move the selected handle
  wheel              zoom about the cursor        + / -   zoom in / out
  right-drag         pan
  [ / ]              previous / next landmark to place     n  next UNPLACED
  arrows             nudge selected handle by 0.25 px       (hold for repeat)
  x                  delete the selected/active handle
  o                  toggle court overlay      l  toggle loupe      f  fit now
  s                  save points (+ calibration json)         h  help     ESC  quit
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttlr.io import VideoReader                       # noqa: E402
from shuttlr.calib import load_court                     # noqa: E402
from shuttlr.calib.calibrate import calibrate_camera     # noqa: E402
from shuttlr.calib.diagram import render_court_diagram   # noqa: E402

DISP_W, DISP_H = 1100, 760
PANEL_W = 380
PICK_RADIUS = 12        # display px to grab a handle
NUDGE = 0.25            # image px per arrow press
LOUPE = 200             # loupe inset size (px)
LOUPE_SPAN = 24         # +/- image px shown in loupe


class Picker:
    def __init__(self, image, court, out_path, meta):
        self.img = image
        self.H, self.W = image.shape[:2]
        self.court = court
        self.out_path = Path(out_path)
        self.meta = meta
        self.targets = court.keys()
        self.points: dict[str, tuple[float, float]] = {}
        self.active = 0                      # index into targets
        self.selected: str | None = None
        self.scale = min(DISP_W / self.W, DISP_H / self.H)
        self.vx, self.vy = self.W / 2, self.H / 2   # view centre (image coords)
        self.cursor = (DISP_W // 2, DISP_H // 2)
        self.dragging = False
        self.panning = False
        self.pan_last = None
        self.show_overlay = True
        self.show_loupe = True
        self.calib = None
        self.residuals: dict[str, float] = {}
        self._load_existing()
        self.refit()

    # -- persistence --------------------------------------------------------
    def _load_existing(self):
        if self.out_path.exists():
            try:
                d = json.load(open(self.out_path))
                self.points = {k: tuple(v) for k, v in d.get("points", {}).items()}
            except Exception:
                pass

    def save(self):
        data = {**self.meta, "image_size": [self.W, self.H],
                "points": {k: [float(x), float(y)] for k, (x, y) in self.points.items()}}
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(data, open(self.out_path, "w"), indent=2)
        msg = f"saved {len(self.points)} points -> {self.out_path}"
        if self.calib is not None:
            calib_path = self.out_path.with_name(
                self.out_path.stem.replace("points", "calib") + ".json")
            self.calib.save(calib_path)
            msg += f"  |  calib -> {calib_path}  (rms={self.calib.reproj_rms:.2f}px)"
        print(msg)

    # -- transforms ---------------------------------------------------------
    def img_to_disp(self, ix, iy):
        return ((ix - self.vx) * self.scale + DISP_W / 2,
                (iy - self.vy) * self.scale + DISP_H / 2)

    def disp_to_img(self, dx, dy):
        return (self.vx + (dx - DISP_W / 2) / self.scale,
                self.vy + (dy - DISP_H / 2) / self.scale)

    def affine(self):
        return np.array([[self.scale, 0, DISP_W / 2 - self.scale * self.vx],
                         [0, self.scale, DISP_H / 2 - self.scale * self.vy]], float)

    # -- calibration --------------------------------------------------------
    def refit(self):
        self.calib = None
        self.residuals = {}
        if len(self.points) < 6:
            return
        keys = list(self.points.keys())
        obj = self.court.points(keys)
        img = np.array([self.points[k] for k in keys], float)
        try:
            res = calibrate_camera(obj, img, (self.W, self.H), keys)
            self.calib = res.calib
            self.residuals = {k: float(e) for k, e in zip(res.keys, res.residuals)}
        except Exception as e:
            print("fit failed:", e)

    # -- mouse --------------------------------------------------------------
    def on_mouse(self, event, x, y, flags, _):
        self.cursor = (x, y)
        if x >= DISP_W:  # in panel
            return
        if event == cv2.EVENT_MOUSEWHEEL:
            self._zoom(1.2 if flags > 0 else 1 / 1.2, x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            self._left_down(x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.dragging and self.selected:
                self.points[self.selected] = self.disp_to_img(x, y)
            elif self.panning and self.pan_last:
                dx, dy = x - self.pan_last[0], y - self.pan_last[1]
                self.vx -= dx / self.scale
                self.vy -= dy / self.scale
                self.pan_last = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            if self.dragging:
                self.dragging = False
                self.refit()
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.panning = True; self.pan_last = (x, y)
        elif event == cv2.EVENT_RBUTTONUP:
            self.panning = False

    def _zoom(self, factor, dx, dy):
        ix, iy = self.disp_to_img(dx, dy)
        self.scale *= factor
        self.scale = float(np.clip(self.scale, 0.05, 40))
        # keep (ix,iy) under the cursor
        self.vx = ix - (dx - DISP_W / 2) / self.scale
        self.vy = iy - (dy - DISP_H / 2) / self.scale

    def _left_down(self, x, y):
        # grab nearest handle if close
        best, bestd = None, PICK_RADIUS
        for k, (px, py) in self.points.items():
            ddx, ddy = self.img_to_disp(px, py)
            d = np.hypot(ddx - x, ddy - y)
            if d < bestd:
                best, bestd = k, d
        if best is not None:
            self.selected = best
            self.active = self.targets.index(best)
            self.dragging = True
        else:
            key = self.targets[self.active]
            self.points[key] = self.disp_to_img(x, y)
            self.selected = key
            self.dragging = True
            self._advance_unplaced()

    def _advance_unplaced(self):
        for off in range(1, len(self.targets) + 1):
            i = (self.active + off) % len(self.targets)
            if self.targets[i] not in self.points:
                self.active = i
                return

    # -- keyboard -----------------------------------------------------------
    def nudge(self, dx, dy):
        if self.selected and self.selected in self.points:
            px, py = self.points[self.selected]
            self.points[self.selected] = (px + dx * NUDGE, py + dy * NUDGE)
            self.refit()

    def delete_active(self):
        key = self.selected or self.targets[self.active]
        if key in self.points:
            del self.points[key]
            self.selected = None
            self.refit()

    # -- rendering ----------------------------------------------------------
    def render(self):
        disp = cv2.warpAffine(self.img, self.affine(), (DISP_W, DISP_H))

        if self.show_overlay and self.calib is not None:
            self._draw_overlay(disp)

        for k, (px, py) in self.points.items():
            dx, dy = self.img_to_disp(px, py)
            if not (0 <= dx < DISP_W and 0 <= dy < DISP_H):
                continue
            e = self.residuals.get(k)
            color = (0, 220, 0) if e is None else self._resid_color(e)
            cv2.circle(disp, (int(dx), int(dy)), 5, color, 1)
            cv2.drawMarker(disp, (int(dx), int(dy)), color, cv2.MARKER_CROSS, 10, 1)
            if k == self.selected:
                cv2.circle(disp, (int(dx), int(dy)), 9, (0, 255, 255), 1)

        if self.show_loupe:
            self._draw_loupe(disp)

        panel = self._panel()
        return np.hstack([disp, panel])

    def _resid_color(self, e):
        t = min(e / 5.0, 1.0)   # 0px green -> >=5px red
        return (0, int(220 * (1 - t)), int(60 + 195 * t))

    def _draw_overlay(self, disp):
        M = self.affine()
        for a, b in self.court.line_segments():
            pa = self.calib.project(self.court.point(a).reshape(1, 3))[0]
            pb = self.calib.project(self.court.point(b).reshape(1, 3))[0]
            da = M @ np.array([pa[0], pa[1], 1.0])
            db = M @ np.array([pb[0], pb[1], 1.0])
            cv2.line(disp, (int(da[0]), int(da[1])), (int(db[0]), int(db[1])),
                     (255, 180, 0), 1, cv2.LINE_AA)

    def _draw_loupe(self, disp):
        cx, cy = self.cursor
        if self.selected and self.selected in self.points and not self.dragging:
            ix, iy = self.points[self.selected]
        else:
            ix, iy = self.disp_to_img(cx, cy)
        x0, y0 = ix - LOUPE_SPAN, iy - LOUPE_SPAN
        M = np.array([[LOUPE / (2 * LOUPE_SPAN), 0, -x0 * LOUPE / (2 * LOUPE_SPAN)],
                      [0, LOUPE / (2 * LOUPE_SPAN), -y0 * LOUPE / (2 * LOUPE_SPAN)]], float)
        loupe = cv2.warpAffine(self.img, M, (LOUPE, LOUPE))
        # overlay handles + reprojected court in the loupe
        for k, (px, py) in self.points.items():
            lx = (px - x0) * LOUPE / (2 * LOUPE_SPAN)
            ly = (py - y0) * LOUPE / (2 * LOUPE_SPAN)
            if 0 <= lx < LOUPE and 0 <= ly < LOUPE:
                cv2.drawMarker(loupe, (int(lx), int(ly)), (0, 255, 255),
                               cv2.MARKER_CROSS, 14, 1)
        cv2.line(loupe, (LOUPE // 2, 0), (LOUPE // 2, LOUPE), (60, 60, 60), 1)
        cv2.line(loupe, (0, LOUPE // 2), (LOUPE, LOUPE // 2), (60, 60, 60), 1)
        cv2.rectangle(loupe, (0, 0), (LOUPE - 1, LOUPE - 1), (200, 200, 200), 1)
        disp[8:8 + LOUPE, DISP_W - LOUPE - 8:DISP_W - 8] = loupe

    def _panel(self):
        panel = np.full((DISP_H, PANEL_W, 3), 25, np.uint8)
        key = self.targets[self.active]
        placed = set(self.points.keys())
        diag = render_court_diagram(self.court, highlight=key, placed=placed,
                                    size=(PANEL_W - 20, 420))
        panel[10:10 + diag.shape[0], 10:10 + diag.shape[1]] = diag
        y = 10 + diag.shape[0] + 26
        lines = [
            (f"PLACE: {key}", (0, 0, 255)),
            (self.court.landmarks[key].description[:44], (200, 200, 200)),
            (f"placed: {len(self.points)}   zoom: {self.scale:.2f}x", (255, 255, 255)),
        ]
        if self.calib is not None:
            lines.append((f"FIT rms={self.calib.reproj_rms:.2f}px "
                          f"max={self.calib.reproj_max:.2f}px", (0, 255, 255)))
            if self.residuals:
                worst = max(self.residuals, key=self.residuals.get)
                lines.append((f"worst: {worst} {self.residuals[worst]:.1f}px", (0, 180, 255)))
        else:
            lines.append((f"need >=6 pts to fit ({len(self.points)}/6)", (0, 120, 255)))
        lines += [
            ("[ ] target   n next-unplaced", (170, 170, 170)),
            ("wheel zoom  right-drag pan", (170, 170, 170)),
            ("arrows nudge  x delete", (170, 170, 170)),
            ("o overlay  l loupe  s save  ESC", (170, 170, 170)),
        ]
        for i, (txt, col) in enumerate(lines):
            cv2.putText(panel, txt, (12, y + i * 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, col, 1, cv2.LINE_AA)
        return panel


def load_frame(args):
    r = VideoReader(args.video)
    if args.frame is not None:
        idx = args.frame
    else:
        idx = r.time_to_index(args.time)
    frame = r.frame_at_index(idx)
    meta = {"video": args.video, "frame": int(idx), "time": float(idx / r.info.fps)}
    r.close()
    return frame, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--time", type=float, default=None, help="frame time (seconds)")
    g.add_argument("--frame", type=int, default=None, help="frame index")
    ap.add_argument("--out", required=True, help="points json output path")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.time is None and args.frame is None:
        args.time = 0.0

    frame, meta = load_frame(args)
    court = load_court()
    picker = Picker(frame, court, args.out, meta)

    if args.selftest:
        # place a few synthetic points and render one composed frame headlessly
        for k in list(court.keys())[:8]:
            p = court.point(k)
            picker.points[k] = (float(p[0]) * 50 + picker.W / 2,
                                float(-p[1]) * 50 + picker.H / 2)
        picker.refit()
        out = ROOT / "data" / "cache" / "pick_points_selftest.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), picker.render())
        print(f"selftest OK -> {out}")
        return 0

    win = "Shuttlr pick"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, picker.on_mouse)
    while True:
        cv2.imshow(win, picker.render())
        k = cv2.waitKeyEx(20)
        if k == -1:
            continue
        if k in (27,):
            break
        elif k == ord("]"):
            picker.active = (picker.active + 1) % len(picker.targets)
        elif k == ord("["):
            picker.active = (picker.active - 1) % len(picker.targets)
        elif k == ord("n"):
            picker._advance_unplaced()
        elif k in (ord("+"), ord("=")):
            picker._zoom(1.25, DISP_W // 2, DISP_H // 2)
        elif k in (ord("-"), ord("_")):
            picker._zoom(1 / 1.25, DISP_W // 2, DISP_H // 2)
        elif k == 2424832:   # left
            picker.nudge(-1, 0)
        elif k == 2555904:   # right
            picker.nudge(1, 0)
        elif k == 2490368:   # up
            picker.nudge(0, -1)
        elif k == 2621440:   # down
            picker.nudge(0, 1)
        elif k == ord("x"):
            picker.delete_active()
        elif k == ord("o"):
            picker.show_overlay = not picker.show_overlay
        elif k == ord("l"):
            picker.show_loupe = not picker.show_loupe
        elif k == ord("f"):
            picker.refit()
        elif k == ord("s"):
            picker.save()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
