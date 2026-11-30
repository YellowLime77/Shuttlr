"""Interactive two-pane scrubber to sync two videos by matching shared events.

You scrub each camera to the SAME physical instant (a racket-shuttle contact is
ideal - it's sharp and unambiguous), press 'm' to drop an anchor, then repeat for
another event far away in time. The affine model  t_b = offset + rate * t_a  is
refit live from the anchors, so 2+ anchors spread across the clip recover both the
start offset and any slow clock drift. Press 'w' to save to config/session.yaml.

Run:
    python scripts/sync_gui.py cam1.mp4 cam2.mp4 [--session config/session.yaml]

Controls
--------
  TAB            switch active camera (the one the step keys move)
  <- / -> or , . step active camera by 1 frame   (fine)
  ; / '          step active camera by 1 frame   (alt to arrows)
  [ / ]          step active camera by 10 frames
  9 / 0          step active camera by 100 frames
  - / =          step active camera by 1000 frames
  SPACE          toggle "cam-B follows model" (B auto-jumps to predicted match)
  m              add current (t_a, t_b) as an anchor
  u              undo last anchor
  t              toggle drift fitting (rate) on/off
  w              save session.yaml
  h              toggle help overlay
  ESC / Q        quit
"""
from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttlr.io import VideoReader                      # noqa: E402
from shuttlr.session import CamMeta, Session            # noqa: E402
from shuttlr.sync import fit_affine                     # noqa: E402


class CachedReader:
    """VideoReader wrapper that caches DOWNSCALED display frames by index.

    4K random-access decode is slow (~seconds); caching the small display frames
    makes revisiting/backward-stepping instant, which is what a scrubber needs.
    """

    def __init__(self, path: str, disp_w: int, cache_size: int = 400):
        self.reader = VideoReader(path)
        self.disp_w = disp_w
        self.cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self.cache_size = cache_size
        self.n = self.reader.info.n_frames
        self.fps = self.reader.info.fps

    def get(self, index: int) -> np.ndarray:
        index = max(0, min(index, self.n - 1))
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        frame = self.reader.frame_at_index(index)
        h, w = frame.shape[:2]
        disp = cv2.resize(frame, (self.disp_w, int(round(h * self.disp_w / w))))
        self.cache[index] = disp
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return disp


def draw_panel(imgA, imgB, state) -> np.ndarray:
    pane_h = max(imgA.shape[0], imgB.shape[0])
    canvas_w = imgA.shape[1] + imgB.shape[1]
    top = np.zeros((pane_h, canvas_w, 3), np.uint8)
    top[: imgA.shape[0], : imgA.shape[1]] = imgA
    top[: imgB.shape[0], imgA.shape[1]:] = imgB

    green, yellow, red, white = (0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 255, 255)
    actA = state["active"] == "A"
    cv2.putText(top, f"cam1 (A){'  <ACTIVE>' if actA else ''}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, green if actA else white, 2)
    cv2.putText(top, f"f={state['ia']}  t={state['ia']/state['fpsA']:.3f}s", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, white, 2)
    xB = imgA.shape[1] + 10
    cv2.putText(top, f"cam2 (B){'  <ACTIVE>' if not actA else ''}", (xB, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, green if not actA else white, 2)
    cv2.putText(top, f"f={state['ib']}  t={state['ib']/state['fpsB']:.3f}s", (xB, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, white, 2)

    # info bar
    bar = np.zeros((160, canvas_w, 3), np.uint8)
    lines = []
    fit = state["fit"]
    if fit is not None:
        lines.append(("FIT: " + fit.summary(), yellow))
    else:
        lines.append(("FIT: (need >=1 anchor)", red))
    lines.append((f"anchors: {len(state['anchors'])}   "
                  f"B-follows-model: {'ON' if state['follow'] else 'off'}   "
                  f"drift-fit: {'ON' if state['fit_rate'] else 'off'}", white))
    if state["anchors"]:
        preview = "  ".join(f"({a:.2f},{b:.2f})" for a, b in state["anchors"][-4:])
        lines.append((f"last anchors (t_a,t_b): {preview}", white))
    if state["follow"] and fit is not None:
        pred_b = fit.offset + fit.rate * (state["ia"] / state["fpsA"])
        lines.append((f"model predicts cam2 t={pred_b:.3f}s  "
                      f"(delta {state['ib']/state['fpsB']-pred_b:+.3f}s)", green))
    lines.append(("keys: TAB switch  ,/. or <-/-> step  [ ] x10  9/0 x100  -/= x1000  "
                  "SPACE follow  m anchor  u undo  t drift  w save  h help  ESC quit", white))
    for i, (txt, col) in enumerate(lines):
        cv2.putText(bar, txt, (10, 26 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)
    return np.vstack([top, bar])


def refit(state):
    if state["anchors"]:
        state["fit"] = fit_affine(state["anchors"], fit_rate=state["fit_rate"])
    else:
        state["fit"] = None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cam_a")
    ap.add_argument("cam_b")
    ap.add_argument("--session", default=str(ROOT / "config" / "session.yaml"))
    ap.add_argument("--proxy-a", default=None, help="low-res proxy for cam A display")
    ap.add_argument("--proxy-b", default=None, help="low-res proxy for cam B display")
    ap.add_argument("--no-proxy", action="store_true", help="force full-res (slow on 4K)")
    ap.add_argument("--width", type=int, default=900, help="per-pane display width")
    ap.add_argument("--start-a", type=int, default=None, help="initial cam-A frame")
    ap.add_argument("--selftest", action="store_true",
                    help="render one frame to scratch and exit (no window)")
    args = ap.parse_args()

    def resolve(src, explicit):
        if args.no_proxy:
            return src
        if explicit:
            return explicit
        auto = ROOT / "data" / "cache" / f"proxy_{Path(src).stem}.mp4"
        if auto.exists():
            print(f"using proxy for {Path(src).name}: {auto.name}")
            return str(auto)
        print(f"NOTE: no proxy for {Path(src).name} — 4K scrubbing will be slow. "
              f"Run: python scripts/make_proxy.py {src}")
        return src

    A = CachedReader(resolve(args.cam_a, args.proxy_a), args.width)
    B = CachedReader(resolve(args.cam_b, args.proxy_b), args.width)

    # Seed from existing session if present.
    ia = args.start_a if args.start_a is not None else A.n // 2
    ib = B.n // 2
    anchors: list[tuple[float, float]] = []
    fit_rate = True
    sess_path = Path(args.session)
    if sess_path.exists():
        try:
            prev = Session.load(sess_path)
            anchors = [tuple(x) for x in prev.anchors]
            if prev.offset or prev.rate != 1.0:
                ib = int(round((prev.offset + prev.rate * (ia / A.fps)) * B.fps))
        except Exception:
            pass

    state = {
        "active": "A", "ia": ia, "ib": max(0, min(ib, B.n - 1)),
        "fpsA": A.fps, "fpsB": B.fps, "anchors": anchors,
        "follow": len(anchors) > 0, "fit_rate": fit_rate, "fit": None,
    }
    refit(state)

    def compose():
        imgA = A.get(state["ia"])
        imgB = B.get(state["ib"])
        return draw_panel(imgA, imgB, state)

    if args.selftest:
        out = ROOT / "data" / "cache" / "sync_gui_selftest.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), compose())
        print(f"selftest OK -> {out}  (A.n={A.n} B.n={B.n})")
        return 0

    win = "Shuttlr sync"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def step(delta: int):
        key = "ia" if state["active"] == "A" else "ib"
        n = A.n if state["active"] == "A" else B.n
        state[key] = max(0, min(state[key] + delta, n - 1))
        if state["follow"] and state["fit"] is not None and state["active"] == "A":
            pred = state["fit"].offset + state["fit"].rate * (state["ia"] / A.fps)
            state["ib"] = max(0, min(int(round(pred * B.fps)), B.n - 1))

    while True:
        cv2.imshow(win, compose())
        k = cv2.waitKeyEx(0)
        if k in (27, ord("Q")):
            break
        elif k == 9:  # TAB
            state["active"] = "B" if state["active"] == "A" else "A"
        elif k in (2424832, ord(","), ord(";")):      # left / , / ;
            step(-1)
        elif k in (2555904, ord("."), ord("'")):      # right / . / '
            step(1)
        elif k == ord("["):
            step(-10)
        elif k == ord("]"):
            step(10)
        elif k == ord("9"):
            step(-100)
        elif k == ord("0"):
            step(100)
        elif k == ord("-"):
            step(-1000)
        elif k == ord("="):
            step(1000)
        elif k == ord(" "):
            state["follow"] = not state["follow"]
        elif k == ord("m"):
            ta, tb = state["ia"] / A.fps, state["ib"] / B.fps
            state["anchors"].append((ta, tb))
            refit(state)
            state["follow"] = True
            print(f"anchor #{len(state['anchors'])}: t_a={ta:.3f} t_b={tb:.3f}  "
                  + (state["fit"].summary() if state["fit"] else ""))
        elif k == ord("u"):
            if state["anchors"]:
                state["anchors"].pop()
                refit(state)
        elif k == ord("t"):
            state["fit_rate"] = not state["fit_rate"]
            refit(state)
        elif k == ord("w"):
            if state["fit"] is None:
                print("cannot save: no anchors yet")
                continue
            sess = Session(
                cam_a=CamMeta.from_probe(args.cam_a),
                cam_b=CamMeta.from_probe(args.cam_b),
                offset=state["fit"].offset, rate=state["fit"].rate,
                sync_confidence=1.0,
                anchors=[[a, b] for a, b in state["anchors"]],
            )
            sess.save(sess_path)
            print(f"saved {sess_path}: {state['fit'].summary()}")

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
