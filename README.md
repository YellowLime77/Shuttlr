<img src="docs/shuttle.png" align="right" width="128" alt="">

# shuttlr

the greatest thing since ~sliced bread~ hawkeye

![python 3.10](https://img.shields.io/badge/python-3.10-ffce74?style=flat-square&labelColor=111614)
![shuttle tracking: TrackNetV3](https://img.shields.io/badge/shuttle-TrackNetV3-63a2da?style=flat-square&labelColor=111614)
![pose: YOLO11](https://img.shields.io/badge/pose-YOLO11-68c874?style=flat-square&labelColor=111614)
![needs ffmpeg](https://img.shields.io/badge/needs-ffmpeg-8ea099?style=flat-square&labelColor=111614)
![fitted terminal velocity 6.5 m/s, real shuttlecocks about 6.7](https://img.shields.io/badge/terminal_velocity-6.5_m%2Fs_%28real_%E2%89%886.7%29-f0714d?style=flat-square&labelColor=111614)

<br clear="right">

![A reconstructed rally replaying in Shuttlr's 3D viewer. The shuttle flies its measured path over the court while the shot list highlights each lift, drive, clear and smash with its speed and in/out call.](docs/rally.gif)

<sub>rally 1 of the test footage, rebuilt from two phones: 7 shots, top speed 65 m/s, 5 in and 2 out.</sub>

Shuttlr takes two phone videos of the same badminton court and rebuilds the game in
metres: a reconstructed court, the shuttle's 3D flight path, a type and speed for
every shot, in/out calls, both players' 3D pose and a rally-by-rally score.

The two videos don't have to match. Resolution, frame rate, codec, length and start
time can all differ, and nothing is tuned to a particular camera.

Nobody tells the optimizer how much drag a shuttlecock has. It works the drag out from
the footage, shot by shot, and the terminal speed that falls out is 6.5 m/s. Real
shuttlecocks fall at about 6.7.

---

## how it works

```
two videos
  ├─ sync      affine t_b = offset + rate·t_a, from manual anchors (audio is
  │            unreliable in a busy hall — many courts, phone-mic AGC)
  ├─ calibrate PnP + bundle-adjust per camera against the known court
  ├─ shuttle   TrackNetV3 on a court crop (excludes neighbouring courts, and
  │            raises the shuttle's resolution in the 4K view)
  ├─ fuse      keep the camera-A/B blob pair whose rays actually intersect
  │            inside the court — geometry resolves which shuttle is ours
  ├─ physics   fit dv/dt = −g·ẑ − k|v|v per shot, drag k free per shot
  ├─ segment   hits = reversals along the court axis; consecutive same-direction
  │            shots are impossible in singles, so they're merged and refit
  └─ analyse   shot type, in/out, rally boundaries, rally scoring
```

---

## install

Uses the in-repo `.venv` (Python 3.10). `ffmpeg`/`ffprobe` must be on PATH.

```
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
.venv\Scripts\python.exe -m pip install -e .[ml]
```

Shuttle weights: TrackNetV3 checkpoints in `models/ckpts/` (repo vendored in
`third_party/TrackNetV3`). Pose weights download automatically on first run.

---

## setup (once per pair of videos)

Everything downstream reads `config/session.yaml` and `config/calib_camN.json`.

### 1. make proxies
720p copies so scrubbing 4K isn't painful. Frame timing is preserved, so anything
measured on a proxy is exact for the original.
```
.venv\Scripts\python.exe scripts\make_proxy.py cam1.mp4 cam2.mp4
```

### 2. sync the cameras
```
.venv\Scripts\python.exe scripts\sync_gui.py cam1.mp4 cam2.mp4
```
Scrub **cam1** to a sharp racket-shuttle contact → `TAB` → scrub **cam2** to the
same contact → `m` to drop an anchor. Turn on `SPACE` (cam2 follows the model), then
add a second anchor **near the end**. Two anchors far apart are what pin down clock
drift between the phones. `w` saves.

*Aim for: anchor residual under one frame (~17 ms).*

### 3. calibrate each camera
```
.venv\Scripts\python.exe scripts\pick_points.py cam1.mp4 --time 400 --out config\points_cam1.json
.venv\Scripts\python.exe scripts\pick_points.py cam2.mp4 --time 364 --out config\points_cam2.json
```
Place labelled court landmarks as draggable handles: wheel to zoom, drag to
position, arrow keys to nudge a quarter-pixel, magnifier loupe for the final
pixel. The panel shows which landmark to place and the live reprojection error, so
you can watch the fit tighten. `s` saves points **and** calibration.

Two tips that matter:
- **Always include the net-post tops.** They're the only out-of-plane points, and
  they're what fix vertical scale. Without them heights are unconstrained.
- **Pick a frame where players aren't standing on the lines.** Occluded landmarks
  were the single biggest source of error in testing.

Then record the calibrations in the session:
```
.venv\Scripts\python.exe scripts\calibrate.py config\points_cam1.json --session config\session.yaml --cam a
.venv\Scripts\python.exe scripts\calibrate.py config\points_cam2.json --session config\session.yaml --cam b
```

---

## analysis (per rally or span)

### find where the rallies are
Cheap single-camera scan of shuttle visibility:
```
.venv\Scripts\python.exe scripts\track_shuttle.py cam1.mp4 --start 388 --end 424 ^
  --calib config\calib_cam1.json --out data\cache\scan
```

### reconstruct the shuttle in 3D
```
.venv\Scripts\python.exe scripts\reconstruct_shuttle.py --session config\session.yaml ^
  --start 398 --end 411 --out data\cache\rally --fit
```
Prints a per-shot table and writes `rally.npz` (3D track) + `rally.png` (3D / top /
side views with fitted arcs and shot labels). Add `--serve-start` if the window
begins at a serve.

### rallies and score
```
.venv\Scripts\python.exe scripts\score_match.py --npz data\cache\rally.npz ^
  --first-server south --csv data\cache\score.csv
```

### 3D player pose
```
.venv\Scripts\python.exe scripts\track_pose.py --session config\session.yaml ^
  --start 404 --end 406 --step 2 --out data\cache\pose
```

### interactive 3D viewer
```
.venv\Scripts\python.exe scripts\build_rally_demo.py --npz data\cache\rally.npz ^
  --out demo.html --title "Rally 1"
```
One self-contained HTML file (the GIF at the top is one of these): orbit the court,
watch the shuttle fly its real path, click any shot.

---

## how much to trust it

```
.venv\Scripts\python.exe scripts\accuracy_report.py --session config\session.yaml ^
  --track data\cache\rally.npz --pose data\cache\pose.npz
```

Every stage is graded against something **independently known** rather than against
itself, so the report tells you how much to trust the output:

| Stage | Checked against | Good |
|---|---|---|
| Calibration | regulation court dimensions | reprojection ≤ 2 px |
| Height accuracy | net-post tops are 1.550 m | within 30 mm |
| Sync | your matched contact events | < 1 frame (17 ms) |
| Triangulation | known landmark positions | ≤ 50 mm mean |
| Flight physics | how well drag explains the arc | ≤ 100 mm RMS |
| **Terminal speed** | **real shuttlecocks fall at ~6.7 m/s** | within 1.5 m/s |
| Shot speed | record smash is 137 m/s | nothing above |
| Rules | singles hitters **must** alternate | zero violations |
| Pose | human anatomy (limb lengths) | upper arm ~0.30 m |

The terminal-speed check is the strongest one, because the drag behind it is
recovered from your video alone.

### reference results on the test footage

```
[PASS] cam1 reprojection RMS       1.81 px
[WARN] cam2 reprojection RMS       5.42 px
[PASS] court landmark 3D error     34 mm mean
[PASS] post height (true 1.550)    1.554 m
[PASS] sync residual               2.3 ms  (0.14 frames)
[PASS] in-play track coverage      65%
[PASS] flight fit RMS (median)     66 mm
[PASS] fitted terminal speed       6.5 m/s   (real ~6.7)
[PASS] pose limb lengths           anatomical
[FAIL] rallies decided confidently 0/1
```

### known limits (read these before trusting a score)

- **Track coverage is ~65% during play.** The missing frames are genuine occlusion
  (shuttle behind a player, at the instant of contact, or blurred beyond
  recognition). Tuning won't fix it: relaxing the matching gate from 4 px to
  30 px recovers only ~7% more points. Trajectories survive anyway, because the
  drag model interpolates the gaps and still fits at 66 mm.
- **Scoring is semi-automatic and says so.** A rally is flagged `!review` when the
  deciding shot's fit is poor, the landing is within 20 cm of a line (landings are
  extrapolated, not observed), the hitters don't alternate, or the rally is a single
  stray shot. Trust `high`, check the rest.
- **Shot-type thresholds are heuristics.** Clear/drive/smash separate cleanly; the
  slow shots (drop vs net vs lift) blur into each other.
- **cam2's calibration is the weakest link** (5.4 px). Re-picking its occluded
  short-service-line points on a clean frame is the cheapest available accuracy win.

---

## utilities

- `scripts/probe.py cam1.mp4 cam2.mp4` — video metadata
- `scripts/verify_geometry.py` — calibration overlay + 3D court error
- `scripts/sync.py` — audio coarse sync (unreliable here; prefer the GUI)
- `tests/test_geometry_synthetic.py` — calibration/triangulation vs known truth
- `tests/test_trajectory_physics.py` — drag fit, gap interpolation, landing
