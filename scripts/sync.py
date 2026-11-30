"""Estimate audio sync offset for a video pair and write config/session.yaml.

Usage:
    python scripts/sync.py cam1.mp4 cam2.mp4 [--out config/session.yaml]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttlr.session import CamMeta, Session          # noqa: E402
from shuttlr.sync import audio_sync                    # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cam_a")
    ap.add_argument("cam_b")
    ap.add_argument("--out", default=str(ROOT / "config" / "session.yaml"))
    ap.add_argument("--ffmpeg", default=None, help="path to ffmpeg if not on PATH")
    ap.add_argument("--max-offset", type=float, default=None)
    args = ap.parse_args()

    if args.ffmpeg:
        audio_sync.FFMPEG = args.ffmpeg

    print("Estimating audio offset (onset-envelope cross-correlation)...")
    cache = ROOT / "data" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    res = audio_sync.estimate_offset(
        args.cam_a, args.cam_b, max_offset=args.max_offset, wav_dir=cache
    )
    print(f"  offset = {res.offset:+.3f}s  (t_b = t_a + offset)")
    print(f"  confidence = {res.confidence:.3f}  peak_ratio = {res.peak_ratio:.2f}")
    if res.peak_ratio < 1.5:
        print("  WARNING: weak/ambiguous peak; verify with a visible shared event.")

    sess = Session(
        cam_a=CamMeta.from_probe(args.cam_a),
        cam_b=CamMeta.from_probe(args.cam_b),
        offset=res.offset,
        sync_confidence=res.confidence,
    )
    ov = sess.sync_model().overlap_a()
    print(f"  overlap (cam-A clock): {ov[0]:.2f}s -> {ov[1]:.2f}s")
    sess.save(args.out)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
