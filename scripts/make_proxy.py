"""Generate low-resolution proxy videos for fast scrubbing.

4K HEVC is very slow to random-access decode (seconds per seek), which makes the
sync scrubber feel frozen. A 720p H.264 proxy with a short GOP decodes ~30x faster
and seeks almost instantly. Frame timing is preserved (``-fps_mode passthrough``)
so frame indices and times map 1:1 to the original -> the sync offset computed on
proxies is identical to the originals.

Usage:
    python scripts/make_proxy.py cam1.mp4 cam2.mp4 [--height 720] [--ffmpeg PATH]
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shuttlr.io import probe  # noqa: E402


def proxy_path(src: str) -> Path:
    return ROOT / "data" / "cache" / f"proxy_{Path(src).stem}.mp4"


def make(src: str, height: int, ffmpeg: str) -> Path:
    out = proxy_path(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-stats",
        "-i", src,
        "-vf", f"scale=-2:{height}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-g", "60", "-fps_mode", "passthrough", "-an",
        str(out),
    ]
    print(f"transcoding {src} -> {out} ({height}p)...")
    subprocess.run(cmd, check=True)
    a, b = probe(src), probe(out)
    tag = "OK" if abs(a.n_frames - b.n_frames) <= 2 else "WARNING frame-count mismatch"
    print(f"  original frames={a.n_frames}  proxy frames={b.n_frames}  [{tag}]")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args()
    for v in args.videos:
        make(v, args.height, args.ffmpeg)
    print("done. sync_gui.py will auto-detect these proxies.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
