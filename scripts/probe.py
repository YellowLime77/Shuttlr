"""Print metadata for one or more video files.

Usage:
    python scripts/probe.py cam1.mp4 cam2.mp4
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shuttlr.io import probe  # noqa: E402


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1
    for path in argv:
        i = probe(path)
        print(
            f"{i.path}\n"
            f"  {i.width}x{i.height}  fps={i.fps:.4f} ({i.fps_exact})  "
            f"dur={i.duration:.2f}s  frames={i.n_frames}  codec={i.codec}  "
            f"time_base={i.time_base}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
