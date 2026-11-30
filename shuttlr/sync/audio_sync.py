"""Temporal synchronization of two videos via audio.

The two cameras record the same acoustic events (racket hits, voices, ambient
noise), so their audio lets us recover the global time offset between them without
any manual clicking. Raw waveforms from two different microphones/positions do not
correlate well (different room response, speed-of-sound delay), so we correlate the
**amplitude envelope** instead: sharp shared transients (hits) dominate the envelope
and align cleanly.

Offset convention
-----------------
`offset` (a.k.a. delta) is defined so that an event occurring at time ``t`` in
camera A occurs at time ``t + offset`` in camera B::

    t_B = t_A + offset

So downstream: ``frameB = round((t_A + offset) * fpsB)`` for the cam-B frame that
is simultaneous with cam-A time ``t_A``.
"""
from __future__ import annotations

import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, correlate, correlation_lags, sosfilt


# ffmpeg is on PATH in this environment; allow override.
FFMPEG = "ffmpeg"


def extract_audio(path: str | Path, sr: int = 8000, out_wav: str | Path | None = None) -> np.ndarray:
    """Decode a video's audio to a mono float32 waveform at sample rate `sr`.

    Uses ffmpeg to write a temporary 16-bit PCM WAV, then loads it. Returns a 1-D
    float32 array in [-1, 1].
    """
    path = Path(path)
    if out_wav is None:
        out_wav = path.with_suffix(".sync.wav")
    out_wav = Path(out_wav)

    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sr),
        "-c:a", "pcm_s16le", str(out_wav),
    ]
    subprocess.run(cmd, check=True)

    with wave.open(str(out_wav), "rb") as w:
        n = w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return x


def amplitude_envelope(x: np.ndarray, sr: int, hop: float = 0.01) -> tuple[np.ndarray, float]:
    """Short-time energy envelope of a waveform.

    Returns (envelope, env_sr) where `env_sr` is the envelope sample rate in Hz
    (1/hop). The envelope is log-compressed and mean-removed so cross-correlation
    keys on transients rather than absolute loudness.
    """
    hop_n = max(1, int(round(hop * sr)))
    n_frames = len(x) // hop_n
    if n_frames == 0:
        return np.zeros(0, np.float32), 1.0 / hop
    trimmed = x[: n_frames * hop_n].reshape(n_frames, hop_n)
    energy = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)
    env = np.log1p(energy)
    env = env - env.mean()
    return env.astype(np.float32), 1.0 / hop


def onset_envelope(
    x: np.ndarray,
    sr: int,
    hop: float = 0.005,
    band: tuple[float, float] = (800.0, 3800.0),
) -> tuple[np.ndarray, float]:
    """Onset-strength envelope emphasizing sharp shared transients (racket hits).

    Band-passes the waveform to the "crack" band, takes short-time log-energy, then
    a half-wave-rectified time derivative so only attacks (rising energy) survive.
    This gives a far sharper cross-correlation peak than raw energy because it keys
    on the impulsive events both cameras share rather than diffuse ambient noise.
    Verified on the reference footage: top correlation peaks cluster within ~50 ms.
    """
    nyq = sr / 2.0
    hi = min(band[1], nyq * 0.98)
    sos = butter(4, [band[0], hi], btype="band", fs=sr, output="sos")
    xf = sosfilt(sos, x)
    hop_n = max(1, int(round(hop * sr)))
    n_frames = len(xf) // hop_n
    if n_frames == 0:
        return np.zeros(0, np.float32), 1.0 / hop
    energy = np.sqrt(np.mean(xf[: n_frames * hop_n].reshape(n_frames, hop_n) ** 2, axis=1) + 1e-12)
    loge = np.log1p(energy)
    onset = np.diff(loge, prepend=loge[0])
    onset[onset < 0] = 0.0
    onset = onset - onset.mean()
    return onset.astype(np.float32), 1.0 / hop


@dataclass
class AudioSyncResult:
    offset: float          # seconds; t_B = t_A + offset
    confidence: float      # normalized peak correlation in [0, 1]
    env_sr: float          # envelope sample rate used
    peak_ratio: float      # peak / 2nd-strongest-local-peak (unimodality check)

    def to_dict(self) -> dict:
        return {
            "offset_seconds": round(float(self.offset), 5),
            "confidence": round(float(self.confidence), 4),
            "env_sr": float(self.env_sr),
            "peak_ratio": round(float(self.peak_ratio), 3),
        }


def _normalized_xcorr(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cross-correlation of a and b normalized to [-1, 1], with the lag axis.

    corr[k] measures similarity when `a` is delayed by lags[k] samples relative to
    `b` (positive lag => a lags b).
    """
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    corr = correlate(a, b, mode="full", method="fft")
    lags = correlation_lags(len(a), len(b), mode="full")
    corr = corr / max(len(a), len(b))
    return corr, lags


def estimate_offset(
    path_a: str | Path,
    path_b: str | Path,
    sr: int = 8000,
    hop: float = 0.005,
    max_offset: float | None = None,
    method: str = "onset",
    wav_dir: str | Path | None = None,
) -> AudioSyncResult:
    """Estimate the time offset between two videos from their audio.

    `method`: "onset" (default; band-passed onset strength, sharp peak on racket
    hits) or "energy" (raw log-energy envelope). `max_offset` (seconds), if given,
    restricts the search window. `wav_dir` controls where temp WAVs are written.
    """
    def _wav(p):
        if wav_dir is None:
            return None
        return Path(wav_dir) / (Path(p).stem + ".sync.wav")

    xa = extract_audio(path_a, sr=sr, out_wav=_wav(path_a))
    xb = extract_audio(path_b, sr=sr, out_wav=_wav(path_b))
    env_fn = onset_envelope if method == "onset" else amplitude_envelope
    env_a, env_sr = env_fn(xa, sr, hop)
    env_b, _ = env_fn(xb, sr, hop)

    corr, lags = _normalized_xcorr(env_a, env_b)

    if max_offset is not None:
        lag_limit = int(round(max_offset * env_sr))
        mask = np.abs(lags) <= lag_limit
        corr = np.where(mask, corr, -np.inf)

    best = int(np.argmax(corr))
    best_lag = lags[best]
    peak = float(corr[best])
    offset = best_lag / env_sr  # a (=A) lags b (=B) by best_lag => t_B = t_A + offset

    # Unimodality check: compare peak to the strongest value outside a small window.
    guard = int(round(0.25 * env_sr))  # 250 ms guard band
    lo, hi = max(0, best - guard), min(len(corr), best + guard + 1)
    masked = corr.copy()
    masked[lo:hi] = -np.inf
    finite = masked[np.isfinite(masked)]
    second = float(np.max(finite)) if finite.size else 0.0
    peak_ratio = peak / (abs(second) + 1e-6)

    return AudioSyncResult(
        offset=float(offset), confidence=float(max(0.0, peak)),
        env_sr=float(env_sr), peak_ratio=float(peak_ratio),
    )
