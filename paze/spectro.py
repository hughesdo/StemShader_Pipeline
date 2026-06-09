"""Per-stem audio-texture analysis for the sprite shaders.

The four sprite shaders (`Sprites/*.glsl`) were authored against a Shadertoy /
Web-Audio ``iChannel0`` audio texture: a 512-bin frequency spectrum laid out
along x, read from the frequency row. To make those shaders behave the way their
authors intended, we emulate the Web Audio ``AnalyserNode`` here:

* ``fftSize = 1024``  ->  ``frequencyBinCount = 512`` linear bins (0..Nyquist).
* Blackman window (AnalyserNode's default).
* one-pole magnitude smoothing (``smoothingTimeConstant``, default 0.8).
* magnitude -> dB, then ``[minDecibels, maxDecibels]`` (default -100..-30 dB)
  mapped to 0..1 -- exactly what ``getByteFrequencyData()/255`` produces.

Output is ``spectra`` of shape ``[n_stems, frames, 512]`` in 0..1, which the
renderer uploads (one frame's row) as the ``iChannel0`` texture each frame.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

N_FFT = 1024            # Web Audio fftSize
N_BINS = N_FFT // 2     # 512 frequency bins


def _framed_view(x: np.ndarray, starts: np.ndarray, n: int) -> np.ndarray:
    """[frames, n] view of windows starting at ``starts`` into padded ``x``."""
    idx = starts[:, None] + np.arange(n)[None, :]
    return x[idx]


def analyze_spectra(
    stems: np.ndarray,
    sr: int,
    fps: float = 30.0,
    n_fft: int = N_FFT,
    min_db: float = -100.0,
    max_db: float = -30.0,
    smoothing: float = 0.8,
):
    """Analyze ``stems`` ([n_stems, channels, samples]) into per-frame spectra.

    Returns ``(spectra, frames, info)`` where ``spectra`` is float32
    ``[n_stems, frames, n_bins]`` in 0..1.
    """
    n_stems, channels, n_samples = stems.shape
    n_bins = n_fft // 2
    hop = sr / float(fps)
    frames = int(math.floor((n_samples - 1) / hop)) + 1
    duration = n_samples / sr

    mono = stems.mean(axis=1)  # [n_stems, n_samples]
    window = np.blackman(n_fft).astype(np.float32)
    # Web Audio normalizes the FFT magnitude by fftSize.
    norm = 1.0 / float(n_fft)
    centers = np.round(np.arange(frames) * hop).astype(np.int64)
    eps = 1e-10

    spectra = np.zeros((n_stems, frames, n_bins), dtype=np.float32)

    for s in range(n_stems):
        sig = mono[s].astype(np.float32)
        pad = n_fft
        xpad = np.pad(sig, (pad, pad))
        starts = centers + pad - n_fft // 2  # centered windows
        win = _framed_view(xpad, starts, n_fft) * window[None, :]  # [frames, n_fft]

        spec = np.fft.rfft(win, axis=1)
        mag = np.abs(spec)[:, :n_bins] * norm  # [frames, n_bins]

        # One-pole magnitude smoothing across time (AnalyserNode behaviour):
        #   X[t] = tau * X[t-1] + (1 - tau) * |FFT|[t]
        tau = float(np.clip(smoothing, 0.0, 0.99))
        if tau > 0.0:
            mag = lfilter([1.0 - tau], [1.0, -tau], mag, axis=0)

        db = 20.0 * np.log10(mag + eps)
        val = np.clip((db - min_db) / max(max_db - min_db, 1e-6), 0.0, 1.0)
        spectra[s] = val.astype(np.float32)

    info = {
        "frames": int(frames),
        "fps": float(fps),
        "n_stems": int(n_stems),
        "n_bins": int(n_bins),
        "n_fft": int(n_fft),
        "samplerate": int(sr),
        "duration": float(duration),
        "min_db": float(min_db),
        "max_db": float(max_db),
        "smoothing": float(smoothing),
    }
    return spectra, frames, info


def compute_waveform(
    signal: np.ndarray,
    sr: int,
    fps: float,
    n_out: int = 512,
    win: int = 512,
) -> np.ndarray:
    """Per-frame time-domain waveform for the Waveform shader's audio texture.

    Returns ``wave[frames, n_out]`` in 0..1 with **0.5 = silence** (the Shadertoy
    waveform-row convention). Each frame is a short oscilloscope snapshot of
    ``win`` samples centred on the frame, decimated to ``n_out`` and globally
    peak-normalised so the whole line moves (not just one side).
    """
    sig = np.asarray(signal, dtype=np.float32)
    if sig.ndim > 1:
        sig = sig.mean(axis=0)
    hop = sr / float(fps)
    frames = int(math.floor((len(sig) - 1) / hop)) + 1
    centers = np.round(np.arange(frames) * hop).astype(np.int64)

    peak = float(np.percentile(np.abs(sig), 99.9))
    if peak <= 1e-6:
        peak = 1.0

    pad = win
    xpad = np.pad(sig, (pad, pad))
    starts = centers + pad - win // 2
    frame_win = _framed_view(xpad, starts, win)          # [frames, win]
    if win != n_out:                                     # decimate by avg-pool
        k = win // n_out
        frame_win = frame_win[:, : k * n_out].reshape(frames, n_out, k).mean(axis=2)
    s = np.clip(frame_win / peak, -1.0, 1.0)
    return (0.5 + 0.5 * s).astype(np.float32)            # 0..1, 0.5 = midpoint


def stem_presence(spectrum: np.ndarray, attack: float = 0.4, release: float = 0.92) -> np.ndarray:
    """Per-frame loudness envelope (0..1) of one stem, for silence-driven
    shrinking. ``spectrum`` is ``[frames, n_bins]`` (0..1). Returns ``[frames]``.

    The raw per-frame mean energy is normalised by a high percentile, then given
    a fast attack / slow release so orbs shrink as a stem fades to silence and
    grow back promptly when it returns.
    """
    raw = spectrum.mean(axis=1)
    ref = float(np.percentile(raw, 92))
    norm = np.clip(raw / max(ref, 1e-6), 0.0, 1.0)
    env = np.empty_like(norm)
    prev = 0.0
    for i, v in enumerate(norm):
        coeff = attack if v > prev else release
        prev = coeff * prev + (1.0 - coeff) * v
        env[i] = prev
    return env.astype(np.float32)


def save_spectra(spectra: np.ndarray, stem_names: list[str], out_dir: str | Path) -> Path:
    """Cache spectra to a single ``.npz`` for reuse and write per-stem PNG
    spectrograms (bins as rows, frames as columns) for human inspection."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / "spectra.npz"
    np.savez_compressed(npz, spectra=spectra, stem_names=np.array(stem_names))

    try:
        from PIL import Image
        for s, name in enumerate(stem_names):
            # [frames, bins] -> image with low freqs at the bottom
            img = np.flipud(spectra[s].T)  # [bins, frames]
            u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(u8, "L").save(out_dir / f"spectrogram_{name}.png")
    except Exception as exc:  # noqa: BLE001
        print(f"[spectro] spectrogram PNG skipped ({exc})")

    print(f"[spectro] cached spectra -> {npz}")
    return npz


def load_spectra(out_dir: str | Path):
    """Load cached spectra written by :func:`save_spectra`. Returns
    ``(spectra, stem_names)`` or ``None`` if the cache is absent."""
    npz = Path(out_dir) / "spectra.npz"
    if not npz.exists():
        return None
    data = np.load(npz, allow_pickle=True)
    return data["spectra"], [str(x) for x in data["stem_names"]]
