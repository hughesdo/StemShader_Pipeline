"""Per-stem spectral analysis.

For every video frame and every stem we compute the energy in three frequency
bands (bass / mid / treble) and map them to (R, G, B) in 0..1 -- exactly the
scheme described: red=bass, green=mid, blue=treble.

Design notes
------------
* A Hann-windowed FFT is taken per frame, batched across all frames with stride
  tricks for speed.
* Each (stem, band) channel is normalized across the whole track using robust
  percentiles, so every color channel uses its full dynamic range and all three
  bands stay visible (bass would otherwise dominate and treble would be black).
* A broadband "gate" derived from the stem's RMS pulls a channel to black when
  the stem is actually silent, so we never light up on the noise floor.
* A perceptual gamma is applied last.
"""

from __future__ import annotations

import numpy as np

DEFAULT_BANDS = [
    ("bass", 20.0, 250.0),
    ("mid", 250.0, 4000.0),
    ("treble", 4000.0, 20000.0),
]


def _framed_view(x: np.ndarray, starts: np.ndarray, n: int) -> np.ndarray:
    """Return a [frames, n] view of windows starting at ``starts`` (padded x)."""
    idx = starts[:, None] + np.arange(n)[None, :]
    return x[idx]


def analyze_stems(
    stems: np.ndarray,
    sr: int,
    fps: float = 60.0,
    n_fft: int = 4096,
    bands=DEFAULT_BANDS,
    pct_lo: float = 12.0,
    pct_hi: float = 99.0,
    gate_lo: float = 8.0,
    gate_hi: float = 98.0,
    gamma: float = 0.7,
    smooth: float = 0.0,
):
    """Analyze ``stems`` ([n_stems, channels, samples]) into per-frame colors.

    Returns ``(data, frames, info)`` where ``data`` is float32
    ``[frames, n_stems, 3]`` in 0..1 and ``info`` is a metadata dict.
    """
    n_stems, channels, n_samples = stems.shape
    hop = sr / float(fps)
    frames = int(np.floor((n_samples - 1) / hop)) + 1
    duration = n_samples / sr

    # Mono downmix per stem.
    mono = stems.mean(axis=1)  # [n_stems, n_samples]

    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    band_masks = [
        (freqs >= lo) & (freqs < min(hi, sr / 2.0)) for (_, lo, hi) in bands
    ]
    n_bands = len(bands)

    centers = np.round(np.arange(frames) * hop).astype(np.int64)

    eps = 1e-10
    data = np.zeros((frames, n_stems, n_bands), dtype=np.float32)

    for s in range(n_stems):
        sig = mono[s]
        pad = n_fft
        xpad = np.pad(sig, (pad, pad)).astype(np.float32)
        starts = centers + pad - n_fft // 2  # window start in padded coords
        win = _framed_view(xpad, starts, n_fft)  # [frames, n_fft]
        win = win * window[None, :]

        # broadband RMS gate (time domain, pre-window energy proxy).
        rms = np.sqrt(np.mean(win * win, axis=1) + eps)

        spec = np.fft.rfft(win, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2)  # [frames, n_freq]

        amp = np.empty((frames, n_bands), dtype=np.float64)
        for b, mask in enumerate(band_masks):
            amp[:, b] = np.sqrt(power[:, mask].sum(axis=1) + eps)

        amp_db = 20.0 * np.log10(amp + eps)
        rms_db = 20.0 * np.log10(rms + eps)

        # Per-band normalization.
        norm = np.empty_like(amp_db)
        for b in range(n_bands):
            lo = np.percentile(amp_db[:, b], pct_lo)
            hi = np.percentile(amp_db[:, b], pct_hi)
            norm[:, b] = np.clip((amp_db[:, b] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

        # Broadband gate.
        glo = np.percentile(rms_db, gate_lo)
        ghi = np.percentile(rms_db, gate_hi)
        gate = np.clip((rms_db - glo) / max(ghi - glo, 1e-6), 0.0, 1.0)

        val = norm * gate[:, None]
        val = np.power(val, gamma)
        data[:, s, :] = val.astype(np.float32)

    if smooth and smooth > 0.0:
        data = _smooth(data, smooth)

    info = {
        "frames": int(frames),
        "fps": float(fps),
        "n_stems": int(n_stems),
        "n_bands": int(n_bands),
        "n_fft": int(n_fft),
        "samplerate": int(sr),
        "duration": float(duration),
        "bands": [{"name": b[0], "lo": b[1], "hi": b[2]} for b in bands],
        "channel_map": ["R=bass", "G=mid", "B=treble"][:n_bands],
    }
    return data, frames, info


def _smooth(data: np.ndarray, amount: float) -> np.ndarray:
    """One-pole attack/release smoothing along the frame axis."""
    a = float(np.clip(amount, 0.0, 0.99))
    out = data.copy()
    for i in range(1, data.shape[0]):
        out[i] = a * out[i - 1] + (1.0 - a) * data[i]
    return out
