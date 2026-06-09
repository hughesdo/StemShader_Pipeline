"""Per-sprite, audio-independent animation: breathing + meandering.

Each sprite is an "orb" that:

* **breathes** -- its radius glides slowly between a min and max area
  (``1/32`` .. ``1/4`` of the screen), each sprite at its own slow rate/phase,
  independent of audio and of position.
* **meanders** -- its centre follows a smooth, non-repeating Catmull-Rom spline
  through random waypoints (the spec's "S-curves / Bezier"), slow and organic.

The centre is mapped through the *current* radius so the whole orb always stays
on screen (it may touch an edge but never render past it), and each sprite gets
a different seed/phase/start so no two move in sync.
"""

from __future__ import annotations

import math

import numpy as np

# Orb area is capped at 1/4 of the screen (spec 4.2) and can shrink to a small
# (but still clearly visible) floor.
MAX_AREA_FRAC = 0.25
MIN_AREA_FRAC = 1.0 / 160.0


def _catmull_rom(times: np.ndarray, pts: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Evaluate a uniform Catmull-Rom spline through ``pts`` at query times ``q``.

    ``times`` are the waypoint times (monotonic, shape [K]); ``pts`` shape
    [K, D]; ``q`` shape [N]. Returns [N, D].
    """
    K = len(times)
    q = np.clip(q, times[0], times[-1])
    seg = np.clip(np.searchsorted(times, q, side="right") - 1, 0, K - 2)  # [N]
    t0 = times[seg]
    t1 = times[seg + 1]
    u = ((q - t0) / np.maximum(t1 - t0, 1e-9))[:, None]  # [N,1]

    i0 = np.clip(seg - 1, 0, K - 1)
    i1 = seg
    i2 = np.clip(seg + 1, 0, K - 1)
    i3 = np.clip(seg + 2, 0, K - 1)
    P0, P1, P2, P3 = pts[i0], pts[i1], pts[i2], pts[i3]

    u2 = u * u
    u3 = u2 * u
    return 0.5 * (
        2.0 * P1
        + (-P0 + P2) * u
        + (2.0 * P0 - 5.0 * P1 + 4.0 * P2 - P3) * u2
        + (-P0 + 3.0 * P1 - 3.0 * P2 + P3) * u3
    )


def build_sprite_motion(
    width: int,
    height: int,
    fps: float,
    frames: int,
    seed: int,
    seg_min: float = 5.0,
    seg_max: float = 11.0,
    breath_period_min: float = 16.0,
    breath_period_max: float = 40.0,
    start_anchor: tuple[float, float] | None = None,
    presence: np.ndarray | None = None,
    phase_offset: float = 0.0,
    min_area_frac: float = MIN_AREA_FRAC,
    max_area_frac: float = MAX_AREA_FRAC,
    silence_floor: float = 0.18,
):
    """Build one sprite's per-frame ``centre`` (px) and ``radius`` (px).

    Size behaviour (spec 4.2 + user notes):
      * each sprite has its own slow breathing rate, phase and *depth*, so they
        sit at **different sizes** and some are small while others are big;
      * orbs can shrink **much smaller** (down to ``min_area_frac``) yet stay
        visible, and never grow past ``max_area_frac`` (1/4 screen);
      * if ``presence`` (the stem's 0..1 loudness envelope) is given, an orb
        **shrinks further when its stem goes silent** and grows back when it
        returns.

    ``start_anchor`` (normalised 0..1) pins the first waypoint to a region so
    sprites visibly start in different places; ``phase_offset`` spreads their
    breathing so they start at different sizes.

    Returns ``(centers[frames,2], radii[frames], params)``.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(frames) / float(fps)  # seconds per frame
    duration = frames / float(fps)

    # --- breathing -------------------------------------------------------
    area = float(width) * float(height)
    r_cap = math.sqrt(max_area_frac * area / math.pi)     # 1/4-area hard cap
    r_floor = math.sqrt(min_area_frac * area / math.pi)   # small but visible
    period = float(rng.uniform(breath_period_min, breath_period_max))
    phase = float(phase_offset + rng.uniform(-0.4, 0.4))  # spread start sizes
    # per-sprite breathing depth: some sprites stay generally bigger, some dip
    # all the way to the floor -> variety of sizes at any instant.
    depth = float(rng.uniform(0.0, 0.30))
    osc = 0.5 + 0.5 * np.sin(2.0 * math.pi * t / period + phase)  # 0..1
    breath = depth + (1.0 - depth) * osc                          # depth..1

    if presence is not None:
        p = np.asarray(presence[:frames], dtype=np.float32)
        gate = silence_floor + (1.0 - silence_floor) * p          # shrink on silence
    else:
        gate = 1.0
    level = np.clip(breath * gate, 0.0, 1.0)
    radii = (r_floor + (r_cap - r_floor) * level).astype(np.float32)

    # --- meander (normalised 0..1 path, then mapped through radius) -------
    # Random waypoint times covering [0, duration]; random positions in [0,1].
    wp_times = [0.0]
    while wp_times[-1] < duration:
        wp_times.append(wp_times[-1] + float(rng.uniform(seg_min, seg_max)))
    wp_times = np.array(wp_times, dtype=np.float64)
    K = len(wp_times)
    wp_pts = rng.uniform(0.0, 1.0, size=(K, 2))  # different start per sprite
    if start_anchor is not None:
        jitter = rng.uniform(-0.06, 0.06, size=2)
        wp_pts[0] = np.clip(np.array(start_anchor) + jitter, 0.0, 1.0)

    path = _catmull_rom(wp_times, wp_pts, t)         # [frames,2] in ~[0,1]
    path = np.clip(path, 0.0, 1.0)                    # never past an edge

    # Map through the per-frame radius so the orb is always fully on-screen.
    cx = radii + path[:, 0] * np.maximum(width - 2.0 * radii, 0.0)
    cy = radii + path[:, 1] * np.maximum(height - 2.0 * radii, 0.0)
    centers = np.stack([cx, cy], axis=1).astype(np.float32)

    params = {
        "seed": int(seed),
        "breath_period": period,
        "breath_phase": phase,
        "breath_depth": depth,
        "r_floor": r_floor,
        "r_cap": r_cap,
        "silence_driven": presence is not None,
        "n_waypoints": int(K),
    }
    return centers, radii, params
