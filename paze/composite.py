"""Composite the four sprite videos and mux the original song.

The sprites are glow-on-pure-black. Keying out the black (Adobe's *Linear Color
Key* on black) and stacking is, for glow-on-black footage, exactly an
order-independent **screen** blend: ``out = 1 - (1-a)(1-b)``. It brightens where
orbs overlap and leaves the black matte untouched, with no dark fringing. So we
chain ffmpeg ``blend=all_mode=screen`` across the four inputs, then mux the
original full-length song and encode a YouTube-ready H.264 mp4.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def _decode_errors(path: str | Path, ffmpeg: str = "ffmpeg") -> int:
    """Full-decode ``path`` and return the number of decode-error lines.

    libx264 very occasionally emits a non-conformant slice (a sporadic encoder
    glitch); this lets the compositor verify its own output and re-encode.
    """
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"],
        stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
    return sum(1 for ln in proc.stderr.splitlines() if ln.strip())


def composite(
    sprite_videos: list[str | Path],
    audio_path: str | Path,
    out_path: str | Path,
    fps: float,
    crf: int = 16,
    ffmpeg: str = "ffmpeg",
    verify_retries: int = 3,
) -> Path:
    """Screen-blend ``sprite_videos`` and mux ``audio_path`` -> ``out_path``."""
    sprite_videos = [str(p) for p in sprite_videos]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(sprite_videos)
    if n < 1:
        raise ValueError("need at least 1 layer to composite")

    cmd = [ffmpeg, "-y", "-loglevel", "error", "-stats"]
    for v in sprite_videos:
        cmd += ["-i", v]
    cmd += ["-i", str(audio_path)]
    audio_idx = n  # audio is the last input

    # Build the screen-blend chain. CRITICAL: force every input to planar RGB
    # (gbrp) first and convert to yuv420p only at the very end. Otherwise ffmpeg
    # auto-converts inputs to the output's yuv420p *before* blending, so the
    # screen blend runs on chroma planes centred at 128 -> magenta cast / lost
    # green. Keeping the blend in RGB makes black key cleanly to black.
    parts = [f"[{i}:v]format=gbrp[b{i}]" for i in range(n)]
    prev = "b0"
    for i in range(1, n):
        label = f"s{i}"
        parts.append(f"[{prev}][b{i}]blend=all_mode=screen[{label}]")
        prev = label
    parts.append(f"[{prev}]format=yuv420p[vout]")
    filtergraph = ";".join(parts)

    cmd += [
        "-filter_complex", filtergraph,
        "-map", "[vout]",
        "-map", f"{audio_idx}:a",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-r", f"{fps}",
        "-c:a", "aac", "-b:a", "320k",
        "-movflags", "+faststart",
        "-shortest",
        str(out_path),
    ]
    print(f"[composite] screen-blending {n} layer(s) + muxing audio -> {out_path.name}")
    for attempt in range(1, verify_retries + 1):
        ret = subprocess.run(cmd).returncode
        if ret != 0:
            raise RuntimeError(f"ffmpeg composite exited {ret}")
        errs = _decode_errors(out_path, ffmpeg)
        if errs == 0:
            print(f"[composite] wrote {out_path} (verified clean)")
            return out_path
        print(f"[composite] WARNING: {errs} decode errors in output "
              f"(sporadic x264 glitch); re-encoding (attempt {attempt}/{verify_retries})")
    raise RuntimeError(
        f"composite output still had decode errors after {verify_retries} attempts")
