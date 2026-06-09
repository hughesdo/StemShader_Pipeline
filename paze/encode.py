"""Encoders: lossless PNG data texture, lossless FFV1 blocks video, player.

The PNG "data texture" is the machine-readable, exact (lossless) artifact the
shader samples. The FFV1 .mkv is the human-watchable "colored blocks" video
(also lossless) with the original audio muxed in.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROWS_PER_PAGE = 4096  # frames per vertical page in the data texture


def _to_u8(data: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(data * 255.0), 0, 255).astype(np.uint8)


def write_data_texture(data: np.ndarray, out_png: str | Path, info: dict) -> dict:
    """Pack [frames, n_stems, 3] into a lossless PNG.

    Layout: a frame occupies one row of ``n_stems`` pixels. Frames are paged
    horizontally every ``ROWS_PER_PAGE`` rows so we never exceed texture limits.
        x = page * n_stems + stem
        y = frame % ROWS_PER_PAGE      (page = frame // ROWS_PER_PAGE)
    """
    frames, n_stems, n_bands = data.shape
    rows = min(ROWS_PER_PAGE, frames)
    pages = math.ceil(frames / rows)
    width = n_stems * pages
    height = rows

    img = np.zeros((height, width, 3), dtype=np.uint8)
    u8 = _to_u8(data)
    for f in range(frames):
        page = f // rows
        row = f % rows
        x0 = page * n_stems
        img[row, x0 : x0 + n_stems, :] = u8[f]

    Image.fromarray(img, "RGB").save(out_png, optimize=True)
    layout = {
        "rows_per_page": int(rows),
        "pages": int(pages),
        "tex_width": int(width),
        "tex_height": int(height),
    }
    print(f"[encode] data texture {width}x{height} -> {out_png}")
    return layout


def write_metadata(path: str | Path, info: dict, layout: dict, extra: dict) -> None:
    meta = dict(info)
    meta["layout"] = layout
    meta.update(extra)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[encode] metadata -> {path}")


def write_blocks_video(
    data: np.ndarray,
    out_path: str | Path,
    info: dict,
    audio_path: str | Path | None = None,
    cell: int = 256,
    ffmpeg: str = "ffmpeg",
) -> None:
    """Render the literal colored-blocks video, lossless FFV1, audio muxed.

    Stems are arranged in a near-square grid; each cell is a solid color equal
    to that stem's (bass, mid, treble) for the frame.
    """
    frames, n_stems, _ = data.shape
    fps = info["fps"]
    cols = math.ceil(math.sqrt(n_stems))
    rows = math.ceil(n_stems / cols)
    W, H = cols * cell, rows * cell
    u8 = _to_u8(data)

    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
    ]
    if audio_path is not None:
        cmd += ["-i", str(audio_path)]
    cmd += ["-c:v", "ffv1", "-level", "3", "-coder", "1", "-pix_fmt", "rgb24"]
    if audio_path is not None:
        cmd += ["-c:a", "flac", "-shortest"]
    cmd += [str(out_path)]

    print(f"[encode] blocks video {W}x{H}@{fps} ({frames} frames) -> {out_path}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frame_buf = np.zeros((H, W, 3), dtype=np.uint8)
    try:
        for f in range(frames):
            for s in range(n_stems):
                cy, cx = divmod(s, cols)
                y0, x0 = cy * cell, cx * cell
                frame_buf[y0 : y0 + cell, x0 : x0 + cell, :] = u8[f, s]
            proc.stdin.write(frame_buf.tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with code {ret}")


def write_player(
    template_path: str | Path,
    out_html: str | Path,
    info: dict,
    layout: dict,
    data_png_name: str,
    audio_name: str,
    stem_names: list,
) -> None:
    meta = dict(info)
    meta["layout"] = layout
    meta["data_texture"] = data_png_name
    meta["audio"] = audio_name
    meta["stem_names"] = stem_names
    html = Path(template_path).read_text(encoding="utf-8")
    html = html.replace("/*__PAZE_METADATA__*/null", json.dumps(meta, indent=2))
    Path(out_html).write_text(html, encoding="utf-8")
    print(f"[encode] player -> {out_html}")


def write_play_bat(out_dir: str | Path, port: int = 8000) -> None:
    bat = (
        "@echo off\r\n"
        "cd /d \"%~dp0\"\r\n"
        f"start \"\" http://localhost:{port}/player.html\r\n"
        f"python -m http.server {port}\r\n"
    )
    p = Path(out_dir) / "play.bat"
    p.write_text(bat, encoding="utf-8")
    print(f"[encode] launcher -> {p}")
